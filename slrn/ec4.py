"""E-C Phase B (I-032): architectural 2x2, 3-way init split, and E-B recipe transfer."""

import hashlib
import math
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data.e1 import WIDTH, cap

from . import c3, ec1, ec2
from .c3_fit import learning_rate, optimizer
from .e1 import Trace as E1Trace
from .e1 import objective
from .routing import bit, hard_select, unique

STAGE1_SEEDS = (891501, 891502, 891503, 891504)
STAGE2_SEEDS = (891601, 891602, 891603, 891604, 891605, 891606, 891607, 891608)

# Locked #6112 eight-arm grid:
# Primary 2x2: B0, B0-start0, B6r, B6b
# Secondary 3-way init split: B1-Urand, B1-both, B1-start
# Recipe-transfer check: B4
BASE_ARMS = ("B0", "B0-start0", "B6r", "B6b", "B1-Urand", "B1-both", "B1-start", "B4")
VARIANTS = ("B", "A")
STAGE1_ARMS = tuple(f"{arm}-{v}" for arm in BASE_ARMS for v in VARIANTS)
GRU_CONTROL = "gru-cayley-B"
ALL_STAGE2_CANDIDATES = (*STAGE1_ARMS, GRU_CONTROL)

SIMPLICITY_ORDER = ("B0", "B1-start", "B1-Urand", "B1-both", "B6r", "B0-start0", "B6b", "B4")

SCHEDULE_STEPS = 12000
STAGE1_STEPS = 3000
EARLY_STOP_STEP = 1000
EARLY_STOP_WINDOW = 200
EARLY_STOP_BRANCH_BCE = 0.50
SUSTAINED_ZERO_RUN = 20
SMOKE_STAGE1_STEPS = 12
SMOKE_STAGE2_STEPS = 8
SMOKE_SCHEDULE_STEPS = 24
BATCH = 96
SMOKE_BATCH = 16
FRESH_D12_BATCHES = 32
SMOKE_FRESH_D12_BATCHES = 4
STAGE1_FRESH_SALT = 9801
STAGE2_FRESH_SALT = 9802
TIED_SCALE = 4.0

STAGE1_D1_FLOOR = 1506  # >= 98% of 1536
STAGE1_D2_FLOOR = 1460  # >= 95% of 1536
STAGE2_D12_FLOOR = 1521  # >= 99% of 1536

_ARM_SPECS = {
    "B0": {
        "forced_start": False,
        "tied_recurrence": False,
        "keep_query_proj": True,
        "init_mode": "base",
        "uses_balance": False,
        "uses_anneal": False,
        "params": 324,
        "prior_label": "none (baseline)",
    },
    "B0-start0": {
        "forced_start": True,
        "tied_recurrence": False,
        "keep_query_proj": True,
        "init_mode": "base",
        "uses_balance": False,
        "uses_anneal": False,
        "params": 324,
        "prior_label": "architectural prior (forced first-hop slot 0)",
    },
    "B6r": {
        "forced_start": False,
        "tied_recurrence": True,
        "keep_query_proj": True,
        "init_mode": "base",
        "uses_balance": False,
        "uses_anneal": False,
        "params": 324,
        "prior_label": "architectural prior (tied recurrence t>=1; learned start from fixed start)",
    },
    "B6b": {
        "forced_start": True,
        "tied_recurrence": True,
        "keep_query_proj": False,
        "init_mode": "base",
        "uses_balance": False,
        "uses_anneal": False,
        "params": 220,
        "prior_label": "architectural prior (tied recurrence t>=1 + forced first-hop slot 0)",
    },
    "B1-Urand": {
        "forced_start": False,
        "tied_recurrence": False,
        "keep_query_proj": True,
        "init_mode": "urand",
        "uses_balance": False,
        "uses_anneal": False,
        "params": 324,
        "prior_label": "architectural init prior (8/8 round-trip QR U_rand, no start anchor)",
    },
    "B1-both": {
        "forced_start": False,
        "tied_recurrence": False,
        "keep_query_proj": True,
        "init_mode": "both",
        "uses_balance": False,
        "uses_anneal": False,
        "params": 324,
        "prior_label": "architectural init prior (start-0 anchor + 8/8 round-trip QR U)",
    },
    "B1-start": {
        "forced_start": False,
        "tied_recurrence": False,
        "keep_query_proj": True,
        "init_mode": "start",
        "uses_balance": False,
        "uses_anneal": False,
        "params": 324,
        "prior_label": "architectural init prior (start-targeted b[0] +1 margin; shared bias)",
    },
    "B4": {
        "forced_start": False,
        "tied_recurrence": False,
        "keep_query_proj": True,
        "init_mode": "both",
        "uses_balance": True,
        "uses_anneal": True,
        "params": 324,
        "prior_label": "architectural init prior (start+rt) + hop-1 occupancy aux + anneal",
    },
}


def parse_arm(arm_variant):
    """Parse an arm-variant identifier into (base_arm, variant)."""
    if arm_variant == GRU_CONTROL:
        return GRU_CONTROL, "B"
    if not isinstance(arm_variant, str) or "-" not in arm_variant:
        raise ValueError(f"invalid arm_variant: {arm_variant!r}")
    base_arm, variant = arm_variant.rsplit("-", 1)
    if base_arm not in _ARM_SPECS or variant not in VARIANTS:
        raise ValueError(f"unregistered arm_variant: {arm_variant!r}")
    return base_arm, variant


def arm_metadata(arm_variant):
    """Return disclosed prior and supervision labels for an arm-variant."""
    if arm_variant == GRU_CONTROL:
        return {
            "arm_variant": GRU_CONTROL,
            "base_arm": GRU_CONTROL,
            "variant": "B",
            "params": 1020,
            "prior_label": "width-12 classical GRU control",
            "supervision_label": "privileged local (branch+halt) + final answer",
            "forced_start": False,
            "tied_recurrence": False,
            "uses_balance": False,
            "uses_anneal": False,
        }
    base_arm, variant = parse_arm(arm_variant)
    spec = _ARM_SPECS[base_arm]
    if variant == "B":
        sup = (
            "privileged local (branch+halt) + final answer + hop-1 occupancy auxiliary"
            if spec["uses_balance"]
            else "privileged local (branch+halt) + final answer"
        )
    else:
        sup = (
            "answer plus hop-1 occupancy auxiliary (not strict answer-only)"
            if spec["uses_balance"]
            else "strict answer-only"
        )
    return {
        "arm_variant": arm_variant,
        "base_arm": base_arm,
        "variant": variant,
        "params": spec["params"],
        "prior_label": spec["prior_label"],
        "supervision_label": sup,
        "forced_start": spec["forced_start"],
        "tied_recurrence": spec["tied_recurrence"],
        "uses_balance": spec["uses_balance"],
        "uses_anneal": spec["uses_anneal"],
    }


def selector_temperature(arm_variant, step_idx, schedule_steps):
    """Exact parity with slrn.eb.temperature('combo', step_idx, schedule_steps)."""
    base_arm, _ = parse_arm(arm_variant)
    if base_arm == "B4" and step_idx < schedule_steps // 2:
        return 0.1 ** (step_idx / (schedule_steps // 2 - 1))
    return None


def _qr_deterministic(mat):
    """Thin QR with deterministic nonnegative diagonal of R."""
    q, r = torch.linalg.qr(mat.detach().double(), mode="reduced")
    signs = torch.where(torch.diag(r) >= 0.0, 1.0, -1.0)
    return (q * signs.unsqueeze(0)).to(mat.dtype)


def _read_op_slot_factored_soft(op_bank, s_q, op_q):
    """Dedicated soft-mixture state read (hard argmax op key, linear state mix)."""
    mode, op_keys, vals_8x8, _ = op_bank
    if mode != "slot-factored":
        raise ValueError(f"soft diagnostic requires slot-factored op bank, got {mode!r}")
    rows = torch.arange(op_q.size(0), device=op_q.device)
    scores_u = (op_q[:, None] @ op_keys.transpose(1, 2)).squeeze(1)
    u_idx = scores_u.argmax(-1)
    vals_u = vals_8x8[rows, :, u_idx]  # (B, 8, 9)
    return torch.einsum("bs,bsv->bv", s_q, vals_u)


class EC4Trace(NamedTuple):
    raw_h: torch.Tensor
    raw_logits: torch.Tensor
    raw_halt_logits: torch.Tensor
    branch_logits: torch.Tensor
    address: torch.Tensor
    z1: torch.Tensor  # (B, 8) hop-1 unit-temperature selector logits


class EC4CayleyCore(nn.Module):
    """ProgrammableCayleyCore extended for the locked #6112 architectural 2x2 and B4."""

    def __init__(self, *, forced_start=False, tied_recurrence=False, keep_query_proj=True):
        super().__init__()
        self.forced_start = bool(forced_start)
        self.tied_recurrence = bool(tied_recurrence)
        if not keep_query_proj and not (self.forced_start and self.tied_recurrence):
            raise ValueError("removing query_proj requires both forced_start and tied_recurrence")
        self.register_buffer("start", torch.tensor([1.0, 0.0, 1.0, 0.0]).repeat(3) / math.sqrt(6))
        self.query_proj = nn.Linear(12, 8) if keep_query_proj else None
        self.state_embed = nn.Linear(8, 12, bias=False)
        self.decoder = c3.CosineHead(12, 8, bias=False)
        self.branch_head = nn.Linear(13, 1)
        self.halt_head = nn.Linear(13, 1)

    @classmethod
    def from_base(cls, base, *, forced_start, tied_recurrence, keep_query_proj):
        """Derive arm core from an already-seeded 324p baseline so RNG draws stay paired."""
        core = cls(
            forced_start=forced_start,
            tied_recurrence=tied_recurrence,
            keep_query_proj=keep_query_proj,
        )
        with torch.no_grad():
            core.start.copy_(base.start)
            if keep_query_proj:
                core.query_proj.weight.copy_(base.query_proj.weight)
                core.query_proj.bias.copy_(base.query_proj.bias)
            core.state_embed.weight.copy_(base.state_embed.weight)
            core.decoder.weight.copy_(base.decoder.weight)
            core.branch_head.weight.copy_(base.branch_head.weight)
            core.branch_head.bias.copy_(base.branch_head.bias)
            core.halt_head.weight.copy_(base.halt_head.weight)
            core.halt_head.bias.copy_(base.halt_head.bias)
        return core

    def _recurrent_logits(self, h):
        if self.tied_recurrence:
            proto = F.normalize(self.state_embed.weight.T, dim=-1, eps=1e-6)
            return TIED_SCALE * F.linear(h, proto)
        return self.query_proj(h)

    def forward(self, graph_bank, op_bank, start_q, *, temp=None, soft_eval=False):
        if soft_eval and (self.training or temp is None):
            raise ValueError("soft_eval requires eval mode and explicit temperature")
        g_keys, g_raw, g_m = graph_bank
        query = start_q
        bsz = len(query)
        h = self.start.expand(bsz, -1)
        rows = torch.arange(bsz, device=query.device)
        e0 = F.one_hot(torch.zeros(bsz, dtype=torch.long, device=query.device), 8).to(h.dtype)
        out = []
        z1 = None
        for t in range(cap(g_keys.size(1))):
            addr = (query[:, None] @ g_keys.transpose(1, 2)).squeeze(1)
            if g_raw is not None and not self.training:
                payload = g_raw[rows, addr.argmax(-1)]
            elif g_raw is not None:
                payload = (hard_select(8 * addr, True)[:, None] @ g_raw).squeeze(1)
            else:
                payload = (query[:, None] @ g_m).squeeze(1)
            left, right, op_q, halt = payload.split([WIDTH, WIDTH, ec2.OP_WIDTH, 1], -1)
            if g_m is not None:
                op_q = F.normalize(op_q, dim=1, eps=1e-6)

            if t == 0 and self.forced_start:
                s_q = e0
            else:
                z_t = self.query_proj(h) if t == 0 else self._recurrent_logits(h)
                if t == 1:
                    z1 = z_t
                if temp is not None and (self.training or soft_eval):
                    s_q = (z_t / temp).softmax(-1)
                else:
                    s_q = hard_select(z_t, self.training)

            if soft_eval:
                val = _read_op_slot_factored_soft(op_bank, s_q, op_q)
            else:
                val = ec2.read_op_cartridge(op_bank, s_q, op_q, self.training)

            next_s, br_read = val.split([8, 1], -1)
            h = F.normalize(self.state_embed(next_s), dim=-1, eps=1e-6)
            logits = self.decoder(h)
            gate = self.branch_head(torch.cat((br_read, h), 1))[:, 0]
            stop = self.halt_head(torch.cat((halt, h), 1))[:, 0]
            select = bit(gate, self.training)[:, None]
            query = left * (1 - select) + right * select
            if g_m is not None:
                query = F.normalize(query, dim=1, eps=1e-6)
            out.append((h, logits, stop, gate, unique(addr)))
        hs, ls, ss, gs, addrs = (torch.stack(p, 1) for p in zip(*out, strict=True))
        return EC4Trace(hs, ls, ss, gs, addrs, z1)


def build_model(arm_variant, seed, device):
    """Build seed-paired model for any locked Stage 1/2 arm or GRU control."""
    base_arm, _ = parse_arm(arm_variant)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    if base_arm == GRU_CONTROL:
        return ec2.GRUCayleyCore().to(device)

    # Always draw the 324p baseline first so every arm shares exact seeded RNG draws (#6114).
    base = ec2.ProgrammableCayleyCore()
    spec = _ARM_SPECS[base_arm]
    model = EC4CayleyCore.from_base(
        base,
        forced_start=spec["forced_start"],
        tied_recurrence=spec["tied_recurrence"],
        keep_query_proj=spec["keep_query_proj"],
    )
    init_mode = spec["init_mode"]
    with torch.no_grad():
        if init_mode == "urand":
            u = _qr_deterministic(model.state_embed.weight)
            model.state_embed.weight.copy_(u)
            model.query_proj.weight.copy_(u.T)
            model.query_proj.bias.zero_()
        elif init_mode == "both":
            m = model.state_embed.weight.detach().clone()
            m[:, 0] = model.start
            u = _qr_deterministic(m)
            model.state_embed.weight.copy_(u)
            model.query_proj.weight.copy_(u.T)
            model.query_proj.bias.zero_()
        elif init_mode == "start":
            z_orig = model.query_proj.weight @ model.start + model.query_proj.bias
            m_other = z_orig[1:].max()
            q0_dot = model.query_proj.weight[0] @ model.start
            model.query_proj.bias[0] = m_other + 1.0 - q0_dot
    return model.to(device)


def balance_loss(z1):
    """KL(mean_batch(softmax(z_1)) || uniform_8) at unit temperature, exact eb.py formula."""
    q = z1.softmax(-1).mean(0)
    return (q * (8 * q.clamp_min(torch.finfo(q.dtype).tiny)).log()).sum()


def generate_fresh_d12_batches(seed, salt, n_batches=FRESH_D12_BATCHES, size=BATCH, k=12):
    """Independent fresh d1/2 batches disjoint from training ([seed,9501,*]) and #6071."""
    if size % 2 != 0:
        raise ValueError("fresh d1/2 batch size must be even")
    groups = ec2.order8_groups()
    d4_train_perms = ec1.table_splits()["train"]
    latin_train = ec2.nonassoc_loop_splits()["train"]
    batches = []
    for idx in range(n_batches):
        rng = np.random.default_rng([seed, salt, idx])
        node_ids = np.stack([rng.choice(512, k, replace=False) for _ in range(size)])
        op_ids = np.stack([rng.choice(512, 8, replace=False) for _ in range(size)])
        tables = np.empty((size, 8, 8), dtype=np.int64)
        branches = np.empty((size, 8), dtype=np.int64)
        for r in range(size):
            branches[r] = ec2._random_balanced_branch(rng)
            if bool(rng.integers(2) == 0):
                which = int(rng.integers(3))
                if which == 0:
                    sigma = d4_train_perms[int(rng.integers(len(d4_train_perms)))]
                    tables[r] = ec2._permute_ops(groups["D4"], sigma)
                elif which == 1:
                    tables[r] = ec2._permute_ops(groups["Z8"], rng.permutation(8))
                else:
                    tables[r] = ec2._permute_ops(groups["Z2_3"], rng.permutation(8))
            else:
                base = latin_train[int(rng.integers(len(latin_train)))]
                tables[r] = ec2._permute_ops(base, rng.permutation(8))
        lengths = np.where(np.arange(size) < size // 2, 1, 2).astype(np.int64)
        rng.shuffle(lengths)
        fields, start, path, g = ec2._plant_paths(rng, k, lengths, tables, branches)
        tr, ln, ans = ec2.interpret_ec2(fields, start, tables, branches)
        if not (
            np.array_equal(tr, path) and np.array_equal(ln, lengths) and np.array_equal(ans, g)
        ):
            raise ValueError("fresh d1/2 oracle disagreement")
        batches.append(ec2.EC2Batch(node_ids, op_ids, fields, start, tables, branches, path, ln, g))
    return batches


def digest_batch_list(batches):
    h = hashlib.sha256()
    for b in batches:
        h.update(ec2.digest_batch(b))
    return h.hexdigest()


@torch.no_grad()
def _start_status(model):
    """Return (executed_slot, signed_slot0_margin) fast per-pass tracker."""
    if isinstance(model, EC4CayleyCore) and model.forced_start:
        return 0, None
    z0 = model.query_proj(model.start)
    slot = int(z0.argmax().item())
    margin = float((z0[0] - z0[1:].max()).item())
    return slot, margin


@torch.no_grad()
def probe_model(model):
    """Phase A structural probes separating executed start, unused logits, and recurrence."""
    was_training = model.training
    model.eval()
    device = model.start.device
    eye8 = torch.eye(8, device=device, dtype=model.start.dtype)

    if isinstance(model, ec2.GRUCayleyCore):
        z_start = model.query_proj(model.start)
        exec_slot = int(z_start.argmax().item())
        s0_margin = float((z_start[0] - z_start[1:].max()).item())
        h1 = model.gru(eye8, model.start.expand(8, -1))
        z_rec = model.query_proj(h1)
        rt_preds = z_rec.argmax(-1).tolist()
        top2 = torch.topk(z_rec, 2, dim=-1).values
        dec_preds = model.decoder(h1).argmax(-1).tolist()
        br_errs = ht_errs = 0
        for bit_val in (0, 1):
            bcol = torch.full((8, 1), float(bit_val), device=device, dtype=h1.dtype)
            br_pred = (model.branch_head(torch.cat((bcol, h1), 1))[:, 0] >= 0).long()
            ht_pred = (model.halt_head(torch.cat((bcol, h1), 1))[:, 0] >= 0).long()
            br_errs += int((br_pred != bit_val).sum().item())
            ht_errs += int((ht_pred != bit_val).sum().item())
        # Two-read 64 ordered histories (i, j) with canonical target j (Phase A continuity).
        dec2_ok = sel2_ok = 0
        idx8 = torch.arange(8, device=device)
        for i in range(8):
            h2 = model.gru(eye8, h1[i].expand(8, -1))
            dec2_ok += int((model.decoder(h2).argmax(-1) == idx8).sum())
            sel2_ok += int((model.query_proj(h2).argmax(-1) == idx8).sum())
        if was_training:
            model.train()
        return {
            "kind": "gru",
            "executed_start_slot": exec_slot,
            "executed_start_forced": False,
            "signed_slot0_margin": s0_margin,
            "unused_learned_start_slot": None,
            "unused_learned_slot0_margin": None,
            "nearest_proto_start_slot": None,
            "round_trip_preds": rt_preds,
            "round_trip_exact": sum(p == i for i, p in enumerate(rt_preds)),
            "round_trip_unique": len(set(rt_preds)),
            "min_top2_gap": float((top2[:, 0] - top2[:, 1]).min().item()),
            "canonical_decoder_preds": dec_preds,
            "canonical_decoder_acc": sum(p == i for i, p in enumerate(dec_preds)),
            "branch_read_coeff": float(model.branch_head.weight[0, 0].item()),
            "halt_read_coeff": float(model.halt_head.weight[0, 0].item()),
            "branch_tt_errors": br_errs,
            "branch_tt_inverted_all": br_errs == 16,
            "halt_tt_errors": ht_errs,
            "two_read_decoder_acc": dec2_ok,
            "two_read_selector_acc": sel2_ok,
            "E_svals": None,
            "Q_svals": [float(x) for x in torch.linalg.svdvals(model.query_proj.weight).tolist()],
            "min_pair_angle_deg": None,
        }

    h_proto = F.normalize(model.state_embed.weight.T, dim=-1, eps=1e-6)  # (8, 12)
    nearest_proto = int((h_proto @ model.start).argmax().item())
    if model.forced_start:
        exec_slot = 0
        exec_forced = True
        s0_margin = None
        if model.query_proj is not None:
            z_un = model.query_proj(model.start)
            unused_slot = int(z_un.argmax().item())
            unused_margin = float((z_un[0] - z_un[1:].max()).item())
        else:
            unused_slot = None
            unused_margin = None
    else:
        z_start = model.query_proj(model.start)
        exec_slot = int(z_start.argmax().item())
        exec_forced = False
        s0_margin = float((z_start[0] - z_start[1:].max()).item())
        unused_slot = None
        unused_margin = None

    z_rec = model._recurrent_logits(h_proto)  # (8, 8)
    rt_preds = z_rec.argmax(-1).tolist()
    top2 = torch.topk(z_rec, 2, dim=-1).values
    min_top2_gap = float((top2[:, 0] - top2[:, 1]).min().item())
    eye_mask = eye8.bool()
    target_margins = z_rec.diag() - z_rec.masked_fill(eye_mask, float("-inf")).max(dim=-1).values
    min_target_margin = float(target_margins.min().item())

    dec_logits = model.decoder(h_proto)
    dec_preds = dec_logits.argmax(-1).tolist()
    dec_acc = sum(p == i for i, p in enumerate(dec_preds))

    br_errs = ht_errs = 0
    for bit_val in (0, 1):
        bcol = torch.full((8, 1), float(bit_val), device=device, dtype=h_proto.dtype)
        br_pred = (model.branch_head(torch.cat((bcol, h_proto), 1))[:, 0] >= 0).long()
        ht_pred = (model.halt_head(torch.cat((bcol, h_proto), 1))[:, 0] >= 0).long()
        br_errs += int((br_pred != bit_val).sum().item())
        ht_errs += int((ht_pred != bit_val).sum().item())

    cos = (h_proto @ h_proto.T).clamp(-1.0, 1.0)
    off = cos[~eye_mask]
    min_angle = float(torch.rad2deg(torch.acos(off.max())).item())
    e_svals = [float(x) for x in torch.linalg.svdvals(model.state_embed.weight).tolist()]
    q_svals = (
        None
        if model.query_proj is None
        else [float(x) for x in torch.linalg.svdvals(model.query_proj.weight).tolist()]
    )

    if was_training:
        model.train()
    return {
        "kind": "linear",
        "executed_start_slot": exec_slot,
        "executed_start_forced": exec_forced,
        "signed_slot0_margin": s0_margin,
        "unused_learned_start_slot": unused_slot,
        "unused_learned_slot0_margin": unused_margin,
        "nearest_proto_start_slot": nearest_proto,
        "round_trip_preds": rt_preds,
        "round_trip_exact": sum(p == i for i, p in enumerate(rt_preds)),
        "round_trip_unique": len(set(rt_preds)),
        "min_top2_gap": min_top2_gap,
        "min_target_margin": min_target_margin,
        "canonical_decoder_preds": dec_preds,
        "canonical_decoder_acc": dec_acc,
        "branch_read_coeff": float(model.branch_head.weight[0, 0].item()),
        "halt_read_coeff": float(model.halt_head.weight[0, 0].item()),
        "branch_tt_errors": br_errs,
        "branch_tt_inverted_all": br_errs == 16,
        "halt_tt_errors": ht_errs,
        "E_svals": e_svals,
        "Q_svals": q_svals,
        "min_pair_angle_deg": min_angle,
    }


def _train_step_decomposed(model, b, arm_variant, step_idx, schedule_steps, device):
    """Run one training forward and return total_loss plus decomposed scalar diagnostics."""
    base_arm, variant = parse_arm(arm_variant)
    g_keys, g_pay, start_q = ec2.build_graph_tensors(b, device)
    op_keys, op_vals = ec2.build_op_payload(b, b.table_a, b.branch_a, device)
    g_bank = ec2.store_graph(g_keys, g_pay, "slot")
    o_bank, _, _ = ec2.store_op_cartridge(op_keys, op_vals, "slot-factored")
    target = torch.as_tensor(b.answer_a, device=device)
    temp = selector_temperature(arm_variant, step_idx, schedule_steps)

    if isinstance(model, EC4CayleyCore):
        tr = model(g_bank, o_bank, start_q, temp=temp)
    else:
        tr = model(g_bank, o_bank, start_q)

    e1_tr = E1Trace(tr.raw_logits, tr.raw_halt_logits, None)
    br_val = ht_val = ans_val = valid_mean = None

    if variant == "A":
        task_loss = objective(e1_tr, target)
        ans_val = float(task_loss.item())
    else:
        y = ec2.prefix_labels(b, device)
        d = y["addr"].shape[1]
        valid = (tr.address[:, :d] == y["addr"]).int().cumprod(1).bool() & (y["addr"] >= 0)
        br_mask = valid & ~y["halt"]
        br_bce = F.binary_cross_entropy_with_logits(
            tr.branch_logits[:, :d], y["branch"].float(), reduction="none"
        )
        ht_bce = F.binary_cross_entropy_with_logits(
            tr.raw_halt_logits[:, :d], y["halt"].float(), reduction="none"
        )
        br_term = (br_bce * br_mask).sum() / br_mask.sum().clamp(min=1)
        ht_term = (ht_bce * valid).sum() / valid.sum().clamp(min=1)
        br_val = float(br_term.item())
        ht_val = float(ht_term.item())
        valid_mean = float(valid.float().sum(1).mean().item())
        task_loss = br_term + ht_term
        if step_idx >= schedule_steps // 5:
            ans_term = objective(e1_tr, target)
            ans_val = float(ans_term.item())
            task_loss = task_loss + ans_term

    aux_loss = None
    aux_val = None
    if base_arm == "B4":
        aux_loss = balance_loss(tr.z1)
        aux_val = float(aux_loss.item())
        total_loss = task_loss + aux_loss
    else:
        total_loss = task_loss

    stats = {
        "task_loss": float(task_loss.item()),
        "aux_loss": aux_val,
        "total_loss": float(total_loss.item()),
        "branch_bce": br_val,
        "halt_bce": ht_val,
        "answer_ce": ans_val,
        "mean_valid_len": valid_mean,
        "temperature": temp,
    }
    return total_loss, stats


def expected_trace_steps(steps_completed, run_steps, early_stop_step, schedule_steps):
    """Exact 1-based step indices logged in trace.jsonl."""
    ans_onset = schedule_steps // 5
    return [
        s
        for s in range(1, steps_completed + 1)
        if s <= 20
        or (s - 1) % 50 == 0
        or s in (early_stop_step, ans_onset, run_steps, steps_completed)
    ]


def expected_checkpoint_keys(steps_completed, early_stop_step, schedule_steps):
    """Exact ordered checkpoint probe keys expected for a fit reaching steps_completed."""
    keys = ["step_0"]
    for s in sorted({early_stop_step, schedule_steps // 5}):
        if s > 0 and steps_completed >= s:
            keys.append(f"step_{s}")
    keys.append("final")
    return keys


def reconstruct_start_trajectory(
    pass_slots, sustained_run, *, forced_start=False, ever_soft=False
):
    """Deterministically reconstruct start-slot trajectory summary from per-pass slots."""
    slots = np.asarray(pass_slots, dtype=np.int64)
    if slots.ndim != 1 or len(slots) == 0:
        raise ValueError(f"invalid pass_slots shape: {slots.shape}")
    if not ((slots >= 0).all() and (slots < 8).all()):
        raise ValueError("pass_slots out of range 0..7")
    if forced_start and not (slots == 0).all():
        raise ValueError("forced_start arm must execute slot 0 on every pass")

    first_select_0 = None
    first_sustained_0 = None
    consec_0 = 0
    prev_slot = None
    nonzero_switches = 0
    for idx, val in enumerate(slots.tolist()):
        step_1b = idx + 1
        if val == 0:
            if first_select_0 is None:
                first_select_0 = step_1b
            consec_0 += 1
            if first_sustained_0 is None and consec_0 >= sustained_run:
                first_sustained_0 = step_1b - sustained_run + 1
        else:
            consec_0 = 0
            if prev_slot is not None and prev_slot != 0 and val != prev_slot:
                nonzero_switches += 1
        prev_slot = val

    if forced_start:
        basis = "forced_discrete"
    elif ever_soft:
        basis = "soft_argmax_diagnostic_during_anneal"
    else:
        basis = "hard_executed"
    return {
        "first_select_0_step": first_select_0,
        "first_sustained_0_step": first_sustained_0,
        "sustained_0_at_end": consec_0 >= sustained_run,
        "nonzero_slot_switches": nonzero_switches,
        "last_start_slot": int(prev_slot),
        "trajectory_slot_basis": basis,
    }


@torch.no_grad()
def evaluate_hop1_occupancy(model, batches, device):
    """Fast hard post-hop-0 selector occupancy on locked batches (separate from start)."""
    was_training = model.training
    model.eval()
    hop1_hist = np.zeros(8, dtype=np.int64)
    hop1_list = []
    for b in batches:
        g_keys, g_pay, start_q = ec2.build_graph_tensors(b, device)
        op_keys, op_vals = ec2.build_op_payload(b, b.table_a, b.branch_a, device)
        bsz = len(start_q)
        rows = torch.arange(bsz, device=device)
        addr = (start_q[:, None] @ g_keys.transpose(1, 2)).squeeze(1)
        payload = g_pay[rows, addr.argmax(-1)]
        _, _, op_q, _ = payload.split([WIDTH, WIDTH, ec2.OP_WIDTH, 1], -1)
        h0 = model.start.expand(bsz, -1)
        if isinstance(model, EC4CayleyCore) and model.forced_start:
            s_q = F.one_hot(torch.zeros(bsz, dtype=torch.long, device=device), 8).to(h0.dtype)
        else:
            s_q = hard_select(model.query_proj(h0), False)
        val = ec2.read_op_cartridge(("slot-factored", op_keys, op_vals, {}), s_q, op_q, False)
        next_s, _ = val.split([8, 1], -1)
        if isinstance(model, EC4CayleyCore):
            h1 = F.normalize(model.state_embed(next_s), dim=-1, eps=1e-6)
            z1 = model._recurrent_logits(h1)
        else:
            h1 = model.gru(next_s, h0)
            z1 = model.query_proj(h1)
        slots = z1.argmax(-1).cpu().numpy().astype(np.int8)
        hop1_list.append(slots)
        for s in range(8):
            hop1_hist[s] += int((slots == s).sum())
    if was_training:
        model.train()
    occ = {
        "distinct_slots": int((hop1_hist > 0).sum()),
        "counts": [int(x) for x in hop1_hist.tolist()],
        "n_total": int(hop1_hist.sum()),
    }
    return occ, np.concatenate(hop1_list, axis=0)


def fit_model(
    model,
    arm_variant,
    seed,
    run_steps,
    schedule_steps,
    size,
    device,
    progress,
    *,
    enable_early_stop=False,
    early_stop_step=EARLY_STOP_STEP,
    early_stop_window=EARLY_STOP_WINDOW,
    sustained_run=SUSTAINED_ZERO_RUN,
):
    """Train for run_steps anchored to schedule_steps, with pre-update probes and 1k cutoff."""
    if run_steps <= 0 or schedule_steps < run_steps:
        raise ValueError(
            f"require 0 < run_steps ({run_steps}) <= schedule_steps ({schedule_steps})"
        )
    base_arm, variant = parse_arm(arm_variant)
    forced_start = isinstance(model, EC4CayleyCore) and model.forced_start
    can_early_stop = enable_early_stop and variant == "B" and base_arm != "B4"
    ans_onset = schedule_steps // 5
    ckpt_steps = {s for s in (early_stop_step, ans_onset) if s > 0}

    opt = optimizer(model)
    model.train()
    seals = []
    init_probe = probe_model(model)
    checkpoint_probes = {"step_0": init_probe}
    intermediate_states = {}

    pass_start_slots = []
    branch_bce_hist = []
    cutoff_window_bce = None
    ever_soft = False
    stop_reason = "completed"
    steps_completed = 0

    for i in range(run_steps):
        step_1b = i + 1
        slot_pre, margin_pre = _start_status(model)
        br_coeff_pre = float(model.branch_head.weight[0, 0].item())
        temp_pre = selector_temperature(arm_variant, i, schedule_steps)
        if temp_pre is not None:
            ever_soft = True
        pass_start_slots.append(slot_pre)

        b = ec2.generate_training_batch(seed, i, size=size, k=12, group_only=False)
        seals.append(ec2.digest_batch(b))
        opt.zero_grad(set_to_none=True)
        lr = learning_rate(i, schedule_steps)
        opt.param_groups[0]["lr"] = lr
        loss, stats = _train_step_decomposed(model, b, arm_variant, i, schedule_steps, device)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
        )
        opt.step()
        steps_completed = step_1b

        if stats["branch_bce"] is not None:
            branch_bce_hist.append(stats["branch_bce"])

        should_stop = False
        if step_1b == early_stop_step and variant == "B":
            cutoff_window_bce = np.asarray(
                branch_bce_hist[-early_stop_window:], dtype=np.float32
            )
            if can_early_stop:
                traj_cut = reconstruct_start_trajectory(
                    pass_start_slots,
                    sustained_run,
                    forced_start=forced_start,
                    ever_soft=ever_soft,
                )
                mean_br = float(cutoff_window_bce.mean()) if len(cutoff_window_bce) else 0.0
                if (
                    mean_br >= EARLY_STOP_BRANCH_BCE
                    and traj_cut["first_sustained_0_step"] is None
                ):
                    stop_reason = "early_stopped_plateau_1k"
                    should_stop = True

        if step_1b in ckpt_steps:
            checkpoint_probes[f"step_{step_1b}"] = probe_model(model)
            if not should_stop and step_1b < run_steps:
                intermediate_states[f"step_{step_1b}"] = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }

        log_this = (
            step_1b <= 20
            or i % 50 == 0
            or step_1b in (early_stop_step, ans_onset, run_steps)
            or should_stop
        )
        if log_this:
            if forced_start:
                slot_mode = "forced_discrete"
                exec_slot_log = 0
                diag_slot_log = None
            elif temp_pre is not None:
                slot_mode = "soft_argmax_diagnostic"
                exec_slot_log = None
                diag_slot_log = slot_pre
            else:
                slot_mode = "hard_executed"
                exec_slot_log = slot_pre
                diag_slot_log = slot_pre
            row = {
                "step": step_1b,
                "lr": float(lr),
                "grad": float(norm.item()),
                "start_slot_mode": slot_mode,
                "executed_start_slot": exec_slot_log,
                "start_slot_argmax_diagnostic": diag_slot_log,
                "signed_slot0_margin": margin_pre,
                "branch_read_coeff": br_coeff_pre,
                **stats,
            }
            progress(row)
        if should_stop:
            break

    final_probe = probe_model(model)
    checkpoint_probes["final"] = final_probe
    pass_arr = np.asarray(pass_start_slots, dtype=np.int8)
    traj = reconstruct_start_trajectory(
        pass_arr, sustained_run, forced_start=forced_start, ever_soft=ever_soft
    )
    return {
        "stream": {
            "order": hashlib.sha256(b"".join(seals)).hexdigest(),
            "multiset": hashlib.sha256(b"".join(sorted(seals))).hexdigest(),
        },
        "steps_completed": steps_completed,
        "stop_reason": stop_reason,
        "early_stopped": stop_reason != "completed",
        "start_trajectory": traj,
        "pass_start_slots": pass_arr,
        "cutoff_window_branch_bce": cutoff_window_bce,
        "probes": checkpoint_probes,
        "intermediate_states": intermediate_states,
    }


@torch.no_grad()
def evaluate_fresh_d12(model, batches, device, *, temp=None, soft_eval=False):
    """Evaluate frozen model on fresh disjoint d1/2 batches; also measure hop-1 occupancy."""
    model.eval()
    d1_n = d1_j = d1_a = d1_r = d1_s = 0
    d2_n = d2_j = d2_a = d2_r = d2_s = 0
    hop1_hist = np.zeros(8, dtype=np.int64)
    dec_list = []
    addr_list = []
    hop1_list = []

    for b in batches:
        g_keys, g_pay, start_q = ec2.build_graph_tensors(b, device)
        op_keys, op_vals = ec2.build_op_payload(b, b.table_a, b.branch_a, device)
        g_bank = ec2.store_graph(g_keys, g_pay, "slot")
        o_bank, _, _ = ec2.store_op_cartridge(op_keys, op_vals, "slot-factored")
        if isinstance(model, EC4CayleyCore):
            tr = model(g_bank, o_bank, start_q, temp=temp, soft_eval=soft_eval)
            z1_slots = tr.z1.argmax(-1).cpu().numpy()
        else:
            tr = model(g_bank, o_bank, start_q)
            z1_slots = model.query_proj(tr.raw_h[:, 0]).argmax(-1).cpu().numpy()
        hop1_list.append(z1_slots.astype(np.int8))
        for s in range(8):
            hop1_hist[s] += int((z1_slots == s).sum())

        _, dec, addr = ec2.score_single(tr, b.route_a, b.lengths_a, b.answer_a)
        dec_list.append(dec)
        addr_list.append(addr)

        m1 = b.lengths_a == 1
        m2 = b.lengths_a == 2
        d1_n += int(m1.sum())
        d2_n += int(m2.sum())
        d1_a += int((dec[m1, 0] == b.answer_a[m1]).sum())
        d1_r += int((dec[m1, 3] == 1).sum())
        d1_s += int((dec[m1, 4] == 1).sum())
        d1_j += int((dec[m1, 5] == 1).sum())
        d2_a += int((dec[m2, 0] == b.answer_a[m2]).sum())
        d2_r += int((dec[m2, 3] == 1).sum())
        d2_s += int((dec[m2, 4] == 1).sum())
        d2_j += int((dec[m2, 5] == 1).sum())

    metrics = {
        "d1": {"n": d1_n, "answer": d1_a, "route": d1_r, "stop": d1_s, "joint": d1_j},
        "d2": {"n": d2_n, "answer": d2_a, "route": d2_r, "stop": d2_s, "joint": d2_j},
        "occupancy_after_hop0": {
            "distinct_slots": int((hop1_hist > 0).sum()),
            "counts": [int(x) for x in hop1_hist.tolist()],
            "n_total": int(hop1_hist.sum()),
        },
        "soft_eval": bool(soft_eval),
        "temperature": temp,
    }
    arrays = {
        "dec": np.concatenate(dec_list, axis=0),
        "addr": np.concatenate(addr_list, axis=0),
        "hop1_slots": np.concatenate(hop1_list, axis=0),
    }
    return metrics, arrays


def recompute_fresh_d12_from_arrays(dec, addr, batches, hop1_slots=None):
    """Recompute fresh d1/2 joint/answer/route/stop counts (and hop-1 occupancy) from raw arrays."""
    route_gt = np.concatenate([b.route_a for b in batches], axis=0)
    lengths_gt = np.concatenate([b.lengths_a for b in batches], axis=0)
    answer_gt = np.concatenate([b.answer_a for b in batches], axis=0)
    k_graph = int(batches[0].node_ids.shape[1])
    ec2.recompute_metrics_from_decisions(dec, addr, route_gt, lengths_gt, answer_gt, k_graph)
    out = {}
    for depth_tag, d_val in (("d1", 1), ("d2", 2)):
        m = lengths_gt == d_val
        out[depth_tag] = {
            "n": int(m.sum()),
            "answer": int((dec[m, 0] == answer_gt[m]).sum()),
            "route": int((dec[m, 3] == 1).sum()),
            "stop": int((dec[m, 4] == 1).sum()),
            "joint": int((dec[m, 5] == 1).sum()),
        }
    if hop1_slots is not None:
        if hop1_slots.shape != (len(lengths_gt),) or not np.issubdtype(
            hop1_slots.dtype, np.integer
        ):
            raise ValueError(f"invalid hop1_slots shape/dtype: {hop1_slots.shape}")
        if not ((hop1_slots >= 0).all() and (hop1_slots < 8).all()):
            raise ValueError("hop1_slots out of range 0..7")
        hist = [int((hop1_slots == s).sum()) for s in range(8)]
        out["occupancy_after_hop0"] = {
            "distinct_slots": sum(c > 0 for c in hist),
            "counts": hist,
            "n_total": int(len(hop1_slots)),
        }
    return out


def stage1_seed_qualifies(fresh_d12, final_probe, early_stopped, *, smoke=False):
    """Locked Stage 1 per-seed qualification check (hard argmax readiness at step 3,000)."""
    if early_stopped:
        return False
    d1, d2 = fresh_d12["d1"], fresh_d12["d2"]
    d1_ok = (
        (d1["n"] > 0 and d1["joint"] * 100 >= 98 * d1["n"])
        if smoke
        else (d1["n"] == 1536 and d1["joint"] >= STAGE1_D1_FLOOR)
    )
    d2_ok = (
        (d2["n"] > 0 and d2["joint"] * 100 >= 95 * d2["n"])
        if smoke
        else (d2["n"] == 1536 and d2["joint"] >= STAGE1_D2_FLOOR)
    )
    return bool(
        d1_ok
        and d2_ok
        and final_probe["executed_start_slot"] == 0
        and final_probe["round_trip_exact"] == 8
        and final_probe["canonical_decoder_acc"] == 8
        and final_probe["branch_tt_errors"] == 0
    )


def rank_stage1_variants(rows):
    """Locked Stage 1 qualification, ranking, tie-breaks, and zero-qualifier rule (#6108)."""
    by_arm = {}
    for arm_v in STAGE1_ARMS:
        sub = [r for r in rows if r["arm"] == arm_v]
        if not sub:
            continue
        base_arm, variant = parse_arm(arm_v)
        qual_rows = [r for r in sub if r["qualifies"]]
        d2_counts = [r["fresh_d12"]["d2"]["joint"] for r in sub]
        min_gap_qual = (
            min(r["final_probe"]["min_top2_gap"] for r in qual_rows) if qual_rows else -1.0
        )
        by_arm[arm_v] = {
            "arm": arm_v,
            "base_arm": base_arm,
            "variant": variant,
            "qualifying_seeds": [r["seed"] for r in qual_rows],
            "n_qualifying": len(qual_rows),
            "arm_qualifies": len(qual_rows) >= 3,
            "min_d2_joint": min(d2_counts),
            "mean_d2_joint": sum(d2_counts) / len(d2_counts),
            "min_gap_qualifying": min_gap_qual,
            "early_stopped_seeds": [r["seed"] for r in sub if r["early_stopped"]],
        }

    tiers = {}
    for variant in VARIANTS:
        cands = [v for v in by_arm.values() if v["variant"] == variant and v["base_arm"] != "B0"]
        qual = [v for v in cands if v["arm_qualifies"]]
        qual.sort(
            key=lambda v: (
                -v["n_qualifying"],
                -v["min_d2_joint"],
                -v["mean_d2_joint"],
                -v["min_gap_qualifying"],
                SIMPLICITY_ORDER.index(v["base_arm"]),
            )
        )
        selected = [v["arm"] for v in qual[:2]]
        tiers[variant] = {
            "qualifying_non_b0_ranked": [v["arm"] for v in qual],
            "advanced_non_b0": selected,
            "zero_qualifiers_halt": len(selected) == 0,
            "mandatory_controls": (
                ["B0-B", GRU_CONTROL] if variant == "B" else ["B0-A"]
            ),
        }
    return {"per_arm": by_arm, "tiers": tiers}
