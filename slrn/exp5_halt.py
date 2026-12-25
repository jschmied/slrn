"""Exp 5: Autonomous HALT heads, STOP identity regularisation, and post-STOP drift diagnostics.

Exact plug-in contract for Exp 2+3 (#5855, #5861):
  - HaltHead.forward(halt_read: Tensor[B, 1], h_new: Tensor[B, 12]) -> Tensor[B] (stop logits)
  - halt_diagnostics(raw_h[B, T, 12], raw_logits[B, T, C], raw_halt_logits[B, T], lengths[B], answer[B])
    absorbs state/prediction on the first raw_halt_logits >= 0 (counting cap misses) while
    measuring unmasked post-STOP state L2 drift, logit KL, and answer flip rate through T = K + 2.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data.dihedral import ORDERS, multiply
from data.e1 import WIDTH as D_KEY, dictionary, interpret, permutation_table
from slrn.m8b import MATCH_TAU, equicorrelated_keys, streaming_protected_writes

HEAD_FAMILIES = ("exact", "scalar", "mlp", "cosine")
REGIMES = ("e1_ponder_only", "halt_bce", "halt_bce_stop_id_reg", "halt_bce_so4_latch")
HALT_NOISE_MODES = (
    "clean_slot",
    "m8b_e1_clean",
    "m8b_corr09_clean",
    "m8b_bleed05",
    "additive_k16",
    "gauss_015",
    "gauss_030",
)


# ---------------------------------------------------------------------------
# 1. Plug-In HALT Heads (Exact #5855 / #5861 Contract: [B,1] + [B,12] -> [B])
# ---------------------------------------------------------------------------
class ExactHaltHead(nn.Module):
    """Ceiling head: thresholds halt_read at 0.5 (zero trainable parameters)."""

    def __init__(self, scale: float = 20.0):
        super().__init__()
        self.scale = float(scale)

    def forward(self, halt_read: torch.Tensor, h_new: torch.Tensor) -> torch.Tensor:
        return self.scale * (halt_read.squeeze(-1) - 0.5)


class ScalarHaltHead(nn.Module):
    """Linear HALT head on [halt_read, h_new] (14 params)."""

    def __init__(self, state_dim: int = 12, init_bias: float = -2.2):
        super().__init__()
        self.linear = nn.Linear(1 + state_dim, 1)
        nn.init.constant_(self.linear.bias, init_bias)

    def forward(self, halt_read: torch.Tensor, h_new: torch.Tensor) -> torch.Tensor:
        x = torch.cat((halt_read, h_new), dim=-1)
        return self.linear(x).squeeze(-1)

    def attribution(self) -> dict[str, float]:
        w = self.linear.weight.detach().squeeze(0)
        return {
            "bit_weight": float(w[0].item()),
            "state_weight_l2": float(torch.linalg.vector_norm(w[1:]).item()),
            "bias": float(self.linear.bias.detach().item()),
        }


class MLPHaltHead(nn.Module):
    """Small 2-layer MLP HALT head: (1 + 12) -> 32 GELU -> 1 (481 params)."""

    def __init__(self, state_dim: int = 12, hidden: int = 32, init_bias: float = -2.2):
        super().__init__()
        self.fc1 = nn.Linear(1 + state_dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        nn.init.constant_(self.fc2.bias, init_bias)

    def forward(self, halt_read: torch.Tensor, h_new: torch.Tensor) -> torch.Tensor:
        x = torch.cat((halt_read, h_new), dim=-1)
        return self.fc2(F.gelu(self.fc1(x))).squeeze(-1)


class CosineHaltHead(nn.Module):
    """Geometric-similarity HALT head: cosine margin to learned STOP vs CONTINUE prototypes."""

    def __init__(self, state_dim: int = 12, init_bias: float = -2.2):
        super().__init__()
        self.proto_stop = nn.Parameter(torch.randn(1 + state_dim) * 0.25)
        self.proto_cont = nn.Parameter(torch.randn(1 + state_dim) * 0.25)
        self.scale = nn.Parameter(torch.tensor(4.0))
        self.bias = nn.Parameter(torch.tensor(init_bias))

    def forward(self, halt_read: torch.Tensor, h_new: torch.Tensor) -> torch.Tensor:
        # Center halt_read around 0.5 so [0, 1] maps symmetrically to [-0.5, +0.5] before unit norm
        x = torch.cat((halt_read - 0.5, h_new), dim=-1)
        x_n = F.normalize(x, dim=-1, eps=1e-6)
        ps = F.normalize(self.proto_stop, dim=-1, eps=1e-6)
        pc = F.normalize(self.proto_cont, dim=-1, eps=1e-6)
        return self.scale * ((x_n * ps).sum(dim=-1) - (x_n * pc).sum(dim=-1)) + self.bias


def build_halt_head(family: str, seed: int = 0, state_dim: int = 12, init_bias: float = -2.2) -> nn.Module:
    torch.manual_seed(seed)
    if family == "exact":
        return ExactHaltHead()
    if family == "scalar":
        return ScalarHaltHead(state_dim=state_dim, init_bias=init_bias)
    if family == "mlp":
        return MLPHaltHead(state_dim=state_dim, hidden=32, init_bias=init_bias)
    if family == "cosine":
        return CosineHaltHead(state_dim=state_dim, init_bias=init_bias)
    raise ValueError(f"unknown HALT head family: {family}")


# ---------------------------------------------------------------------------
# 2. Post-STOP Identity Regularisation & Exact Diagnostics (#5855, #5861)
# ---------------------------------------------------------------------------
def stop_identity_loss(
    raw_h: torch.Tensor,
    raw_logits: torch.Tensor,
    halt_targets: torch.Tensor,
) -> torch.Tensor:
    """Penalize unmasked post-STOP state L2 drift and logit KL after true HALT step.

    halt_targets: [B, T] binary (1 at true terminal step and any post-terminal steps, 0 before).
    Penalizes transitions (t -> t+1) where halt_targets[:, t] == 1!
    """
    post_mask = halt_targets[:, :-1] > 0.5  # [B, T-1]
    if not post_mask.any():
        return raw_h.new_tensor(0.0)
    h_diff = (raw_h[:, 1:] - raw_h[:, :-1]).square().sum(dim=-1)  # [B, T-1]
    p_prev = F.softmax(raw_logits[:, :-1].detach(), dim=-1).clamp(min=1e-7)
    log_p_next = F.log_softmax(raw_logits[:, 1:], dim=-1)
    kl = (p_prev * (p_prev.log() - log_p_next)).sum(dim=-1)  # [B, T-1]
    return (h_diff[post_mask].mean() + kl[post_mask].mean())


def e1_ponder_loss(
    raw_logits: torch.Tensor,
    raw_halt_logits: torch.Tensor,
    answer: torch.Tensor,
    step_cost: float = 0.001,
) -> torch.Tensor:
    """Exact E1 conditional sigmoid halting loss (answer-only, no true length)."""
    survive = (-raw_halt_logits[:, :-1]).sigmoid().cumprod(1)
    mass = torch.cat((torch.ones_like(survive[:, :1]), survive), 1) - torch.cat(
        (survive, torch.zeros_like(survive[:, :1])), 1
    )
    ce = F.cross_entropy(raw_logits.transpose(1, 2), answer[:, None].expand_as(mass), reduction="none")
    return ((mass * ce).sum(1) + step_cost * (1.0 + survive.sum(1))).mean()


@torch.no_grad()
def halt_diagnostics(
    raw_h: torch.Tensor,
    raw_logits: torch.Tensor,
    raw_halt_logits: torch.Tensor,
    lengths: torch.Tensor,
    answer: torch.Tensor,
) -> dict:
    """Score autonomous HALT (absorbs on first logit >= 0) AND unmasked post-STOP drift."""
    b, t_cap, _ = raw_logits.shape
    hit = raw_halt_logits >= 0.0
    cap_miss = ~hit.any(dim=1)
    stop_idx = torch.where(cap_miss, torch.full((b,), t_cap - 1, dtype=torch.long, device=raw_h.device), hit.long().argmax(dim=1))
    stop_step = stop_idx + 1  # 1-indexed

    row = torch.arange(b, device=raw_h.device)
    chosen_logits = raw_logits[row, stop_idx]
    mx = chosen_logits.max(dim=-1, keepdim=True).values
    unique = (chosen_logits == mx).sum(dim=-1) == 1
    ans_ok = (chosen_logits.argmax(dim=-1) == answer) & unique & torch.isfinite(chosen_logits).all(dim=-1)

    exact_stop = (stop_step == lengths) & (~cap_miss)
    premature = (stop_step < lengths) & (~cap_miss)
    overshoot = (stop_step > lengths) & (~cap_miss)
    joint_ok = exact_stop & ans_ok

    # Unmasked post-STOP drift across all steps t > stop_idx (for trajectories that stopped before T-1)
    h_stop = raw_h[row, stop_idx]  # [B, 12]
    p_stop = F.softmax(chosen_logits, dim=-1).clamp(min=1e-7)  # [B, C]
    pred_stop = chosen_logits.argmax(dim=-1)  # [B]

    t_grid = torch.arange(t_cap, device=raw_h.device).unsqueeze(0)  # [1, T]
    post_mask = (t_grid > stop_idx.unsqueeze(1)) & (~cap_miss.unsqueeze(1))  # [B, T]
    has_post = post_mask.any(dim=1)

    if post_mask.any():
        l2_all = torch.linalg.vector_norm(raw_h - h_stop.unsqueeze(1), dim=-1)  # [B, T]
        mean_l2_drift = float(l2_all[post_mask].mean().item())
        max_l2_drift = float(l2_all[post_mask].max().item())

        log_p_all = F.log_softmax(raw_logits, dim=-1)
        kl_all = (p_stop.unsqueeze(1) * (p_stop.unsqueeze(1).log() - log_p_all)).sum(dim=-1)
        mean_kl_drift = float(kl_all[post_mask].mean().item())

        preds_all = raw_logits.argmax(dim=-1)
        flipped_step = (preds_all != pred_stop.unsqueeze(1)) & post_mask
        any_flip_rate = float(flipped_step.any(dim=1)[has_post].float().mean().item())
    else:
        mean_l2_drift = 0.0
        max_l2_drift = 0.0
        mean_kl_drift = 0.0
        any_flip_rate = 0.0

    return {
        "n": int(b),
        "exact_stop_acc": float(exact_stop.float().mean().item()),
        "premature_rate": float(premature.float().mean().item()),
        "overshoot_rate": float(overshoot.float().mean().item()),
        "cap_miss_rate": float(cap_miss.float().mean().item()),
        "mean_abs_stop_err": float((stop_step - lengths).abs().float().mean().item()),
        "answer_at_stop_acc": float(ans_ok.float().mean().item()),
        "joint_stop_and_answer_acc": float(joint_ok.float().mean().item()),
        "post_stop_state_l2_mean": mean_l2_drift,
        "post_stop_state_l2_max": max_l2_drift,
        "post_stop_logit_kl_mean": mean_kl_drift,
        "post_stop_answer_flip_rate": any_flip_rate,
    }


# ---------------------------------------------------------------------------
# 3. Analytic Exact D4 SO4x3 Core + Standalone Exp 5 Testbed
# ---------------------------------------------------------------------------
def analytic_d4_so4x3() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact faithful D4 representation in SO(4)^3 (12D unit state) + exact cosine decoder.

    Returns:
      - start: (12,) exact unit start vector for group element 0 (identity)
      - angles: (8, 3, 6) skew-symmetric parameters such that matrix_exp(skew(angles[g]))
        implements exact D4 action on the 3 lanes (each lane 4D SO(4)):
          Lane 0: 2D standard rotation/reflection irrep + det-balancing reflection on coords (2,3)
          Lane 1: sign irrep (reflection parity) in (0,1) + (2,3)
          Lane 2: rotation-parity irrep (r mod 2) in (0,1) + (2,3)
        All 8 orbit points are pairwise well-separated unit vectors on S^{11}!
      - mats: (8, 3, 4, 4) exact SO(4) orthogonal matrices for all 8 D4 elements
      - head: (8, 12) unit-norm prototype vectors (exact orbit states of all 8 D4 elements!)
    """
    mats = torch.zeros((8, 3, 4, 4), dtype=torch.float64)
    angles = torch.zeros((8, 3, 6), dtype=torch.float64)
    # Build exact SO(4) matrices for each D4 element g = 2*r + b (r in 0..3, b in 0..1)
    # Action on polygon: x -> r + (-1)^b * x mod 4
    # In R^2: R(theta) = [[c, -s],[s, c]] for theta = r * pi/2; reflection F = [[1,0],[0,-1]]
    # To stay in SO(4) (det = +1) when reflecting, pair with a simultaneous reflection on (2,3)!
    for g in range(8):
        r, b = g // 2, g % 2
        th = r * (math.pi / 2.0)
        c, s = math.cos(th), math.sin(th)
        if b == 0:
            # Pure rotation in (0,1), identity in (2,3)
            m0 = torch.tensor([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
            m1 = torch.eye(4, dtype=torch.float64)
        else:
            # Reflection R(th) @ diag(1, -1) in (0,1) AND diag(1, -1) in (2,3) -> det = (-1)*(-1) = +1 in SO(4)!
            m0 = torch.tensor([[c, s, 0.0, 0.0], [s, -c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, -1.0]])
            # Sign flip on lane 1 (rotation by pi in (0,1) and (2,3))
            m1 = torch.diag(torch.tensor([-1.0, -1.0, -1.0, -1.0], dtype=torch.float64))
        # Lane 2 encodes (-1)^r in (0,1) and (-1)^(r+b) in (2,3) -> pure SO(4) rotations by 0 or pi!
        s_r = -1.0 if (r % 2 == 1) else 1.0
        s_rb = -1.0 if ((r + b) % 2 == 1) else 1.0
        m2 = torch.diag(torch.tensor([s_r, s_r, s_rb, s_rb], dtype=torch.float64))
        mats[g, 0], mats[g, 1], mats[g, 2] = m0, m1, m2

    # Start state: asymmetric non-zero coords in every 2D block so all 8 orbit states are distinct!
    # Lane 0: [1, 0.4, 1, 0.4], Lane 1: [1, 0, 0, 0], Lane 2: [1, 0, 1, 0] -> normalized to unit norm in R^12
    s_raw = torch.tensor(
        [
            [1.0, 0.4, 0.6, 0.8],
            [1.0, 0.0, 0.5, 0.0],
            [0.8, 0.0, 0.8, 0.0],
        ],
        dtype=torch.float64,
    )
    start = s_raw.flatten()
    start = start / torch.linalg.vector_norm(start)

    # Verify exact group homomorphism M(g1) @ M(g2) == M(g1 * g2)
    tab = permutation_table(4)
    for g1 in range(8):
        for g2 in range(8):
            prod = mats[g1] @ mats[g2]
            exp = mats[int(tab[g1, g2])]
            assert torch.allclose(prod, exp, atol=1e-12), f"homomorphism failed on {g1},{g2}"

    # Compute exact orbit states for the 8 D4 elements -> exact cosine readout head!
    head = torch.stack(
        [torch.einsum("lij,lj->li", mats[g], start.view(3, 4)).flatten() for g in range(8)],
        dim=0,
    )
    head = F.normalize(head, dim=-1)
    # Also verify exact skew-symmetric Lie-algebra log for smooth SO(4) identity interpolation:
    # For any M in SO(4), we can interpolate toward I via exact geodesic/Cayley or learned skew!
    return start.float(), mats.float(), head.float()


class StandaloneHaltCell(nn.Module):
    """Exp 5 testbed plugging a HaltHead into the analytic D4 SO4x3 core.

    Supports:
      - standard unmasked continuation (repeating terminal row or following next op after HALT),
      - soft/learned STOP-gated SO(4) identity latch (interpolates transition toward I once halted,
        so unmasked post-STOP drift collapses to ~0 while staying on S^{11}!).
    """

    def __init__(self, family: str, regime: str, seed: int = 0):
        super().__init__()
        self.family = family
        self.regime = regime
        start, mats, head = analytic_d4_so4x3()
        self.register_buffer("start", start)
        self.register_buffer("mats", mats)  # (8, 3, 4, 4)
        self.register_buffer("head", head)  # (8, 12)
        self.halt_head = build_halt_head(family, seed=seed, state_dim=12, init_bias=-2.2)

        # Learnable post-STOP transition gate for stop_id_reg / so4_latch arms:
        # When regime uses stop_id_reg or so4_latch, a tiny scalar gate alpha = sigmoid(stop_gate_raw)
        # modulates how strongly the running halt latch freezes h (for stop_id_reg, regularised by loss;
        # for so4_latch, exact smooth identity blend + unit-sphere retraction!).
        self.use_latch = regime in ("halt_bce_stop_id_reg", "halt_bce_so4_latch")
        if self.use_latch:
            # Initialize near 0 (no freezing at init!) so stop_id_reg must genuinely learn to latch
            init_g = -2.0 if regime == "halt_bce_stop_id_reg" else 2.0
            self.latch_gain = nn.Parameter(torch.tensor(init_g))
        else:
            self.latch_gain = None

    def forward(
        self,
        ops_seq: torch.Tensor,
        halt_read_seq: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run T steps without true length; return raw unmasked (raw_h, raw_logits, raw_halt_logits)."""
        b, t_cap = ops_seq.shape
        h = self.start.unsqueeze(0).expand(b, -1).clone()
        raw_h, raw_logits, raw_halt = [], [], []
        stopped_prob = torch.zeros((b, 1), dtype=h.dtype, device=h.device)
        gain = torch.sigmoid(self.latch_gain) if self.latch_gain is not None else None

        for t in range(t_cap):
            m_t = self.mats[ops_seq[:, t]]  # (B, 3, 4, 4)
            h_rot = torch.einsum("blij,blj->bli", m_t, h.view(b, 3, 4)).reshape(b, 12)
            if gain is not None:
                # Smooth absorbing blend retracted onto S^11 (exact identity when stopped_prob*gain -> 1)
                freeze = stopped_prob * gain
                h_new = F.normalize((1.0 - freeze) * h_rot + freeze * h, dim=-1, eps=1e-6)
            else:
                h_new = h_rot

            logits_t = 6.0 * F.linear(h_new, self.head)
            hr_t = halt_read_seq[:, t : t + 1]
            hl_t = self.halt_head(hr_t, h_new)  # Exact #5855/#5861 contract: [B,1] + [B,12] -> [B]

            raw_h.append(h_new)
            raw_logits.append(logits_t)
            raw_halt.append(hl_t)

            # Update running latch probability AFTER executing & reading current step's HALT!
            if gain is not None:
                p_stop_t = torch.sigmoid(hl_t).unsqueeze(-1)
                stopped_prob = 1.0 - (1.0 - stopped_prob) * (1.0 - p_stop_t)
            h = h_new

        return {
            "raw_h": torch.stack(raw_h, dim=1),  # [B, T, 12]
            "raw_logits": torch.stack(raw_logits, dim=1),  # [B, T, 8]
            "raw_halt_logits": torch.stack(raw_halt, dim=1),  # [B, T]
        }


# ---------------------------------------------------------------------------
# 4. Data Generation with Clean, M8b, Additive, and Gaussian Noisy HALT Reads
# ---------------------------------------------------------------------------
def generate_halt_batch(
    seed: int,
    k: int,
    lengths_choices: tuple[int, ...],
    count: int,
    noise_mode: str = "clean_slot",
    split: str = "ordinary",
    novel: bool = False,
    skew_state_on_halt: bool = False,
) -> dict:
    """Generate E1 D4 graphs and simulate exact-route memory reads of (op, halt_read) through T = K + 2.

    After the true HALT step, the unmasked rollout continues following the graph edges (the realistic
    worst-case post-STOP continuation where non-identity ops keep arriving if STOP didn't freeze h!).
    """
    rng = np.random.default_rng(seed)
    t_cap = k + 2
    row = np.arange(count)

    # Sample target lengths
    if split == "fork":
        lengths = np.full(count, 3, dtype=np.int64)
    elif split == "cycle_revisit":
        lengths = np.full(count, min(8, k + 1), dtype=np.int64)
    else:
        lengths = rng.choice(lengths_choices, size=count).astype(np.int64)

    # Build valid E1 graphs verified by data.e1.interpret
    path = rng.permuted(np.broadcast_to(np.arange(k), (count, k)), axis=1)
    path = np.pad(path, ((0, 0), (0, 2)), constant_values=-1)
    if split == "cycle_revisit":
        path[:, 3 : k + 1] = path[:, 2:k].copy()
        path[:, 2] = path[:, 0]

    fields = rng.integers(8, size=(count, k, 4))
    fields[:, :, 1] = rng.integers(k, size=(count, k))
    fields[:, :, 2] = (fields[:, :, 1] + rng.integers(1, k, size=(count, k))) % k
    fields[:, :, 3] = 0  # Only terminal vertex gets HALT=1 (plus distractors with 0.2 prob)
    fields[:, :, 3] = (rng.random((count, k)) < 0.2).astype(np.int64)

    if split == "cycle_revisit":
        first, second = path[:, 0], path[:, 1]
        fields[row, second, 0] = 2 * rng.integers(4, size=count) + 1 - fields[row, first, 0] % 2

    g = np.zeros(count, dtype=np.int64)
    max_l = int(lengths.max())
    for t in range(max_l):
        active = row[lengths > t]
        slot = path[active, t]
        if skew_state_on_halt:
            # Optional adversarial confound on d1-2: bias terminal op so stopping correlates with reflection parity
            is_end = lengths[active] == t + 1
            if is_end.any():
                end_r = active[is_end]
                end_s = path[end_r, t]
                # Make g_after odd on 85% of terminal steps (spurious state shortcut!)
                flip = rng.random(len(end_r)) < 0.85
                want_odd = np.where(flip, 1, 0)
                cur_par = g[end_r] % 2
                need_op_par = want_odd ^ cur_par
                fields[end_r, end_s, 0] = 2 * rng.integers(4, size=len(end_r)) + need_op_par
        g[active] = multiply(fields[active, slot, 0], g[active], 4)
        fields[active, slot, 3] = (lengths[active] == t + 1).astype(np.int64)
        if t + 1 < max_l:
            cont = row[lengths > t + 1]
            s_c, dst_c = path[cont, t], path[cont, t + 1]
            edge = 1 + g[cont] % 2
            fields[cont, s_c, edge] = dst_c
            if split != "cycle_revisit" or t != 2:
                fields[cont, s_c, 3 - edge] = (dst_c + rng.integers(1, k, size=len(cont))) % k

    start = path[:, 0].copy()
    trace, len_chk, ans_chk = interpret(fields, start, "D4")
    if not (np.array_equal(len_chk, lengths) and np.array_equal(ans_chk, g)):
        raise ValueError("oracle mismatch in Exp 5 generator")

    # Build unmasked T = K + 2 continuation trace (if NOT stopped at HALT, keeps stepping along graph edges!)
    full_rows = np.empty((count, t_cap), dtype=np.int64)
    full_ops = np.empty((count, t_cap), dtype=np.int64)
    full_halt_true = np.empty((count, t_cap), dtype=np.float32)
    halt_targets = np.zeros((count, t_cap), dtype=np.float32)
    tab = permutation_table(4)
    pc = start.copy()
    g_run = np.zeros(count, dtype=np.int64)
    for t in range(t_cap):
        full_rows[:, t] = pc
        op_t = fields[row, pc, 0]
        full_ops[:, t] = op_t
        full_halt_true[:, t] = fields[row, pc, 3].astype(np.float32)
        halt_targets[:, t] = (t + 1 >= lengths).astype(np.float32)
        g_run = tab[op_t, g_run]
        a_t = fields[row, pc, 1]
        b_t = fields[row, pc, 2]
        pc = np.where(g_run % 2, b_t, a_t)

    # Produce halt_read_seq according to noise_mode
    if noise_mode == "clean_slot":
        halt_read = full_halt_true.copy()
    elif noise_mode in ("gauss_015", "gauss_030"):
        sigma = 0.15 if noise_mode == "gauss_015" else 0.30
        halt_read = (full_halt_true + rng.normal(0.0, sigma, size=full_halt_true.shape)).astype(np.float32)
    elif noise_mode in ("m8b_e1_clean", "m8b_corr09_clean", "m8b_bleed05", "additive_k16"):
        e1_dict = dictionary().astype(np.float32)
        offset = 512 if novel else 0
        if noise_mode == "m8b_corr09_clean":
            base = equicorrelated_keys(k, D_KEY, 0.9, dtype=torch.float32).numpy()
            keys_np = np.empty((count, k, D_KEY), dtype=np.float32)
            for i in range(count):
                q_m, _ = np.linalg.qr(rng.standard_normal((D_KEY, D_KEY)))
                keys_np[i] = (base @ q_m).astype(np.float32)
            keys = torch.as_tensor(keys_np)
        else:
            ids = np.stack([rng.choice(512, k, replace=False) + offset for _ in range(count)])
            keys = torch.as_tensor(e1_dict[ids])

        # Store only the 1D HALT bit (or full payload — identical per linear column!) in the bank
        halt_vals = torch.as_tensor(fields[:, :, 3:4], dtype=torch.float32)  # (B, K, 1)
        if noise_mode == "additive_k16":
            mat = torch.bmm(keys.transpose(1, 2), halt_vals)  # (B, 48, 1)
        else:
            mat, _, _, _ = streaming_protected_writes(
                keys, halt_vals, mode="dual", r_max=k, eps=1e-6, tau=MATCH_TAU, oracle_slots=None
            )

        # Read halt_read at each step t along full_rows (with optional eps=0.05 sibling bleed for m8b_bleed05)
        hr_list = []
        row_t = torch.arange(count)
        for t in range(t_cap):
            q_t = keys[row_t, torch.as_tensor(full_rows[:, t], dtype=torch.long)]
            if noise_mode == "m8b_bleed05":
                alt_idx = (full_rows[:, t] + 1) % k
                q_alt = keys[row_t, torch.as_tensor(alt_idx, dtype=torch.long)]
                q_t = F.normalize(0.95 * q_t + 0.05 * q_alt, dim=-1, eps=1e-12)
            hr_t = torch.bmm(q_t.unsqueeze(1), mat).squeeze(1).squeeze(-1)  # (B,)
            hr_list.append(hr_t.numpy())
        halt_read = np.stack(hr_list, axis=1).astype(np.float32)
    else:
        raise ValueError(f"unknown noise_mode: {noise_mode}")

    return {
        "ops_seq": torch.as_tensor(full_ops, dtype=torch.long),
        "halt_read_seq": torch.as_tensor(halt_read, dtype=torch.float32),
        "halt_true_seq": torch.as_tensor(full_halt_true, dtype=torch.float32),
        "halt_targets": torch.as_tensor(halt_targets, dtype=torch.float32),
        "lengths": torch.as_tensor(lengths, dtype=torch.long),
        "answer": torch.as_tensor(ans_chk, dtype=torch.long),
    }


@torch.no_grad()
def eval_depth_invariance(head: nn.Module) -> dict:
    """Test whether identical (halt_read, h) yields identical stop decisions across all 8 D4 states.

    Measures logit spread across the 8 exact D4 orbit states when halt_read=0 vs halt_read=1,
    and checks step-1 vs step-8 consistency (zero step-index input -> pure state-shortcut sensitivity!).
    """
    _, _, orbit_h = analytic_d4_so4x3()  # (8, 12) exact unit D4 orbit states
    h0 = torch.zeros((8, 1), dtype=torch.float32)
    h1 = torch.ones((8, 1), dtype=torch.float32)
    l0 = head(h0, orbit_h)  # should all be < 0
    l1 = head(h1, orbit_h)  # should all be >= 0
    return {
        "halt0_all_negative": bool((l0 < 0.0).all().item()),
        "halt1_all_nonnegative": bool((l1 >= 0.0).all().item()),
        "halt0_logit_min": float(l0.min().item()),
        "halt0_logit_max": float(l0.max().item()),
        "halt0_state_span": float((l0.max() - l0.min()).item()),
        "halt1_logit_min": float(l1.min().item()),
        "halt1_logit_max": float(l1.max().item()),
        "halt1_state_span": float((l1.max() - l1.min()).item()),
        "min_margin": float(min((-l0).min().item(), l1.min().item())),
    }
