"""Multi-slot block-10 residual patching, pinned Step 2 adapter loading and scoring."""

import numpy as np
import torch
from safetensors.torch import load_file

from ..bench import require
from ..s1_model import blocks
from ..stage0 import sha
from ..stage2_native_recon.adapters import ResidualRecon
from ..stage2_slot_patch.inference import project, same, sha_tensor
from ..stage2_task_search.experiment import scores
from .protocol import DEPTH, SHORT_SLOT, STEP2_RES_RECON_SHA


def load_pinned_recon(path, model, *, strict_pin=True):
    """Load Step 2 RES-RECON.safetensors with exact SHA256 verification and freeze."""
    pin = sha(path)
    if strict_pin:
        require(pin == STEP2_RES_RECON_SHA, f"RES-RECON weight pin drift: {pin}")
    sd = load_file(path, device="cpu")
    require(set(sd) == {"A", "B", "b", "mu"}, "RES-RECON state_dict keys drift")
    dim = int(model.config.hidden_size)
    rank = int(sd["A"].shape[0])
    require(
        sd["A"].shape == (rank, dim)
        and sd["B"].shape == (dim, rank)
        and sd["b"].shape == (dim,)
        and sd["mu"].shape == (dim,)
        and all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in sd.values()),
        "RES-RECON tensor shape/dtype drift",
    )
    mod = ResidualRecon(dim, rank=rank, mu=sd["mu"], device=model.device)
    mod.load_state_dict({k: v.to(model.device) for k, v in sd.items()}, strict=True)
    mod.eval().requires_grad_(False)
    return mod, {
        "sha256": pin,
        "rank": rank,
        "dim": dim,
        "params": int(sum(p.numel() for p in mod.parameters())),
    }


@torch.no_grad()
def extract_short_donors(model, donor_ids_list, *, depth=DEPTH, slot=SHORT_SLOT, chunk_size=128):
    """Extract block-10 residual at index 8 for all unique 9-token short donors (layers 0..9 only)."""
    base = model.model
    device = model.device
    chunks = []
    for start in range(0, len(donor_ids_list), chunk_size):
        rows = donor_ids_list[start : start + chunk_size]
        ids = torch.as_tensor(rows, dtype=torch.long, device=device)
        pos = torch.arange(ids.size(1), device=device, dtype=torch.long).expand(ids.size(0), -1)
        h = blocks(base, base.layers[:depth], base.embed_tokens(ids), pos)
        require(h.dtype == torch.bfloat16 and torch.isfinite(h).all(), "invalid donor hidden")
        chunks.append(h[:, slot].detach().clone())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def encode_batch(model, id_rows, *, depth=DEPTH):
    """Run full forward on a uniform-width batch, returning h at block depth and final logits."""
    base = model.model
    device = model.device
    ids = torch.as_tensor(id_rows, dtype=torch.long, device=device)
    pos = torch.arange(ids.size(1), device=device, dtype=torch.long).expand(ids.size(0), -1)
    h_d = blocks(base, base.layers[:depth], base.embed_tokens(ids), pos)
    require(h_d.dtype == torch.bfloat16 and torch.isfinite(h_d).all(), "invalid batch h_d")
    h_end = blocks(base, base.layers[depth:], h_d, pos)
    logits = project(model, h_end)
    return {
        "h": h_d,
        "logits": logits,
        "ids_sha": sha_tensor(ids),
        "pos_sha": sha_tensor(pos),
        "logits_sha": sha_tensor(logits),
    }


@torch.no_grad()
def run_multi_slot_patch(model, receiver_h, donor_slots, slot_positions, *, depth=DEPTH):
    """Splice K donor slot vectors simultaneously into receiver_h at slot_positions and continue."""
    b, seq_len, dim = receiver_h.shape
    k = len(slot_positions)
    require(
        donor_slots.shape == (b, k, dim)
        and receiver_h.dtype == torch.bfloat16
        and donor_slots.dtype == torch.bfloat16
        and torch.isfinite(donor_slots).all(),
        "invalid multi-slot patch shape or dtype",
    )
    before_sha = sha_tensor(receiver_h)
    off_mask = torch.ones(seq_len, dtype=torch.bool, device=receiver_h.device)
    for p in slot_positions:
        off_mask[p] = False
    off_before = sha_tensor(receiver_h[:, off_mask])

    h = receiver_h.clone()
    pos_idx = torch.as_tensor(slot_positions, dtype=torch.long, device=receiver_h.device)
    h[:, pos_idx, :] = donor_slots

    off_after = sha_tensor(h[:, off_mask])
    require(
        off_before == off_after
        and same(h[:, pos_idx, :], donor_slots)
        and sha_tensor(receiver_h) == before_sha,
        "multi-slot patch escaped slots or mutated receiver",
    )
    base = model.model
    pos = torch.arange(seq_len, device=model.device, dtype=torch.long).expand(b, -1)
    y = project(model, blocks(base, base.layers[depth:], h, pos))
    return y, {
        "before": before_sha,
        "off_before": off_before,
        "off_after": off_after,
        "slots_sha": sha_tensor(donor_slots),
        "logits": sha_tensor(y),
    }


@torch.no_grad()
def check_self_patch_identity(model, n_h, n_logits, slot_positions, *, depth=DEPTH):
    """Verify bit-exact N-into-N multi-slot self-patch identity across all K slots."""
    pos_idx = torch.as_tensor(slot_positions, dtype=torch.long, device=n_h.device)
    own_slots = n_h[:, pos_idx, :].detach().clone()
    y, meta = run_multi_slot_patch(model, n_h, own_slots, slot_positions, depth=depth)
    ok = bool(same(y, n_logits))
    require(ok, "multi-slot self-patch identity failed")
    return {"passed": ok, "logits": meta["logits"], "expected": sha_tensor(n_logits)}


def score_batch(batch, logits, candidates):
    rows = batch["rows"]
    gold = np.asarray([r["gold"] for r in rows], dtype=np.int64)
    part = scores(logits, [candidates] * len(rows), gold.tolist())
    part["gold"] = gold
    return part
