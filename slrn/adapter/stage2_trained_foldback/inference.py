"""Frozen LATENT-H1 extraction, differentiable block-10 slot-44 patching, fit geometry, and scoring."""

import numpy as np
import torch

from ..bench import require
from ..s1_model import blocks
from ..stage2_latent_foldback.inference import (
    check_h1_self_patch,
    check_h2_self_patch,
    encode_h2_batch,
    extract_hop1_taps,
    extract_short_donors,
    extract_target_prefixes,
    hash_vectors,
    load_pinned_recon,
    run_h2_patch,
    score_h1_rows,
    score_h2_rows,
)
from ..stage2_slot_patch.inference import project, same, sha_tensor
from ..stage2_task_search.experiment import scores
from .protocol import H2_SLOT, IN_DEPTH

__all__ = [
    "check_h1_self_patch",
    "check_h2_self_patch",
    "encode_h2_batch",
    "encode_h2_prefix_h10",
    "extract_hop1_taps",
    "extract_short_donors",
    "extract_target_prefixes",
    "fit_geometry",
    "hash_vectors",
    "load_pinned_recon",
    "run_h2_patch",
    "run_h2_patch_differentiable",
    "score_h1_rows",
    "score_h2_rows",
    "score_val_copy_rows",
]


@torch.no_grad()
def encode_h2_prefix_h10(model, id_rows, *, depth=IN_DEPTH, chunk_size=64):
    """Pre-extract frozen layers 0..depth-1 hidden states for neutral Hop-2 receivers."""
    base = model.model
    device = model.device
    chunks = []
    for start in range(0, len(id_rows), chunk_size):
        rows = id_rows[start : start + chunk_size]
        ids = torch.as_tensor(rows, dtype=torch.long, device=device)
        pos = torch.arange(ids.size(1), device=device, dtype=torch.long).expand(ids.size(0), -1)
        h = blocks(base, base.layers[:depth], base.embed_tokens(ids), pos)
        require(h.dtype == torch.bfloat16 and bool(torch.isfinite(h).all()), "invalid H2 h10")
        chunks.append(h.detach().clone())
    return torch.cat(chunks, dim=0)


def run_h2_patch_differentiable(model, receiver_h_bf16, pred_fp32, *, slot=H2_SLOT, depth=IN_DEPTH):
    """Differentiably splice pred_fp32 (cast to BF16) into block-10 slot 44 and run frozen layers depth..end."""
    b, seq_len, dim = receiver_h_bf16.shape
    require(
        pred_fp32.shape == (b, dim)
        and receiver_h_bf16.dtype == torch.bfloat16
        and not receiver_h_bf16.requires_grad,
        "invalid differentiable patch inputs",
    )
    pred_bf16 = pred_fp32.to(dtype=torch.bfloat16)
    h = receiver_h_bf16.clone()
    h[:, slot, :] = pred_bf16
    base = model.model
    pos = torch.arange(seq_len, device=model.device, dtype=torch.long).expand(b, -1)
    h_out = blocks(base, base.layers[depth:], h, pos)
    return project(model, h_out)


def fit_geometry(pred_fp64, targ_fp64, mu_fp64):
    """Centered cosine, relative L2 error, and norm ratio vs target block-10 h_10*."""
    p = np.asarray(pred_fp64, dtype=np.float64)
    t = np.asarray(targ_fp64, dtype=np.float64)
    m = np.asarray(mu_fp64, dtype=np.float64)
    pc = p - m
    tc = t - m
    p_norm = np.linalg.norm(p, axis=1)
    t_norm = np.linalg.norm(t, axis=1)
    pc_norm = np.linalg.norm(pc, axis=1)
    tc_norm = np.linalg.norm(tc, axis=1)
    denom = np.maximum(pc_norm * tc_norm, 1e-12)
    ccos = float(np.mean(np.sum(pc * tc, axis=1) / denom))
    rel_l2 = float(np.mean(np.linalg.norm(p - t, axis=1) / np.maximum(t_norm, 1e-12)))
    norm_ratio = float(np.mean(p_norm) / max(float(np.mean(t_norm)), 1e-12))
    return {"ccos": ccos, "rel_l2": rel_l2, "norm_ratio": norm_ratio}


def score_val_copy_rows(rows, logits, val_candidates):
    """Score validation Hop-2 copy rows (full-vocab greedy + candidate set + exact NLL)."""
    gold = np.asarray([r["gold"] for r in rows], dtype=np.int64)
    part = scores(logits, [val_candidates] * len(rows), gold.tolist())
    part["gold"] = gold
    return part
