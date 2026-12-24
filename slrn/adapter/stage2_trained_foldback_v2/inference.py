"""Frozen LATENT-H1 dual-tap extraction, differentiable copy & semantic patching, FP32 KL distillation, and scoring."""

import torch
import torch.nn.functional as F

from ..bench import require
from ..s1_model import blocks
from ..stage2_multi_slot.inference import run_multi_slot_patch
from ..stage2_slot_patch.inference import same, sha_tensor
from ..stage2_trained_foldback.inference import (
    check_h1_self_patch,
    check_h2_self_patch,
    encode_h2_batch,
    encode_h2_prefix_h10,
    extract_hop1_taps,
    extract_short_donors,
    extract_target_prefixes,
    fit_geometry,
    hash_vectors,
    load_pinned_recon,
    run_h2_patch,
    run_h2_patch_differentiable,
    score_h1_rows,
    score_h2_rows,
    score_val_copy_rows,
)
from .protocol import DISTILL_TEMP, H2_SLOT, IN_DEPTH

__all__ = [
    "check_h1_self_patch",
    "check_h1_self_patch_receipt",
    "check_h2_self_patch",
    "check_h2_self_patch_receipt",
    "compute_sem_distill_loss",
    "encode_h2_batch",
    "encode_h2_prefix_h10",
    "extract_hop1_taps",
    "extract_sem_teacher_states",
    "extract_short_donors",
    "extract_target_prefixes",
    "fit_geometry",
    "hash_vectors",
    "load_pinned_recon",
    "offline_logit_lens_top1",
    "run_h2_patch",
    "run_h2_patch_differentiable",
    "run_h2_patch_differentiable_postnorm",
    "score_h1_rows",
    "score_h2_rows",
    "score_val_copy_rows",
]


@torch.no_grad()
def check_h1_self_patch_receipt(model, n_h, n_logits, slot_positions, *, depth=IN_DEPTH):
    """Non-throwing bit-exact multi-slot self-patch check returning a receipt dict."""
    pos_idx = torch.as_tensor(slot_positions, dtype=torch.long, device=n_h.device)
    own = n_h[:, pos_idx, :].detach().clone()
    y, meta = run_multi_slot_patch(model, n_h, own, slot_positions, depth=depth)
    ok = bool(same(y, n_logits))
    return {"passed": ok, "logits": meta["logits"], "expected": sha_tensor(n_logits)}


@torch.no_grad()
def check_h2_self_patch_receipt(model, n_h, n_logits, *, slot=H2_SLOT, depth=IN_DEPTH):
    """Non-throwing bit-exact single-slot self-patch check returning a receipt dict."""
    own = n_h[:, slot].detach().clone()
    y, meta = run_h2_patch(model, n_h, own, slot=slot, depth=depth)
    ok = bool(same(y, n_logits))
    return {"passed": ok, "logits": meta["logits"], "expected": sha_tensor(n_logits)}


@torch.no_grad()
def extract_sem_teacher_states(model, id_rows, *, chunk_size=64):
    """Extract post-final-norm final-position ('Answer:') hidden states on true-word semantic prompts."""
    base = model.model
    device = model.device
    chunks = []
    for start in range(0, len(id_rows), chunk_size):
        rows = id_rows[start : start + chunk_size]
        ids = torch.as_tensor(rows, dtype=torch.long, device=device)
        pos = torch.arange(ids.size(1), device=device, dtype=torch.long).expand(ids.size(0), -1)
        h = blocks(base, base.layers, base.embed_tokens(ids), pos)
        h_last = base.norm(h[:, -1, :])
        require(
            h_last.dtype == torch.bfloat16 and bool(torch.isfinite(h_last).all()),
            "invalid semantic teacher hidden state",
        )
        chunks.append(h_last.detach().cpu().contiguous())
    return torch.cat(chunks, dim=0)


def run_h2_patch_differentiable_postnorm(
    model, receiver_h_bf16, pred_fp32, *, slot=H2_SLOT, depth=IN_DEPTH
):
    """Differentiably patch block-10 slot 44 on neutral semantic prompt; return post-norm 'Answer:' state & logits."""
    b, seq_len, dim = receiver_h_bf16.shape
    require(
        pred_fp32.shape == (b, dim)
        and receiver_h_bf16.dtype == torch.bfloat16
        and not receiver_h_bf16.requires_grad,
        "invalid differentiable semantic patch inputs",
    )
    pred_bf16 = pred_fp32.to(dtype=torch.bfloat16)
    h = receiver_h_bf16.clone()
    h[:, slot, :] = pred_bf16
    base = model.model
    pos = torch.arange(seq_len, device=model.device, dtype=torch.long).expand(b, -1)
    h_out = blocks(base, base.layers[depth:], h, pos)
    h_student = base.norm(h_out[:, -1, :])
    logits_student = model.lm_head(h_student)
    return h_student, logits_student


def compute_sem_distill_loss(
    model,
    h_sem_student,
    logits_student,
    h_sem_teacher,
    *,
    temperature=DISTILL_TEMP,
):
    """Exact FP32 teacher->student full-vocab KL (summed over vocab, averaged over batch) + post-norm cosine."""
    t_f = float(temperature)
    require(t_f > 0.0, f"temperature must be positive, got {t_f}")
    h_t_dev = h_sem_teacher.to(device=model.device, dtype=torch.bfloat16)
    with torch.no_grad():
        logits_t = model.lm_head(h_t_dev).float()
        scaled_t = logits_t / t_f
        p_t = F.softmax(scaled_t, dim=-1)
        log_p_t = F.log_softmax(scaled_t, dim=-1)
    log_q_s = F.log_softmax(logits_student.float() / t_f, dim=-1)
    kl_per_ex = (p_t * (log_p_t - log_q_s)).sum(dim=-1)
    l_kl = (t_f * t_f) * kl_per_ex.mean()
    l_cos = (1.0 - F.cosine_similarity(h_sem_student.float(), h_t_dev.float(), dim=-1)).mean()
    return l_cos + l_kl, l_cos, l_kl


@torch.no_grad()
def offline_logit_lens_top1(model, h_late_bf16, gold_ids, *, chunk_size=256):
    """Non-gating offline logit-lens top-1 diagnostic on pre-extracted LATENT-H1 block-28 states."""
    base = model.model
    device = model.device
    hits = 0
    total = len(gold_ids)
    for start in range(0, total, chunk_size):
        h_chunk = h_late_bf16[start : start + chunk_size].to(device=device, dtype=torch.bfloat16)
        logits = model.lm_head(base.norm(h_chunk)).float()
        preds = logits.argmax(dim=-1).cpu().tolist()
        golds = gold_ids[start : start + chunk_size]
        hits += sum(int(p == g) for p, g in zip(preds, golds, strict=True))
    return {"hits": hits, "total": total, "rate": float(hits / total) if total else 0.0}
