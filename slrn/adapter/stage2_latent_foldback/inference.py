"""Hop 1 tap extraction, Hop 2 single-slot patching, reuse receipts, and offline logit lens."""

import numpy as np
import torch

from ..bench import require
from ..s1_model import blocks
from ..stage2_multi_slot.inference import (
    check_self_patch_identity as check_h1_self_patch,
    extract_short_donors,
    load_pinned_recon,
)
from ..stage2_slot_patch.inference import project, replace, same, sha_tensor
from ..stage2_task_search.experiment import scores
from .protocol import H2_SLOT, IN_DEPTH, SHORT_SLOT
from .ridge import eval_geometry

__all__ = [
    "check_h1_self_patch",
    "check_h2_self_patch",
    "encode_h2_batch",
    "extract_hop1_taps",
    "extract_short_donors",
    "extract_target_prefixes",
    "hash_vectors",
    "load_pinned_recon",
    "logit_lens_readout",
    "run_h2_patch",
    "score_h1_rows",
    "score_h2_rows",
]


@torch.no_grad()
def extract_hop1_taps(
    model,
    id_rows,
    *,
    taps,
    in_depth=IN_DEPTH,
    donor_slots=None,
    slot_positions=None,
    return_logits=False,
    chunk_size=64,
):
    """Run Hop 1 forward pass, tapping post-block states at Answer: colon.

    When return_logits=False (all LATENT-H1 foldback passes), model.lm_head is never called.
    """
    base = model.model
    device = model.device
    n_layers = len(base.layers)
    sorted_taps = tuple(sorted(set(int(t) for t in taps)))
    require(
        len(sorted_taps) > 0 and sorted_taps[0] >= in_depth and sorted_taps[-1] <= n_layers,
        f"invalid taps {sorted_taps} for in_depth={in_depth}, n_layers={n_layers}",
    )
    if donor_slots is not None:
        require(
            slot_positions is not None
            and len(donor_slots) == len(id_rows)
            and donor_slots.dtype == torch.bfloat16
            and torch.isfinite(donor_slots).all(),
            "invalid Hop 1 donor_slots",
        )
        pos_idx = torch.as_tensor(slot_positions, dtype=torch.long, device=device)

    captured = {t: [] for t in sorted_taps}
    logits_chunks = [] if return_logits else None

    for start in range(0, len(id_rows), chunk_size):
        rows = id_rows[start : start + chunk_size]
        ids = torch.as_tensor(rows, dtype=torch.long, device=device)
        b, seq_len = ids.shape
        pos = torch.arange(seq_len, device=device, dtype=torch.long).expand(b, -1)
        h = blocks(base, base.layers[:in_depth], base.embed_tokens(ids), pos)
        require(h.dtype == torch.bfloat16 and torch.isfinite(h).all(), "invalid H1 block-10 h")

        if donor_slots is not None:
            slots_chunk = donor_slots[start : start + chunk_size].to(device=device)
            off_mask = torch.ones(seq_len, dtype=torch.bool, device=device)
            for p in slot_positions:
                off_mask[p] = False
            before_sha = sha_tensor(h)
            off_before = sha_tensor(h[:, off_mask])
            patched = h.clone()
            patched[:, pos_idx, :] = slots_chunk
            off_after = sha_tensor(patched[:, off_mask])
            require(
                off_before == off_after
                and same(patched[:, pos_idx, :], slots_chunk)
                and sha_tensor(h) == before_sha,
                "H1 multi-slot patch escaped slots or mutated receiver",
            )
            h = patched

        prev = in_depth
        for tap in sorted_taps:
            if tap > prev:
                h = blocks(base, base.layers[prev:tap], h, pos)
            require(h.dtype == torch.bfloat16 and torch.isfinite(h).all(), f"invalid H1 tap {tap}")
            captured[tap].append(h[:, -1].detach().clone())
            prev = tap

        if return_logits:
            if prev < n_layers:
                h = blocks(base, base.layers[prev:], h, pos)
            logits_chunks.append(project(model, h))

    out = {"taps": {t: torch.cat(chunks, dim=0) for t, chunks in captured.items()}}
    if return_logits:
        out["logits"] = torch.cat(logits_chunks, dim=0)
    return out


@torch.no_grad()
def extract_target_prefixes(model, prefix_rows, *, depth=IN_DEPTH, slot=H2_SLOT, chunk_size=128):
    """Extract Hop 2 pre-instruction T-prompt slot-44 block-10 residuals (layers 0..depth-1)."""
    base = model.model
    device = model.device
    chunks = []
    for start in range(0, len(prefix_rows), chunk_size):
        rows = prefix_rows[start : start + chunk_size]
        ids = torch.as_tensor(rows, dtype=torch.long, device=device)
        pos = torch.arange(ids.size(1), device=device, dtype=torch.long).expand(ids.size(0), -1)
        h = blocks(base, base.layers[:depth], base.embed_tokens(ids), pos)
        require(h.dtype == torch.bfloat16 and torch.isfinite(h).all(), "invalid target prefix h")
        chunks.append(h[:, slot].detach().clone())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def encode_h2_batch(model, id_rows, *, depth=IN_DEPTH):
    """Encode a uniform-width Hop 2 batch, returning block-depth h and final logits."""
    base = model.model
    device = model.device
    ids = torch.as_tensor(id_rows, dtype=torch.long, device=device)
    pos = torch.arange(ids.size(1), device=device, dtype=torch.long).expand(ids.size(0), -1)
    h_d = blocks(base, base.layers[:depth], base.embed_tokens(ids), pos)
    require(h_d.dtype == torch.bfloat16 and torch.isfinite(h_d).all(), "invalid H2 h_d")
    logits = project(model, blocks(base, base.layers[depth:], h_d, pos))
    return {
        "h": h_d,
        "logits": logits,
        "ids_sha": sha_tensor(ids),
        "logits_sha": sha_tensor(logits),
    }


@torch.no_grad()
def run_h2_patch(model, receiver_h, folded_vectors, *, slot=H2_SLOT, depth=IN_DEPTH):
    """Splice folded vectors into Hop 2 slot 44 at block depth and run frozen blocks depth..end."""
    h, info = replace(receiver_h, folded_vectors, slot)
    base = model.model
    b, seq_len, _ = receiver_h.shape
    pos = torch.arange(seq_len, device=model.device, dtype=torch.long).expand(b, -1)
    logits = project(model, blocks(base, base.layers[depth:], h, pos))
    info["logits"] = sha_tensor(logits)
    return logits, info


@torch.no_grad()
def check_h2_self_patch(model, n_h, n_logits, *, slot=H2_SLOT, depth=IN_DEPTH):
    """Verify bit-exact N-into-N single-slot self-patch identity at Hop 2 slot 44."""
    own = n_h[:, slot].detach().clone()
    y, meta = run_h2_patch(model, n_h, own, slot=slot, depth=depth)
    ok = bool(same(y, n_logits))
    require(ok, "H2 slot-44 self-patch identity failed")
    return {"passed": ok, "logits": meta["logits"], "expected": sha_tensor(n_logits)}


def hash_vectors(vecs):
    """Compute per-vector SHA256 hashes and whole-tensor SHA256 for reuse verification."""
    require(vecs.ndim == 2 and vecs.dtype == torch.bfloat16 and torch.isfinite(vecs).all(), "bad vecs")
    per_vec = [sha_tensor(vecs[i]) for i in range(vecs.size(0))]
    return {
        "count": int(vecs.size(0)),
        "tensor_sha256": sha_tensor(vecs),
        "per_vector_sha256": per_vec,
    }


def score_h1_rows(rows, logits, copy_candidates):
    """Score Hop 1 copy rows against full vocabulary and 120-noun candidate set."""
    gold = np.asarray([r["gold"] for r in rows], dtype=np.int64)
    part = scores(logits, [copy_candidates] * len(rows), gold.tolist())
    part["gold"] = gold
    return part


def score_h2_rows(rows, logits, candidates, *, gold_key="gold"):
    """Score Hop 2 alternating (copy, category) rows cleanly with task-specific candidate sets."""
    n = len(rows)
    require(n > 0 and n % 2 == 0 and len(logits) == n, "H2 batch must have even row count")
    gold = np.asarray([r[gold_key] for r in rows], dtype=np.int64)
    result = {"gold": gold}
    for j, task in enumerate(("copy", "category")):
        require(all(rows[k]["task"] == task for k in range(j, n, 2)), f"H2 task order drift {task}")
        toks = candidates[task]
        part = scores(logits[j::2], [toks] * (n // 2), gold[j::2].tolist())
        result[f"{task}_logits"] = part.pop("candidate")
        for k, v in part.items():
            if k not in result:
                result[k] = np.empty(n, dtype=v.dtype)
            result[k][j::2] = v
    return result


@torch.no_grad()
def logit_lens_readout(model, vecs_bf16, h1_rows, category_tokens, target_eval_bf16, mu_target_fp32):
    """Strictly offline descriptive lm_head(final_norm(.)) readout + N_eval geometry."""
    device = model.device
    v = vecs_bf16.to(device=device, dtype=torch.bfloat16)
    require(v.ndim == 2 and len(v) == len(h1_rows) and torch.isfinite(v).all(), "bad logit lens input")
    logits = model.lm_head(model.model.norm(v.unsqueeze(1)))[:, 0].float()
    require(torch.isfinite(logits).all(), "nonfinite logit lens logits")

    gold_nouns = torch.as_tensor([r["gold"] for r in h1_rows], dtype=torch.long, device=device)
    cat_toks = torch.as_tensor(category_tokens, dtype=torch.long, device=device)
    gold_cats = torch.as_tensor(
        [category_tokens[("animal", "food", "occupation", "vehicle").index(r["label"])] for r in h1_rows],
        dtype=torch.long,
        device=device,
    )

    top_val, top_id = logits.max(dim=1)
    # Deterministic tie-breaking: lowest ID on ties.
    ties = logits == top_val[:, None]
    vocab_idx = torch.arange(logits.size(1), device=device, dtype=torch.long)
    top_id = torch.where(ties, vocab_idx[None, :], torch.iinfo(torch.long).max).amin(dim=1)

    gold_scores = logits.gather(1, gold_nouns[:, None]).squeeze(1)
    # 1-indexed rank: count strictly greater + count equal with smaller token id + 1.
    strictly_better = (logits > gold_scores[:, None]).sum(dim=1)
    equal_lower = ((logits == gold_scores[:, None]) & (vocab_idx[None, :] < gold_nouns[:, None])).sum(dim=1)
    ranks = (strictly_better + equal_lower + 1).cpu().numpy()

    other_scores = logits.scatter(1, gold_nouns[:, None], -torch.inf).max(dim=1).values
    margins = (gold_scores - other_scores).cpu().numpy()

    top1_noun = int((top_id == gold_nouns).sum().item())
    top5_noun = int((ranks <= 5).sum())
    top1_cat = int((top_id == gold_cats).sum().item())
    top1_any_cat = int(torch.isin(top_id, cat_toks).sum().item())

    # N_eval geometry against Hop 2 T block-10 slot-44 target (centered using N_train mu_target).
    pred_fp64 = v.detach().cpu().to(torch.float64).numpy()
    targ_fp64 = target_eval_bf16.detach().cpu().to(torch.float64).numpy()
    mu_fp64 = mu_target_fp32.detach().cpu().to(torch.float64).numpy()
    geom = eval_geometry(pred_fp64, targ_fp64, mu_fp64)
    norms = np.linalg.norm(pred_fp64, axis=1)

    n = len(h1_rows)
    return {
        "n": n,
        "top1_noun_hits": top1_noun,
        "top1_noun_rate": float(top1_noun / n),
        "top5_noun_hits": top5_noun,
        "top5_noun_rate": float(top5_noun / n),
        "top1_gold_category_hits": top1_cat,
        "top1_gold_category_rate": float(top1_cat / n),
        "top1_any_category_hits": top1_any_cat,
        "median_gold_noun_rank": float(np.median(ranks)),
        "mean_gold_noun_rank": float(np.mean(ranks)),
        "mean_gold_noun_margin": float(np.mean(margins)),
        "mean_l2_norm": float(np.mean(norms)),
        "std_l2_norm": float(np.std(norms)),
        "eval_geometry_vs_h2_t": geom,
    }
