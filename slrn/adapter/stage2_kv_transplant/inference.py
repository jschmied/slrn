"""Self-contained shifted-RoPE K/V extraction, block-10 LATENT-H1 injection, #4871 Gate 1 replay, and provenance."""

import hashlib

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from ..bench import require
from ..stage2_multi_slot.inference import (
    check_self_patch_identity as check_h1_self_patch,
    encode_batch as encode_h1_batch,
    extract_short_donors,
    load_pinned_recon,
)
from ..stage2_slot_patch.inference import project, same, sha_tensor
from ..stage2_task_search.experiment import scores
from .protocol import IN_DEPTH

__all__ = [
    "build_causal_mask",
    "build_suffix_mask",
    "carrier_hashes",
    "check_h1_self_patch",
    "check_kv_replay_identities",
    "encode_h1_batch",
    "extract_prefix_kv",
    "extract_short_donors",
    "final_column_donor_hashes",
    "load_pinned_recon",
    "run_direct_full_forward",
    "run_suffix_with_kv",
    "score_h1_rows",
    "score_h2_rows",
    "slice_slot_kv",
]


def build_causal_mask(seq_len, dtype, device):
    """Contiguous 4D additive causal mask (1, 1, L, L) on physical indices."""
    zero = torch.zeros((), dtype=dtype, device=device)
    neg = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    idx = torch.arange(seq_len, dtype=torch.long, device=device)
    return torch.where(idx[None, :] <= idx[:, None], zero, neg).view(1, 1, seq_len, seq_len).contiguous()


def build_suffix_mask(prefix_len, suffix_len, dtype, device):
    """Contiguous 4D additive causal mask (1, 1, L2, P + L2) on physical indices."""
    zero = torch.zeros((), dtype=dtype, device=device)
    neg = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    keys = torch.arange(prefix_len + suffix_len, dtype=torch.long, device=device)[None, :]
    queries = torch.arange(prefix_len, prefix_len + suffix_len, dtype=torch.long, device=device)[:, None]
    mask = torch.where(keys <= queries, zero, neg).view(1, 1, suffix_len, prefix_len + suffix_len).contiguous()
    require(
        bool((mask[:, :, :, :prefix_len] == 0).all())
        and bool((mask[:, :, :, prefix_len:].tril() == 0).all()),
        "suffix causal mask invariant failed",
    )
    return mask


@torch.no_grad()
def run_direct_full_forward(model, id_rows, *, rope_offset=0, chunk_size=64):
    """Monolithic full-sequence forward with explicit 4D additive causal mask."""
    base = model.model
    device = model.device
    chunks = []
    for start in range(0, len(id_rows), chunk_size):
        rows = id_rows[start : start + chunk_size]
        ids = torch.as_tensor(rows, dtype=torch.long, device=device)
        b, seq_len = ids.shape
        pos = torch.arange(rope_offset, rope_offset + seq_len, device=device, dtype=torch.long).expand(b, -1)
        h = base.embed_tokens(ids)
        rope = base.rotary_emb(h, pos)
        mask = build_causal_mask(seq_len, h.dtype, device)
        for layer in base.layers:
            h = layer(
                h,
                attention_mask=mask,
                position_ids=pos,
                position_embeddings=rope,
                use_cache=False,
            )
        chunks.append(project(model, h))
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def extract_prefix_kv(
    model,
    id_rows,
    *,
    rope_offset=0,
    in_depth=IN_DEPTH,
    donor_slots=None,
    slot_positions=None,
    return_logits=False,
    chunk_size=64,
):
    """Extract all-layer K/V caches at contiguous physical indices with shifted RoPE and optional block-10 injection.

    When return_logits=False (all LATENT-H1 and colon-carrier paths), model.lm_head is never called.
    """
    base = model.model
    device = model.device
    n_layers = len(base.layers)
    k_chunks = [[] for _ in range(n_layers)]
    v_chunks = [[] for _ in range(n_layers)]
    logits_chunks = [] if return_logits else None

    if donor_slots is not None:
        require(
            slot_positions is not None
            and len(donor_slots) == len(id_rows)
            and donor_slots.dtype == torch.bfloat16
            and torch.isfinite(donor_slots).all()
            and 0 < in_depth < n_layers,
            "invalid block-10 donor_slots spec",
        )
        pos_idx = torch.as_tensor(list(slot_positions), dtype=torch.long, device=device)

    for start in range(0, len(id_rows), chunk_size):
        rows = id_rows[start : start + chunk_size]
        ids = torch.as_tensor(rows, dtype=torch.long, device=device)
        b, seq_len = ids.shape
        cache_pos = torch.arange(seq_len, device=device, dtype=torch.long)
        pos = torch.arange(rope_offset, rope_offset + seq_len, device=device, dtype=torch.long).expand(b, -1)
        h = base.embed_tokens(ids)
        rope = base.rotary_emb(h, pos)
        mask = build_causal_mask(seq_len, h.dtype, device)
        cache = DynamicCache()

        for l_idx in range(n_layers):
            if donor_slots is not None and l_idx == in_depth:
                require(h.dtype == torch.bfloat16 and torch.isfinite(h).all(), "invalid pre-patch H1 h")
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
                    "LATENT-H1 block-10 patch escaped slots or mutated receiver",
                )
                h = patched

            h = base.layers[l_idx](
                h,
                attention_mask=mask,
                position_ids=pos,
                position_embeddings=rope,
                past_key_values=cache,
                use_cache=True,
                cache_position=cache_pos,
            )

        require(h.dtype == torch.bfloat16 and torch.isfinite(h).all(), "invalid final hidden")
        for l_idx in range(n_layers):
            k_l = cache.layers[l_idx].keys.detach().cpu().contiguous()
            v_l = cache.layers[l_idx].values.detach().cpu().contiguous()
            require(
                k_l.dtype == torch.bfloat16
                and v_l.dtype == torch.bfloat16
                and torch.isfinite(k_l).all()
                and torch.isfinite(v_l).all(),
                f"invalid KV cache layer {l_idx}",
            )
            k_chunks[l_idx].append(k_l)
            v_chunks[l_idx].append(v_l)

        if return_logits:
            logits_chunks.append(project(model, h))

    out = {
        "k": [torch.cat(c, dim=0) for c in k_chunks],
        "v": [torch.cat(c, dim=0) for c in v_chunks],
    }
    if return_logits:
        out["logits"] = torch.cat(logits_chunks, dim=0)
    return out


def slice_slot_kv(kv, slot_idx):
    """Extract a single physical position (shape [N, n_kv_heads, 1, head_dim]) across all layers."""
    return {
        "k": [k[:, :, slot_idx : slot_idx + 1, :].clone().contiguous() for k in kv["k"]],
        "v": [v[:, :, slot_idx : slot_idx + 1, :].clone().contiguous() for v in kv["v"]],
    }


def _slot_row_hash(k_layers, v_layers, row_idx):
    h = hashlib.sha256()
    for k_l, v_l in zip(k_layers, v_layers, strict=True):
        h.update(k_l[row_idx].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        h.update(v_l[row_idx].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def carrier_hashes(slot_kv):
    """Compute per-carrier all-layer SHA256 hashes for byte-exact slot-44 reuse verification (#4900)."""
    n = int(slot_kv["k"][0].size(0))
    require(
        all(k.size(2) == 1 and v.size(2) == 1 for k, v in zip(slot_kv["k"], slot_kv["v"], strict=True)),
        "expected single-token slot_kv",
    )
    return [_slot_row_hash(slot_kv["k"], slot_kv["v"], i) for i in range(n)]


def final_column_donor_hashes(full_kv, *, expected_seq_len):
    """Independently derive expected donor hashes from unsliced full H1 cache final column (#4923)."""
    n = int(full_kv["k"][0].size(0))
    require(
        all(
            k.size(2) == expected_seq_len and v.size(2) == expected_seq_len
            for k, v in zip(full_kv["k"], full_kv["v"], strict=True)
        ),
        f"unexpected unsliced H1 cache seq_len (expected {expected_seq_len})",
    )
    final_k = [k[:, :, -1:, :] for k in full_kv["k"]]
    final_v = [v[:, :, -1:, :] for v in full_kv["v"]]
    return [_slot_row_hash(final_k, final_v, i) for i in range(n)]


@torch.no_grad()
def run_suffix_with_kv(
    model,
    prefix_k,
    prefix_v,
    suffix_ids_rows,
    *,
    rope_offset,
    expected_noncarrier=None,
    noncarrier_len=0,
    expected_slot_hashes=None,
):
    """Run fresh Hop-2 suffix against a cloned contiguous DynamicCache with shifted RoPE and strict provenance."""
    base = model.model
    device = model.device
    n_layers = len(base.layers)
    ids = torch.as_tensor(suffix_ids_rows, dtype=torch.long, device=device)
    b, l2 = ids.shape
    p_len = int(prefix_k[0].size(2))
    require(
        len(prefix_k) == n_layers
        and len(prefix_v) == n_layers
        and all(k.size(0) == b and k.size(2) == p_len for k in prefix_k)
        and all(v.size(0) == b and v.size(2) == p_len for v in prefix_v),
        "prefix KV shape mismatch at Hop-2 suffix call",
    )

    provenance_ok = True
    if expected_noncarrier is not None:
        exp_k, exp_v = expected_noncarrier
        require(
            len(exp_k) == n_layers
            and len(exp_v) == n_layers
            and noncarrier_len > 0
            and p_len >= noncarrier_len,
            "invalid expected_noncarrier spec",
        )
        for l_idx in range(n_layers):
            ak = prefix_k[l_idx][:, :, :noncarrier_len, :]
            av = prefix_v[l_idx][:, :, :noncarrier_len, :]
            if not (same(ak, exp_k[l_idx]) and same(av, exp_v[l_idx])):
                provenance_ok = False
                require(False, f"non-carrier K/V provenance mismatch at layer {l_idx}")

    slot_hash_ok = True
    if expected_slot_hashes is not None:
        require(len(expected_slot_hashes) == b, "expected_slot_hashes length mismatch")
        slot_k = [k[:, :, p_len - 1 : p_len, :] for k in prefix_k]
        slot_v = [v[:, :, p_len - 1 : p_len, :] for v in prefix_v]
        for i, exp_h in enumerate(expected_slot_hashes):
            got_h = _slot_row_hash(slot_k, slot_v, i)
            if got_h != exp_h:
                slot_hash_ok = False
                require(False, f"slot-44 donor carrier hash mismatch row {i}")

    fresh = DynamicCache()
    for l_idx in range(n_layers):
        fresh.update(
            prefix_k[l_idx].to(device=device, dtype=torch.bfloat16).clone(),
            prefix_v[l_idx].to(device=device, dtype=torch.bfloat16).clone(),
            l_idx,
        )

    cache_pos = torch.arange(p_len, p_len + l2, device=device, dtype=torch.long)
    suffix_start = int(rope_offset) + p_len
    pos = torch.arange(suffix_start, suffix_start + l2, device=device, dtype=torch.long).expand(b, -1)
    h = base.embed_tokens(ids)
    rope = base.rotary_emb(h, pos)
    mask = build_suffix_mask(p_len, l2, h.dtype, device)

    for l_idx in range(n_layers):
        h = base.layers[l_idx](
            h,
            attention_mask=mask,
            position_ids=pos,
            position_embeddings=rope,
            past_key_values=fresh,
            use_cache=True,
            cache_position=cache_pos,
        )
    logits = project(model, h)
    receipt = {
        "batch_size": b,
        "prefix_len": p_len,
        "suffix_len": l2,
        "rope_offset": int(rope_offset),
        "suffix_start_pos": suffix_start,
        "noncarrier_len": int(noncarrier_len),
        "provenance_verified": provenance_ok,
        "slot_hash_verified": slot_hash_ok,
        "receiver_ids_sha": sha_tensor(ids),
        "positions_sha": sha_tensor(pos),
        "cache_positions_sha": sha_tensor(cache_pos),
        "mask_sha": sha_tensor(mask),
        "logits_sha": sha_tensor(logits),
    }
    return logits, receipt


@torch.no_grad()
def _native_split_reference(model, prefix_rows, suffix_rows, rope_offset, prod_kv, prod_logits, prod_rcpt):
    """Independent HF native two-call live DynamicCache reference bypassing all production helpers (#4871/#4888)."""
    device = model.device
    dtype = model.model.embed_tokens.weight.dtype
    require(dtype == torch.bfloat16, f"expected BF16 backbone, got {dtype}")
    p_ids = torch.as_tensor(prefix_rows, dtype=torch.long, device=device)
    s_ids = torch.as_tensor(suffix_rows, dtype=torch.long, device=device)
    b, p_len = p_ids.shape
    b2, s_len = s_ids.shape
    require(b == b2, "native split reference batch mismatch")

    p_cpos = torch.arange(0, p_len, dtype=torch.long, device=device)
    s_cpos = torch.arange(p_len, p_len + s_len, dtype=torch.long, device=device)
    p_pos = torch.arange(rope_offset, rope_offset + p_len, dtype=torch.long, device=device).unsqueeze(0).expand(b, -1)
    s_pos = (
        torch.arange(rope_offset + p_len, rope_offset + p_len + s_len, dtype=torch.long, device=device)
        .unsqueeze(0)
        .expand(b, -1)
    )

    zero = torch.zeros((), dtype=dtype, device=device)
    neg = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    p_mask = torch.where(p_cpos[None, :] <= p_cpos[:, None], zero, neg).view(1, 1, p_len, p_len).contiguous()
    s_keys = torch.arange(0, p_len + s_len, dtype=torch.long, device=device)[None, :]
    s_mask = torch.where(s_keys <= s_cpos[:, None], zero, neg).view(1, 1, s_len, p_len + s_len).contiguous()

    live = DynamicCache()
    model.model(
        input_ids=p_ids,
        attention_mask=p_mask,
        position_ids=p_pos,
        past_key_values=live,
        use_cache=True,
        cache_position=p_cpos,
    )
    n_layers = len(model.model.layers)
    kv_exact = (
        len(live.layers) == n_layers
        and len(prod_kv["k"]) == n_layers
        and len(prod_kv["v"]) == n_layers
        and all(
            live.layers[l].keys.dtype == torch.bfloat16
            and live.layers[l].values.dtype == torch.bfloat16
            and bool(torch.isfinite(live.layers[l].keys).all())
            and bool(torch.isfinite(live.layers[l].values).all())
            and same(live.layers[l].keys.detach().cpu(), prod_kv["k"][l])
            and same(live.layers[l].values.detach().cpu(), prod_kv["v"][l])
            for l in range(n_layers)
        )
    )

    out2 = model.model(
        input_ids=s_ids,
        attention_mask=s_mask,
        position_ids=s_pos,
        past_key_values=live,
        use_cache=True,
        cache_position=s_cpos,
    )
    native_logits = model.lm_head(out2.last_hidden_state[:, -1]).float()
    logits_exact = bool(
        torch.isfinite(native_logits).all()
        and torch.isfinite(prod_logits).all()
        and same(native_logits, prod_logits)
    )
    receipt_exact = bool(
        prod_rcpt.get("batch_size") == b
        and prod_rcpt.get("prefix_len") == p_len
        and prod_rcpt.get("suffix_len") == s_len
        and prod_rcpt.get("rope_offset") == int(rope_offset)
        and prod_rcpt.get("suffix_start_pos") == int(rope_offset) + p_len
        and prod_rcpt.get("receiver_ids_sha") == sha_tensor(s_ids)
        and prod_rcpt.get("positions_sha") == sha_tensor(s_pos)
        and prod_rcpt.get("cache_positions_sha") == sha_tensor(s_cpos)
        and prod_rcpt.get("mask_sha") == sha_tensor(s_mask)
    )
    return {
        "rope_offset": int(rope_offset),
        "native_kv_exact": bool(kv_exact),
        "native_logits_exact": logits_exact,
        "native_receipt_exact": receipt_exact,
        "native_split_vs_restored_exact": bool(kv_exact and logits_exact and receipt_exact),
        "native_split_vs_restored_max_diff": float((native_logits - prod_logits).abs().max().item()),
    }


@torch.no_grad()
def check_kv_replay_identities(model, full_rows, prefix_len, *, rope_offset, check_monolithic=False):
    """Exact Gate 1 (#4871/#4888) on given RoPE offset + optional non-gating monolithic diagnostic."""
    prefix_rows = [r[:prefix_len] for r in full_rows]
    suffix_rows = [r[prefix_len:] for r in full_rows]
    kv = extract_prefix_kv(model, prefix_rows, rope_offset=rope_offset)
    cached, cached_rcpt = run_suffix_with_kv(
        model, kv["k"], kv["v"], suffix_rows, rope_offset=rope_offset
    )
    gate1 = _native_split_reference(
        model, prefix_rows, suffix_rows, rope_offset, kv, cached, cached_rcpt
    )
    out = {**gate1, "passed": gate1["native_split_vs_restored_exact"]}
    if check_monolithic:
        direct = run_direct_full_forward(model, full_rows, rope_offset=rope_offset)
        out["full_vs_kv_exact"] = same(direct, cached)
        out["full_vs_kv_max_diff"] = float((direct - cached).abs().max().item())
        out["full_vs_kv_argmax_disagreements"] = int(
            (direct.argmax(dim=1) != cached.argmax(dim=1)).sum().item()
        )
    return out


def score_h1_rows(rows, logits, copy_candidates, *, gold_key="gold"):
    gold = np.asarray([r[gold_key] for r in rows], dtype=np.int64)
    part = scores(logits, [copy_candidates] * len(rows), gold.tolist())
    part["gold"] = gold
    return part


def score_h2_rows(rows, logits, candidates, *, gold_key="gold"):
    """Score alternating (copy, category) Hop-2 rows cleanly with task-specific candidate sets."""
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
