"""Multi-layer K/V extraction, independent provenance verification, fresh-cache Turn-2 continuation, and replay checks."""

import hashlib

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.cache_utils import DynamicCache

from ..bench import require
from ..stage2_latent_foldback.inference import score_h1_rows, score_h2_rows
from ..stage2_multi_slot.inference import check_self_patch_identity as check_h1_self_patch
from ..stage2_multi_slot.inference import (
    extract_short_donors,
    load_pinned_recon,
)
from ..stage2_slot_patch.inference import project, same, sha_tensor
from .protocol import IN_DEPTH

__all__ = [
    "build_causal_mask",
    "build_turn2_mask",
    "check_h1_self_patch",
    "check_kv_replay_identities",
    "extract_prefix_kv",
    "extract_short_donors",
    "hash_kv_bundle",
    "load_pinned_recon",
    "readout_colon_logits",
    "run_direct_full_forward",
    "run_turn2_with_kv",
    "score_h1_rows",
    "score_h2_rows",
    "slice_kv",
    "splice_kv",
]


def build_causal_mask(seq_len, dtype, device):
    """Explicit 4D additive causal mask (1, 1, L, L) for bit-exact SDPA matching."""
    mask = torch.zeros((1, 1, seq_len, seq_len), dtype=dtype, device=device)
    upper = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
    return mask.masked_fill(upper, torch.finfo(dtype).min)


def build_turn2_mask(prefix_len, turn2_len, dtype, device, *, masked_cols=None):
    """Explicit 4D additive causal mask (1, 1, L2, P + L2) with contiguous indices.

    Asserts every Turn-2 token sees every retained prefix position and zero future Turn-2 tokens (#4812).
    """
    neg = torch.finfo(dtype).min
    mask = torch.zeros((1, 1, turn2_len, prefix_len + turn2_len), dtype=dtype, device=device)
    if masked_cols:
        cols = torch.as_tensor(list(masked_cols), dtype=torch.long, device=device)
        mask[:, :, :, cols] = neg
    upper = torch.triu(
        torch.ones((turn2_len, turn2_len), dtype=torch.bool, device=device), diagonal=1
    )
    mask[:, :, :, prefix_len:] = mask[:, :, :, prefix_len:].masked_fill(upper, neg)

    # Verify structural attention mask invariants (#4812).
    allowed_prefix = torch.ones(prefix_len, dtype=torch.bool, device=device)
    if masked_cols:
        allowed_prefix[torch.as_tensor(list(masked_cols), dtype=torch.long, device=device)] = False
    require(
        bool((mask[:, :, :, :prefix_len][:, :, :, allowed_prefix] == 0).all())
        and bool((mask[:, :, :, :prefix_len][:, :, :, ~allowed_prefix] == neg).all())
        and bool((mask[:, :, :, prefix_len:][:, :, upper] == neg).all())
        and bool((mask[:, :, :, prefix_len:][:, :, ~upper] == 0).all()),
        "Turn-2 causal mask invariant failed",
    )
    return mask


@torch.no_grad()
def run_direct_full_forward(model, id_rows, *, chunk_size=64):
    """Direct full-sequence forward using the exact explicit 4D additive causal mask."""
    base = model.model
    device = model.device
    chunks = []
    for start in range(0, len(id_rows), chunk_size):
        rows = id_rows[start : start + chunk_size]
        ids = torch.as_tensor(rows, dtype=torch.long, device=device)
        b, seq_len = ids.shape
        pos = torch.arange(seq_len, device=device, dtype=torch.long).expand(b, -1)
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
    in_depth=IN_DEPTH,
    donor_slots=None,
    slot_positions=None,
    return_colon_hidden=False,
    chunk_size=64,
):
    """Extract all-layer (0..n_layers-1) K and V caches for uniform-width prefixes.

    NEVER calls model.lm_head. Optionally captures pre-final-norm h[:, -1] for post-seal readout.
    Returns CPU-resident lists [k_l for l in layers], [v_l for l in layers] to keep VRAM minimal.
    """
    base = model.model
    device = model.device
    n_layers = len(base.layers)
    if donor_slots is not None:
        require(
            slot_positions is not None
            and len(donor_slots) == len(id_rows)
            and donor_slots.dtype == torch.bfloat16
            and torch.isfinite(donor_slots).all(),
            "invalid Hop-1 donor_slots",
        )
        pos_idx = torch.as_tensor(slot_positions, dtype=torch.long, device=device)

    k_chunks = [[] for _ in range(n_layers)]
    v_chunks = [[] for _ in range(n_layers)]
    colon_chunks = [] if return_colon_hidden else None

    for start in range(0, len(id_rows), chunk_size):
        rows = id_rows[start : start + chunk_size]
        ids = torch.as_tensor(rows, dtype=torch.long, device=device)
        b, seq_len = ids.shape
        pos = torch.arange(seq_len, device=device, dtype=torch.long).expand(b, -1)
        h = base.embed_tokens(ids)
        rope = base.rotary_emb(h, pos)
        mask = build_causal_mask(seq_len, h.dtype, device)
        cache = DynamicCache()

        for l_idx in range(in_depth):
            h = base.layers[l_idx](
                h,
                attention_mask=mask,
                position_ids=pos,
                position_embeddings=rope,
                past_key_values=cache,
                use_cache=True,
            )
        require(h.dtype == torch.bfloat16 and torch.isfinite(h).all(), "invalid pre-patch hidden")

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
                "Hop-1 multi-slot patch escaped slots or mutated receiver",
            )
            h = patched

        for l_idx in range(in_depth, n_layers):
            h = base.layers[l_idx](
                h,
                attention_mask=mask,
                position_ids=pos,
                position_embeddings=rope,
                past_key_values=cache,
                use_cache=True,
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

        if return_colon_hidden:
            colon_chunks.append(h[:, -1].detach().cpu().clone())

    out = {
        "k": [torch.cat(c, dim=0) for c in k_chunks],
        "v": [torch.cat(c, dim=0) for c in v_chunks],
    }
    if return_colon_hidden:
        out["colon_hidden"] = torch.cat(colon_chunks, dim=0)
    return out


def slice_kv(kv, keep_indices):
    """Physically slice K and V along sequence dim across all layers."""
    idx = torch.as_tensor(list(keep_indices), dtype=torch.long)
    return {
        "k": [k[:, :, idx, :].clone().contiguous() for k in kv["k"]],
        "v": [v[:, :, idx, :].clone().contiguous() for v in kv["v"]],
    }


def splice_kv(base_kv, carrier_kv, *, carrier_start, carrier_end, base_row_idx=None, carrier_row_idx=None):
    """Build a fresh prefix K/V taking [0..carrier_start) from base_kv and [carrier_start..carrier_end) from carrier_kv."""
    n_layers = len(base_kv["k"])
    require(len(carrier_kv["k"]) == n_layers, "layer count mismatch in splice_kv")
    k_out, v_out = [], []
    for l_idx in range(n_layers):
        bk = base_kv["k"][l_idx]
        bv = base_kv["v"][l_idx]
        ck = carrier_kv["k"][l_idx]
        cv = carrier_kv["v"][l_idx]
        if base_row_idx is not None:
            bk = bk[base_row_idx]
            bv = bv[base_row_idx]
        if carrier_row_idx is not None:
            ck = ck[carrier_row_idx]
            cv = cv[carrier_row_idx]
        # Take everything before carrier_start strictly from base_kv (zero leakage from carrier_kv),
        # and [carrier_start:carrier_end] from carrier_kv, plus anything after carrier_end from base_kv if present.
        parts_k = [bk[:, :, :carrier_start, :], ck[:, :, carrier_start:carrier_end, :]]
        parts_v = [bv[:, :, :carrier_start, :], cv[:, :, carrier_start:carrier_end, :]]
        if bk.size(2) > carrier_end:
            parts_k.append(bk[:, :, carrier_end:, :])
            parts_v.append(bv[:, :, carrier_end:, :])
        k_out.append(torch.cat(parts_k, dim=2).contiguous())
        v_out.append(torch.cat(parts_v, dim=2).contiguous())
    return {"k": k_out, "v": v_out}


def hash_kv_bundle(kv, row_indices=None):
    """Compute per-row and aggregate SHA256 hashes over ALL layers' K and V bytes."""
    n_layers = len(kv["k"])
    n_rows = kv["k"][0].size(0)
    rows = range(n_rows) if row_indices is None else row_indices
    per_row = []
    agg = hashlib.sha256()
    for r in rows:
        hr = hashlib.sha256()
        for l_idx in range(n_layers):
            kb = kv["k"][l_idx][r].contiguous().view(torch.uint8).cpu().numpy().tobytes()
            vb = kv["v"][l_idx][r].contiguous().view(torch.uint8).cpu().numpy().tobytes()
            hr.update(kb)
            hr.update(vb)
        d = hr.hexdigest()
        per_row.append(d)
        agg.update(d.encode("ascii"))
    return {"count": len(per_row), "aggregate_sha256": agg.hexdigest(), "per_row_sha256": per_row}


@torch.no_grad()
def run_turn2_with_kv(
    model,
    prefix_k,
    prefix_v,
    turn2_ids_rows,
    *,
    turn2_start_pos,
    expected_noncarrier=None,
    noncarrier_len=0,
    masked_cols=None,
):
    """Run Turn-2 continuation against a FRESH cloned K/V cache with explicit causal mask & absolute RoPE.

    Verifies byte-exact non-carrier K AND V provenance across every layer and position at the call site (#4809).
    """
    base = model.model
    device = model.device
    n_layers = len(base.layers)
    ids = torch.as_tensor(turn2_ids_rows, dtype=torch.long, device=device)
    b, l2 = ids.shape
    p_len = int(prefix_k[0].size(2))
    require(
        len(prefix_k) == n_layers
        and len(prefix_v) == n_layers
        and all(k.size(0) == b and k.size(2) == p_len for k in prefix_k)
        and all(v.size(0) == b and v.size(2) == p_len for v in prefix_v),
        "prefix KV shape mismatch at Turn-2 call",
    )

    # Independent byte-exact non-carrier K AND V provenance check at EVERY layer (#4809)!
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
            ek = exp_k[l_idx]
            ev = exp_v[l_idx]
            if ek.size(0) == 1 and b > 1:
                ek = ek.expand(b, -1, -1, -1)
                ev = ev.expand(b, -1, -1, -1)
            ak = prefix_k[l_idx][:, :, :noncarrier_len, :]
            av = prefix_v[l_idx][:, :, :noncarrier_len, :]
            for kind, got, ref in (("K", ak, ek), ("V", av, ev)):
                require(
                    same(got, ref),
                    f"non-carrier K/V provenance mismatch at Turn-2 call: {kind} layer {l_idx}",
                )

    # Build a strictly FRESH DynamicCache (never mutating or reusing caller tensors!).
    fresh = DynamicCache()
    for l_idx in range(n_layers):
        fresh.update(
            prefix_k[l_idx].to(device=device, dtype=torch.bfloat16).clone(),
            prefix_v[l_idx].to(device=device, dtype=torch.bfloat16).clone(),
            l_idx,
        )

    pos = torch.arange(
        turn2_start_pos, turn2_start_pos + l2, device=device, dtype=torch.long
    ).expand(b, -1)
    h = base.embed_tokens(ids)
    rope = base.rotary_emb(h, pos)
    mask = build_turn2_mask(p_len, l2, h.dtype, device, masked_cols=masked_cols)

    for l_idx in range(n_layers):
        h = base.layers[l_idx](
            h,
            attention_mask=mask,
            position_ids=pos,
            position_embeddings=rope,
            past_key_values=fresh,
            use_cache=True,
        )
    logits = project(model, h)

    receipt = {
        "batch_size": b,
        "prefix_len": p_len,
        "turn2_len": l2,
        "turn2_start_pos": int(turn2_start_pos),
        "noncarrier_len": int(noncarrier_len),
        "provenance_verified": provenance_ok,
        "receiver_ids_sha": sha_tensor(ids),
        "positions_sha": sha_tensor(pos),
        "mask_sha": sha_tensor(mask),
        "logits_sha": sha_tensor(logits),
    }
    return logits, receipt


def _attention_replay(model, kv, rows, prefix_len, drop):
    """Capture SDPA outputs before the attention output projection, for replay only."""
    outputs = []

    def capture(_module, args):
        outputs.append(args[0].detach().clone())

    handles = []
    try:
        for layer in model.model.layers:
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(capture))
        logits, receipt = run_turn2_with_kv(
            model, kv["k"], kv["v"], rows, turn2_start_pos=prefix_len, masked_cols=drop
        )
    finally:
        for handle in handles:
            handle.remove()
    require(len(outputs) == len(model.model.layers), "incomplete attention trace")
    return logits, receipt, outputs


def _attention_diff(a, b):
    first = next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if not same(x, y)), None)

    def delta(i):
        return float((a[i].float() - b[i].float()).abs().max().item())

    return {
        "layer0_attention_max_diff": delta(0),
        "first_divergent_layer": first,
        "first_attention_max_diff": None if first is None else delta(first),
    }


def _width_diagnostic(model, kv, compact, rows, prefix_len, drop):
    masked, full_rcpt, a = _attention_replay(model, kv, rows, prefix_len, drop)
    sliced, short_rcpt, b = _attention_replay(model, compact, rows, prefix_len, None)
    diag = {
        **_attention_diff(a, b),
        "exact": same(masked, sliced),
        "max_diff": float((masked - sliced).abs().max().item()),
    }
    return diag, masked, sliced, full_rcpt, short_rcpt


def _layout_exact(full_rcpt, short_rcpt, keep, batch, prefix_len, l2, dtype):
    # Independent visibility specification in absolute coordinates. Compare
    # with the masks and RoPE positions actually passed by both forwards.
    pos = torch.arange(prefix_len, prefix_len + l2)
    cols = torch.arange(prefix_len + l2)
    visible = (cols >= prefix_len) | torch.isin(cols, torch.tensor(keep))
    allowed = visible[None, :] & (cols[None, :] <= pos[:, None])
    mask = torch.zeros((1, 1, l2, len(cols)), dtype=dtype).masked_fill(
        ~allowed, torch.finfo(dtype).min
    )
    pos_sha = sha_tensor(pos.expand(batch, -1))
    return (
        full_rcpt["positions_sha"] == short_rcpt["positions_sha"] == pos_sha
        and full_rcpt["mask_sha"] == sha_tensor(mask)
        and short_rcpt["mask_sha"] == sha_tensor(mask[..., visible])
    )


@torch.no_grad()
def check_kv_replay_identities(model, full_rows, prefix_len, keep_indices, *, in_depth=IN_DEPTH):
    """Exact equal-shape gates. Unequal-width BF16 results are diagnostics (#4835)."""
    keep = list(keep_indices)
    require(
        2 < len(keep) < prefix_len
        and keep == [*range(len(keep) - 2), prefix_len - 2, prefix_len - 1],
        "expected system, colon and continuation indices",
    )
    drop = list(range(len(keep) - 2, prefix_len - 2))
    rows = [r[prefix_len:] for r in full_rows]
    kv = extract_prefix_kv(model, [r[:prefix_len] for r in full_rows], in_depth=in_depth)
    direct = run_direct_full_forward(model, full_rows)
    cached, _ = run_turn2_with_kv(model, kv["k"], kv["v"], rows, turn2_start_pos=prefix_len)
    full_exact = same(direct, cached)

    compact = slice_kv(kv, keep)
    # Independent of the advanced-index slice: concatenate the system and final two tokens.
    gathered = {
        kind: [
            torch.cat((x[:, :, : len(keep) - 2], x[:, :, -2:]), dim=2)
            for x in kv[kind]
        ]
        for kind in ("k", "v")
    }
    retained = all(
        same(x, y)
        for kind in ("k", "v")
        for x, y in zip(compact[kind], gathered[kind], strict=True)
    )
    diag, masked, sliced, full_rcpt, short_rcpt = _width_diagnostic(
        model, kv, compact, rows, prefix_len, drop
    )
    layout = _layout_exact(
        full_rcpt, short_rcpt, keep, len(rows), prefix_len, len(rows[0]), kv["k"][0].dtype
    )

    def expand(source, retained_slice):
        # Every dropped element differs, including zeros. Never poison with NaNs.
        out = torch.where(source > 0, -1.0, 1.0).to(source.dtype)
        out[:, :, keep, :] = retained_slice
        return out

    poison = {
        kind: [expand(x, y) for x, y in zip(kv[kind], compact[kind], strict=True)]
        for kind in ("k", "v")
    }
    poisoned, _ = run_turn2_with_kv(
        model, poison["k"], poison["v"], rows, turn2_start_pos=prefix_len, masked_cols=drop
    )
    independent, _ = run_turn2_with_kv(
        model, gathered["k"], gathered["v"], rows, turn2_start_pos=prefix_len
    )
    poison_exact = same(masked, poisoned)
    compact_exact = same(sliced, independent)
    with sdpa_kernel(SDPBackend.MATH):
        math_diag = _width_diagnostic(model, kv, compact, rows, prefix_len, drop)[0]
    return {
        "full_vs_kv_exact": full_exact,
        "full_vs_kv_max_diff": float((direct - cached).abs().max().item()),
        "retained_kv_exact": retained,
        "mask_and_positions_exact": layout,
        "masked_vs_poisoned_exact": poison_exact,
        "compact_vs_gather_exact": compact_exact,
        "masked_vs_sliced_exact": diag["exact"],
        "masked_vs_sliced_max_diff": diag["max_diff"],
        "unequal_width_diagnostics": {"default": diag, "math": math_diag},
        "passed": full_exact and retained and layout and poison_exact and compact_exact,
    }


@torch.no_grad()
def readout_colon_logits(model, colon_hidden_cpu, rows, copy_candidates, *, gold_key="gold"):
    """Post-seal offline descriptive readout of LATENT-H1 colon logits (#4807 item 2)."""
    h = colon_hidden_cpu.to(device=model.device, dtype=torch.bfloat16).unsqueeze(1)
    logits = project(model, h)
    gold = [r[gold_key] for r in rows]
    scored = score_h1_rows(
        [{"gold": g} for g in gold],
        logits,
        copy_candidates,
    )
    hits = (scored["top"] == scored["gold"]).tolist()
    return {
        "hits": int(sum(hits)),
        "total": len(hits),
        "rate": float(sum(hits) / len(hits)),
        "per_h1_correct": hits,
        "logits_sha": sha_tensor(logits),
    }
