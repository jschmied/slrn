"""Self-contained K/V extraction, #4835 equal-shape exact replay gates, fresh-cache Turn 2, and scoring."""

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.cache_utils import DynamicCache

from ..bench import require
from ..stage2_slot_patch.inference import project, same, sha_tensor
from ..stage2_task_search.experiment import scores

__all__ = [
    "build_causal_mask",
    "build_turn2_mask",
    "check_kv_replay_identities",
    "extract_prefix_kv",
    "run_direct_full_forward",
    "run_turn2_with_kv",
    "score_task_rows",
    "slice_kv",
]


def build_causal_mask(seq_len, dtype, device):
    """Explicit 4D additive causal mask (1, 1, L, L) for bit-exact SDPA matching."""
    mask = torch.zeros((1, 1, seq_len, seq_len), dtype=dtype, device=device)
    upper = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
    return mask.masked_fill(upper, torch.finfo(dtype).min)


def build_turn2_mask(prefix_len, turn2_len, dtype, device, *, masked_cols=None):
    """Explicit 4D additive causal mask (1, 1, L2, P + L2) with contiguous indices."""
    neg = torch.finfo(dtype).min
    mask = torch.zeros((1, 1, turn2_len, prefix_len + turn2_len), dtype=dtype, device=device)
    if masked_cols:
        cols = torch.as_tensor(list(masked_cols), dtype=torch.long, device=device)
        mask[:, :, :, cols] = neg
    upper = torch.triu(
        torch.ones((turn2_len, turn2_len), dtype=torch.bool, device=device), diagonal=1
    )
    mask[:, :, :, prefix_len:] = mask[:, :, :, prefix_len:].masked_fill(upper, neg)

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
    """Direct full-sequence forward using explicit 4D additive causal mask."""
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
def extract_prefix_kv(model, id_rows, *, chunk_size=64):
    """Extract all-layer K and V caches for uniform-width text prefixes."""
    base = model.model
    device = model.device
    n_layers = len(base.layers)
    k_chunks = [[] for _ in range(n_layers)]
    v_chunks = [[] for _ in range(n_layers)]

    for start in range(0, len(id_rows), chunk_size):
        rows = id_rows[start : start + chunk_size]
        ids = torch.as_tensor(rows, dtype=torch.long, device=device)
        b, seq_len = ids.shape
        pos = torch.arange(seq_len, device=device, dtype=torch.long).expand(b, -1)
        h = base.embed_tokens(ids)
        rope = base.rotary_emb(h, pos)
        mask = build_causal_mask(seq_len, h.dtype, device)
        cache = DynamicCache()
        for l_idx in range(n_layers):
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

    return {
        "k": [torch.cat(c, dim=0) for c in k_chunks],
        "v": [torch.cat(c, dim=0) for c in v_chunks],
    }


def slice_kv(kv, keep_indices):
    idx = torch.as_tensor(list(keep_indices), dtype=torch.long)
    return {
        "k": [k[:, :, idx, :].clone().contiguous() for k in kv["k"]],
        "v": [v[:, :, idx, :].clone().contiguous() for v in kv["v"]],
    }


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
    """Run Turn-2 continuation against a fresh cloned K/V cache with byte-exact K/V provenance."""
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
                if not same(got, ref):
                    provenance_ok = False
                    require(
                        False,
                        f"non-carrier K/V provenance mismatch at Turn-2 call: {kind} layer {l_idx}",
                    )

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
def _native_split_reference(model, prefix_rows, turn2_rows, prod_kv, prod_logits, prod_rcpt):
    """Independent HF native two-call live DynamicCache reference bypassing all production helpers (#4871)."""
    device = model.device
    dtype = model.model.embed_tokens.weight.dtype
    require(dtype == torch.bfloat16, f"expected BF16 backbone, got {dtype}")
    p_ids = torch.as_tensor(prefix_rows, dtype=torch.long, device=device)
    t_ids = torch.as_tensor(turn2_rows, dtype=torch.long, device=device)
    b, p_len = p_ids.shape
    b2, t_len = t_ids.shape
    require(b == b2, "native split reference batch mismatch")

    p_cache_pos = torch.arange(0, p_len, dtype=torch.long, device=device)
    t_cache_pos = torch.arange(p_len, p_len + t_len, dtype=torch.long, device=device)
    p_pos = p_cache_pos.unsqueeze(0).expand(b, -1)
    t_pos = t_cache_pos.unsqueeze(0).expand(b, -1)

    zero = torch.zeros((), dtype=dtype, device=device)
    neg = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    p_keys = torch.arange(0, p_len, dtype=torch.long, device=device)[None, :]
    p_mask = torch.where(p_keys <= p_cache_pos[:, None], zero, neg).view(1, 1, p_len, p_len).contiguous()
    t_keys = torch.arange(0, p_len + t_len, dtype=torch.long, device=device)[None, :]
    t_mask = torch.where(t_keys <= t_cache_pos[:, None], zero, neg).view(1, 1, t_len, p_len + t_len).contiguous()

    live = DynamicCache()
    model.model(
        input_ids=p_ids,
        attention_mask=p_mask,
        position_ids=p_pos,
        past_key_values=live,
        use_cache=True,
        cache_position=p_cache_pos,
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
        input_ids=t_ids,
        attention_mask=t_mask,
        position_ids=t_pos,
        past_key_values=live,
        use_cache=True,
        cache_position=t_cache_pos,
    )
    # HF Qwen2Model.forward already applies final RMSNorm before returning last_hidden_state.
    native_logits = model.lm_head(out2.last_hidden_state[:, -1]).float()
    logits_exact = bool(
        torch.isfinite(native_logits).all()
        and torch.isfinite(prod_logits).all()
        and same(native_logits, prod_logits)
    )
    receipt_exact = bool(
        prod_rcpt.get("batch_size") == b
        and prod_rcpt.get("prefix_len") == p_len
        and prod_rcpt.get("turn2_len") == t_len
        and prod_rcpt.get("turn2_start_pos") == p_len
        and prod_rcpt.get("receiver_ids_sha") == sha_tensor(t_ids)
        and prod_rcpt.get("positions_sha") == sha_tensor(t_pos)
        and prod_rcpt.get("mask_sha") == sha_tensor(t_mask)
    )
    return {
        "native_kv_exact": bool(kv_exact),
        "native_logits_exact": logits_exact,
        "native_receipt_exact": receipt_exact,
        "native_split_vs_restored_exact": bool(kv_exact and logits_exact and receipt_exact),
        "native_split_vs_restored_max_diff": float((native_logits - prod_logits).abs().max().item()),
    }


@torch.no_grad()
def check_kv_replay_identities(model, full_rows, prefix_len, keep_indices):
    """Exact #4871/#4835 equal-shape replay gates + non-gating unequal-shape diagnostics."""
    keep = list(keep_indices)
    require(
        2 < len(keep) < prefix_len
        and keep == [*range(len(keep) - 2), prefix_len - 2, prefix_len - 1],
        "expected system, colon and continuation indices",
    )
    drop = list(range(len(keep) - 2, prefix_len - 2))
    prefix_rows = [r[:prefix_len] for r in full_rows]
    rows = [r[prefix_len:] for r in full_rows]
    kv = extract_prefix_kv(model, prefix_rows)
    cached, cached_rcpt = run_turn2_with_kv(
        model, kv["k"], kv["v"], rows, turn2_start_pos=prefix_len
    )

    # Gate 1 (#4871/#4872): equal-shape HF native two-call live DynamicCache vs exported/restored cache.
    gate1 = _native_split_reference(model, prefix_rows, rows, kv, cached, cached_rcpt)

    # Non-gating unequal-shape diagnostic: monolithic direct full-sequence forward vs cached split replay.
    direct = run_direct_full_forward(model, full_rows)
    full_exact = same(direct, cached)
    full_argmax_disagreements = int((direct.argmax(dim=1) != cached.argmax(dim=1)).sum().item())

    compact = slice_kv(kv, keep)
    gathered = {
        kind: [
            torch.cat((x[:, :, : len(keep) - 2], x[:, :, -2:]), dim=2) for x in kv[kind]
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
        **gate1,
        "retained_kv_exact": retained,
        "mask_and_positions_exact": layout,
        "masked_vs_poisoned_exact": poison_exact,
        "compact_vs_gather_exact": compact_exact,
        "full_vs_kv_exact": full_exact,
        "full_vs_kv_max_diff": float((direct - cached).abs().max().item()),
        "full_vs_kv_argmax_disagreements": full_argmax_disagreements,
        "masked_vs_sliced_exact": diag["exact"],
        "masked_vs_sliced_max_diff": diag["max_diff"],
        "unequal_width_diagnostics": {"default": diag, "math": math_diag},
        "passed": (
            gate1["native_split_vs_restored_exact"]
            and retained
            and layout
            and poison_exact
            and compact_exact
        ),
    }


def score_task_rows(rows, logits, candidates):
    """Score uniform-task rows (either 120 copy rows or 480 category rows)."""
    gold = np.asarray([r["gold"] for r in rows], dtype=np.int64)
    part = scores(logits, [candidates] * len(rows), gold.tolist())
    part["gold"] = gold
    return part
