"""Donor extraction, residual/pre-RoPE K/V slot patching, CE baseline and fidelity."""

import numpy as np
import torch
from torch.nn import functional as F

from ..bench import require
from ..s1_model import Questions, blocks, norm, tap
from ..stage2.bridge import read as bridge_read
from ..stage2_semantic_slot.inference import record
from ..stage2_slot_patch.inference import project, replace, same, sha_tensor
from .protocol import DEPTHS, PRIMARY_DEPTH, SLOT


def _kv_dim(model):
    return int(model.model.layers[PRIMARY_DEPTH].self_attn.k_proj.out_features)


def _head_dim(model):
    return int(model.config.hidden_size // model.config.num_attention_heads)


def _positions(batch, length, device):
    return torch.arange(length, device=device, dtype=torch.long).expand(batch, -1)


@torch.no_grad()
def extract_slot_states(
    model,
    id_rows,
    slot,
    *,
    depths=DEPTHS,
    kv_from=PRIMARY_DEPTH,
    capture_ce=False,
    chunk_size=128,
):
    """Single forward per chunk returning residual states, pre-RoPE [k,v] and optional layer-14 v_proj."""
    base = model.model
    num_layers = len(base.layers)
    device = model.device
    kv_dim = _kv_dim(model)
    head_dim = _head_dim(model)
    tap_layer = tap(model)
    v_proj = base.layers[tap_layer].self_attn.v_proj
    v_weight = v_proj.weight[:head_dim].float()
    v_bias = None if v_proj.bias is None else v_proj.bias[:head_dim].float()

    res_chunks = {d: [] for d in depths}
    kv_chunks = []
    ce_chunks = []
    sorted_depths = sorted(depths)
    require(
        all(0 < d < num_layers for d in sorted_depths) and 0 <= kv_from < num_layers,
        "invalid depth range",
    )

    for start in range(0, len(id_rows), chunk_size):
        batch_rows = id_rows[start : start + chunk_size]
        ids = torch.as_tensor(batch_rows, dtype=torch.long, device=device)
        pos = _positions(ids.size(0), ids.size(1), device)
        require(0 <= slot < ids.size(1), "slot out of bounds")

        captured_k = {}
        captured_v = {}
        handles = []

        def _cap(store_dict, layer_idx):
            def _hook(module, args, out):
                store_dict[layer_idx] = out[:, slot, :].detach().clone()

            return _hook

        try:
            for l in range(kv_from, num_layers):
                attn = base.layers[l].self_attn
                handles.append(attn.k_proj.register_forward_hook(_cap(captured_k, l)))
                handles.append(attn.v_proj.register_forward_hook(_cap(captured_v, l)))

            h = base.embed_tokens(ids)
            stops = sorted(set(sorted_depths) | {tap_layer})
            prev = 0
            tap_slot = None
            for d in stops:
                h = blocks(base, base.layers[prev:d], h, pos)
                require(h.dtype == torch.bfloat16 and torch.isfinite(h).all(), "invalid hidden")
                if d in res_chunks:
                    res_chunks[d].append(h[:, slot].detach().clone())
                if d == tap_layer:
                    tap_slot = h[:, slot].detach().clone()
                prev = d
            if prev < num_layers:
                h = blocks(base, base.layers[prev:], h, pos)
                require(h.dtype == torch.bfloat16 and torch.isfinite(h).all(), "invalid final hidden")
        finally:
            for handle in handles:
                handle.remove()

        for l in range(kv_from, num_layers):
            attn = base.layers[l].self_attn
            require(
                not attn.k_proj._forward_hooks and not attn.v_proj._forward_hooks,
                "leaked extraction hook",
            )

        kv_list = [
            torch.cat((captured_k[l], captured_v[l]), dim=-1) for l in range(kv_from, num_layers)
        ]
        kv_tensor = torch.stack(kv_list, dim=1)
        require(
            kv_tensor.shape == (ids.size(0), num_layers - kv_from, 2 * kv_dim)
            and kv_tensor.dtype == torch.bfloat16
            and torch.isfinite(kv_tensor).all(),
            "invalid extracted kv",
        )
        kv_chunks.append(kv_tensor)

        if capture_ce:
            x14 = norm(model)(tap_slot)
            ce_raw = F.linear(x14.float(), v_weight, v_bias)
            require(
                ce_raw.shape == (ids.size(0), head_dim) and torch.isfinite(ce_raw).all(),
                "invalid ce_raw",
            )
            ce_chunks.append(ce_raw)

    out = {
        "res": {d: torch.cat(res_chunks[d], dim=0) for d in sorted_depths},
        "kv": torch.cat(kv_chunks, dim=0),
    }
    if capture_ce:
        out["ce_raw"] = torch.cat(ce_chunks, dim=0)
    return out


@torch.no_grad()
def encode_receiver_batch(model, id_rows, *, depths=(10, 14, 26), slot=SLOT, kv_from=PRIMARY_DEPTH):
    """Run full forward on a receiver batch, capturing hidden states, pre-RoPE K/V and logits."""
    base = model.model
    num_layers = len(base.layers)
    device = model.device
    ids = torch.as_tensor(id_rows, dtype=torch.long, device=device)
    pos = _positions(ids.size(0), ids.size(1), device)
    kv_dim = _kv_dim(model)

    captured_k = {}
    captured_v = {}
    handles = []

    def _cap(store_dict, layer_idx):
        def _hook(module, args, out):
            store_dict[layer_idx] = out[:, slot, :].detach().clone()

        return _hook

    states = {}
    try:
        for l in range(kv_from, num_layers):
            attn = base.layers[l].self_attn
            handles.append(attn.k_proj.register_forward_hook(_cap(captured_k, l)))
            handles.append(attn.v_proj.register_forward_hook(_cap(captured_v, l)))

        h = base.embed_tokens(ids)
        prev = 0
        for d in sorted(depths):
            h = blocks(base, base.layers[prev:d], h, pos)
            require(h.dtype == torch.bfloat16 and torch.isfinite(h).all(), "invalid receiver state")
            states[d] = h
            prev = d
        h = blocks(base, base.layers[prev:], h, pos)
        logits = project(model, h)
    finally:
        for handle in handles:
            handle.remove()

    for l in range(kv_from, num_layers):
        attn = base.layers[l].self_attn
        require(
            not attn.k_proj._forward_hooks and not attn.v_proj._forward_hooks,
            "leaked receiver hook",
        )

    kv = torch.stack(
        [torch.cat((captured_k[l], captured_v[l]), dim=-1) for l in range(kv_from, num_layers)],
        dim=1,
    )
    require(
        kv.shape == (ids.size(0), num_layers - kv_from, 2 * kv_dim)
        and kv.dtype == torch.bfloat16
        and torch.isfinite(kv).all(),
        "invalid receiver kv",
    )
    return {
        "states": states,
        "kv": kv,
        "logits": logits,
        "ids_sha": sha_tensor(ids),
        "pos_sha": sha_tensor(pos),
        "logits_sha": sha_tensor(logits),
    }


@torch.no_grad()
def run_residual_patch(model, receiver_h, donor_slot, depth, *, slot=SLOT):
    """Splice donor_slot into receiver_h[:, slot] and continue through layers[depth:]."""
    base = model.model
    pos = _positions(receiver_h.size(0), receiver_h.size(1), model.device)
    h, meta = replace(receiver_h, donor_slot.to(receiver_h.dtype), slot)
    y = project(model, blocks(base, base.layers[depth:], h, pos))
    meta["logits"] = sha_tensor(y)
    return y, meta


@torch.no_grad()
def run_kv_patch(model, receiver_h, kv_slots, depth, *, slot=SLOT):
    """Replace pre-RoPE k_proj and v_proj outputs at slot for layers[depth:], letting Qwen2 apply slot RoPE."""
    base = model.model
    num_layers = len(base.layers)
    expected_layers = num_layers - depth
    kv_dim = _kv_dim(model)
    require(
        kv_slots.shape == (receiver_h.size(0), expected_layers, 2 * kv_dim)
        and kv_slots.dtype == torch.bfloat16
        and torch.isfinite(kv_slots).all(),
        "invalid kv_slots shape or dtype",
    )
    before_sha = sha_tensor(receiver_h)
    pos = _positions(receiver_h.size(0), receiver_h.size(1), model.device)
    handles = []

    def _patch_hook(slot_vec):
        def _hook(module, args, out):
            patched = out.clone()
            patched[:, slot, :] = slot_vec.to(out.dtype)
            return patched

        return _hook

    try:
        for idx, l in enumerate(range(depth, num_layers)):
            attn = base.layers[l].self_attn
            k_vec = kv_slots[:, idx, :kv_dim]
            v_vec = kv_slots[:, idx, kv_dim:]
            handles.append(attn.k_proj.register_forward_hook(_patch_hook(k_vec)))
            handles.append(attn.v_proj.register_forward_hook(_patch_hook(v_vec)))

        h = blocks(base, base.layers[depth:], receiver_h, pos)
        y = project(model, h)
    finally:
        for handle in handles:
            handle.remove()

    for l in range(depth, num_layers):
        attn = base.layers[l].self_attn
        require(
            not attn.k_proj._forward_hooks and not attn.v_proj._forward_hooks,
            "leaked kv patch hook",
        )
    require(sha_tensor(receiver_h) == before_sha, "receiver mutated by kv patch")
    return y, {
        "before": before_sha,
        "kv_sha": sha_tensor(kv_slots),
        "logits": sha_tensor(y),
    }


@torch.no_grad()
def run_ce_baseline(model, receiver_h_26, bridge, signal):
    """Run V1 block-26 Relative readout on neutral receiver hidden state."""
    batch, length = receiver_h_26.size(0), receiver_h_26.size(1)
    pos = _positions(batch, length, model.device)
    ends = torch.full((batch,), length - 1, device=model.device, dtype=torch.long)
    q = Questions(receiver_h_26, pos, ends)
    logits, _ = bridge_read(model, q, "L", bridge, signal)
    require(torch.isfinite(logits).all(), "nonfinite ce baseline logits")
    return logits


@torch.no_grad()
def check_self_patch_identity(model, n_enc, ce_bridge):
    """Verify bit-exact identity replay for residual, K/V hooks at depths 10 & 14, and CE zero bypass."""
    ref = n_enc["logits"]
    kv_10 = n_enc["kv"]
    kv_14 = kv_10[:, 4:, :]
    checks = {}

    y_res10, _ = run_residual_patch(model, n_enc["states"][10], n_enc["states"][10][:, SLOT], 10)
    checks["res_10"] = bool(same(y_res10, ref))

    y_res14, _ = run_residual_patch(model, n_enc["states"][14], n_enc["states"][14][:, SLOT], 14)
    checks["res_14"] = bool(same(y_res14, ref))

    y_kv10, _ = run_kv_patch(model, n_enc["states"][10], kv_10, 10)
    checks["kv_10"] = bool(same(y_kv10, ref))

    y_kv14, _ = run_kv_patch(model, n_enc["states"][14], kv_14, 14)
    checks["kv_14"] = bool(same(y_kv14, ref))

    head_dim = _head_dim(model)
    zero_sig = torch.zeros((ref.size(0), head_dim), device=model.device, dtype=torch.float32)
    y_ce0 = run_ce_baseline(model, n_enc["states"][26], ce_bridge, zero_sig)
    checks["ce_zero"] = bool(same(y_ce0, ref))

    checks["all_passed"] = all(checks.values())
    require(checks["all_passed"], f"self-patch identity failed: {checks}")
    return checks


def fidelity_summary(pred, target):
    """Compute cosine similarity and relative L2 error vs target slot-44 activations."""
    p = pred.float()
    t = target.float()
    require(p.shape == t.shape and p.ndim in (2, 3), "fidelity shape drift")
    cos = F.cosine_similarity(p, t, dim=-1, eps=1e-12)
    rel_l2 = (p - t).norm(dim=-1) / t.norm(dim=-1).clamp_min(1e-12)
    if p.ndim == 3:
        per_donor_cos = cos.mean(dim=1).cpu().numpy()
        per_donor_rel = rel_l2.mean(dim=1).cpu().numpy()
        layer_cos = cos.mean(dim=0).cpu().numpy().tolist()
        layer_rel = rel_l2.mean(dim=0).cpu().numpy().tolist()
    else:
        per_donor_cos = cos.cpu().numpy()
        per_donor_rel = rel_l2.cpu().numpy()
        layer_cos = None
        layer_rel = None
    summary = {
        "cos_mean": float(np.mean(per_donor_cos)),
        "cos_min": float(np.min(per_donor_cos)),
        "cos_max": float(np.max(per_donor_cos)),
        "rel_l2_mean": float(np.mean(per_donor_rel)),
        "rel_l2_min": float(np.min(per_donor_rel)),
        "rel_l2_max": float(np.max(per_donor_rel)),
    }
    if layer_cos is not None:
        summary["layer_cos_mean"] = layer_cos
        summary["layer_rel_l2_mean"] = layer_rel
    return summary, per_donor_cos.astype(np.float32), per_donor_rel.astype(np.float32)


def score_logits(eval_panel, start, logits):
    return record(eval_panel, start, logits)
