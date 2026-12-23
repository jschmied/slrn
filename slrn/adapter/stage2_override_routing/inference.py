"""Causal prefix checks, pre-norm taps, full-vocabulary receipts and KV replay."""

import hashlib

import numpy as np
import torch

from ..bench import require
from ..s1_model import blocks
from ..stage2_slot_patch.inference import project, replace, same, sha_tensor


def prefix(model, rows, slot=None):
    base = model.model
    ids = torch.tensor(rows, device=model.device)
    require(0 < len(rows) <= 64 and ids.ndim == 2, "batch size")
    pos = torch.arange(ids.size(1), device=model.device).expand_as(ids)

    def start(x):
        h = blocks(base, base.layers[:10], base.embed_tokens(x), pos)
        require(h.dtype == torch.bfloat16 and torch.isfinite(h).all(), "invalid prefix")
        return h

    h = start(ids)
    if slot is not None and slot + 1 < ids.size(1):
        ids[:, slot + 1 :] = 9788
        require(same(h[:, : slot + 1], start(ids)[:, : slot + 1]), "suffix leakage")
    return h, pos


def splice(h, x, s, trace):
    y, m = replace(h, x, s)
    require(
        m["slot"] == sha_tensor(x)
        and m["off_before"] == m["off_after"]
        and m["before"] == sha_tensor(h),
        "splice mutation",
    )
    trace.append(m)
    return y


def finish(model, h, pos):
    base = model.model
    return project(model, blocks(base, base.layers[10:], h, pos))


def taps(model, h, pos):
    base = model.model
    states = [h[:, 44].clone()]
    for a, b in ((10, 18), (18, 22), (22, 28)):
        h = blocks(base, base.layers[a:b], h, pos)
        states.append(h[:, -1].clone())
    x = torch.stack(states, 1)
    require(torch.isfinite(x).all(), "invalid query")
    return x.float().cpu().numpy(), h


def kv_pass(model, h, pos, slot, patch=None):
    """Capture pre-RoPE K/V, optionally replacing the single position at every layer."""
    base = model.model
    handles = []
    parts = []
    checks = []
    before = sha_tensor(h)

    def hook(module, args, out):
        original = out[:, slot].clone()
        if patch is not None:
            v = patch[:, len(parts)]
            y = out.clone()
            y[:, slot] = v
            checks.extend(
                [
                    (y[:, slot].view(torch.int16) == v.view(torch.int16)).all(),
                    (y[:, :slot].view(torch.int16) == out[:, :slot].view(torch.int16)).all(),
                    (
                        y[:, slot + 1 :].view(torch.int16) == out[:, slot + 1 :].view(torch.int16)
                    ).all(),
                ]
            )
            parts.append(original)
            return y
        parts.append(original)

    try:
        for layer in base.layers[10:]:
            attn = layer.self_attn
            for mod in (attn.k_proj, attn.v_proj):
                handles.append(mod.register_forward_hook(hook))
        z = blocks(base, base.layers[10:], h, pos)
    finally:
        for handle in handles:
            handle.remove()
    require(len(parts) == 36 and before == sha_tensor(h) and torch.isfinite(z).all(), "KV trace")
    kv = torch.stack(parts, 1)
    require(torch.isfinite(kv).all(), "nonfinite KV")
    if patch is not None:
        require(patch.shape == kv.shape and torch.stack(checks).all(), "KV splice")
    return z, kv


def donors(model, rows, kv=False):
    vs, ks = [], []
    for i in range(0, len(rows), 64):
        h, pos = prefix(model, rows[i : i + 64])
        vs.append(h[:, 8].clone())
        if kv:
            ks.append(kv_pass(model, h, pos, 8)[1])
    return torch.cat(vs), torch.cat(ks) if kv else None


def hashes(y):
    return np.array([hashlib.sha256(row).hexdigest() for row in y.contiguous().cpu().numpy()])


def score(y, gold, choices):
    require(torch.isfinite(y).all(), "invalid logits")
    idx = torch.arange(len(y), device=y.device)
    g = torch.as_tensor(gold, device=y.device, dtype=torch.long)
    c = torch.tensor(sorted(choices), device=y.device)
    require((g[:, None] == c).any(1).all(), "gold absent")
    val, top = y.max(1)
    alt = y.clone()
    alt[idx, g] = -torch.inf
    runner, other = alt.max(1)
    logits = y[:, c]
    lse = torch.logsumexp(y, 1)
    correct = y[idx, g]
    d = {
        "top": top,
        "top_logit": val,
        "gold": g,
        "gold_logit": correct,
        "other": other,
        "other_logit": runner,
        "ties": (y == val[:, None]).sum(1),
        "lse": lse,
        "nll": lse - correct,
        "margin": correct - runner,
        "candidates": logits,
        "forced": c[logits.argmax(1)],
    }
    return dict(sha=hashes(y), **{k: v.cpu().numpy() for k, v in d.items()})


def validate(d, gold, choices):
    c = np.array(sorted(choices))
    rows = np.arange(len(gold))
    logits = d["candidates"]
    v = logits[rows, np.searchsorted(c, gold)]
    require(
        np.array_equal(d["gold"], gold)
        and np.array_equal(v, d["gold_logit"])
        and np.array_equal(c[logits.argmax(1)], d["forced"])
        and np.array_equal(np.maximum(v, d["other_logit"]), d["top_logit"])
        and np.array_equal(
            d["top"],
            np.where(
                (v > d["other_logit"]) | ((v == d["other_logit"]) & (d["gold"] < d["other"])),
                gold,
                d["other"],
            ),
        )
        and np.all(d["top_logit"] >= logits.max(1))
        and np.all(d["ties"] >= 1)
        and np.array_equal(d["nll"], d["lse"] - v)
        and np.array_equal(d["margin"], v - d["other_logit"]),
        "score mismatch",
    )


def compare(x, y, choices):
    return {
        "equal": (x.view(torch.int32) == y.view(torch.int32)).all(1).cpu().numpy(),
        "max_gap": (x - y).abs().amax(1).cpu().numpy(),
        "top": (x.argmax(1) == y.argmax(1)).cpu().numpy(),
        "candidate": (x[:, choices] == y[:, choices]).all(1).cpu().numpy(),
    }
