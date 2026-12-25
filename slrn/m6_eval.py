"""Paired scoring, replay and numeric diagnostics."""

import copy
import math

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from slrn.m6 import health


def costs(model, x):
    def measure(f):
        with FlopCounterMode(display=False) as counter:
            result = f()
        return result, counter.get_total_flops()

    ops, construction = measure(lambda: model.operators(model.raw))
    _, dense = measure(lambda: model(x, ops))
    d = model.dim
    n = model.head.out_features
    params = sum(p.numel() for p in model.parameters())
    if dense != len(x) * (8 * d * x.size(1) + 2 * d * n):
        raise ValueError("unexpected cached work")
    width = 16 if model.arm == "EUfull" else 6
    if params != len(model.raw) * model.lanes * width + d * n:
        raise ValueError("parameter drift")
    return {
        "params": params,
        "state_bytes": 4 * d,
        "token_flops": 8 * d,
        "head_flops": 2 * d * n,
        "construction_flops": construction,
        "fixed_basis_bytes": sum(b.numel() * b.element_size() for b in model.buffers()) - 4 * d,
    }


def strict_hits(logits, y):
    correct = (
        np.isfinite(logits).all(1)
        & ((logits == logits.max(1, keepdims=True)).sum(1) == 1)
        & (logits.argmax(1) == y)
    )
    return correct, correct.reshape(-1, 2).all(1)


def stats(z, w, y):
    hit, pair = strict_hits(z, y)
    hit64, pair64 = strict_hits(w, y)
    good = np.isfinite(z).all(1) & np.isfinite(w).all(1)
    delta = np.abs(z[good].astype(np.float64) - w[good])
    return {
        "n": len(y),
        "pairs": len(pair),
        "hits": int(hit.sum()),
        "accuracy": float(hit.mean()),
        "strict": int(pair.sum()),
        "strict_rate": float(pair.mean()),
        "hits64": int(hit64.sum()),
        "strict64": int(pair64.sum()),
        "nonfinite32": int((~np.isfinite(z).all(1)).sum()),
        "nonfinite64": int((~np.isfinite(w).all(1)).sum()),
        "pair_flips": int((pair != pair64).sum()),
        "prediction_flips": int(((z.argmax(1) != w.argmax(1)) & good).sum()),
        "max_abs": float(delta.max()) if delta.size else None,
    }


def paired(a, b, seed):
    # Win/loss bootstrap, sampling whole pairs (one pair per independent tree).
    d = a.astype(int) - b.astype(int)
    hist = np.bincount(d + 1, minlength=3)
    sample = np.random.default_rng(seed).multinomial(len(d), hist / len(d), size=10000)
    lo, hi = np.percentile((sample[:, 2] - sample[:, 0]) / len(d), [2.5, 97.5])
    return {
        "wins": int(hist[2]),
        "losses": int(hist[0]),
        "gap": float(d.mean()),
        "low": float(lo),
        "high": float(hi),
    }


def contrasts(archive, arms, panels, seed):
    result = {}
    if "ball" not in arms:
        return result
    for name in panels:

        def hits(arm, name=name):
            return strict_hits(archive[f"{arm}_{name}_32"], archive[name + "_y"])[1]

        a = hits("ball")
        result[name] = {arm: paired(a, hits(arm), seed) for arm in arms if arm != "ball"}
    return result


def finite(v):
    return float(v) if math.isfinite(float(v)) else None


@torch.no_grad()
def replay(model, x):
    history = []
    radii = []
    ops = model.operators(model.raw)
    logits = torch.cat([model(piece, ops, history, radii) for piece in x.split(192)]).cpu().numpy()
    numerical = health(model.arm, history)
    numerical["max_terminal_tangent_norm"] = torch.stack(radii).max().item()
    if model.arm in ("sphere", "ball", "lorentz"):
        numerical["max_scaled_radius"] = math.sqrt(model.c) * numerical["max_terminal_tangent_norm"]
    return logits, {k: finite(v) for k, v in numerical.items()}


def gradient(model, x, y):
    loss = F.cross_entropy(model(x[:32]), y[:32])
    g = torch.autograd.grad(loss, model.parameters())
    return torch.cat([v.flatten().double() for v in g])


def evaluate(model, panels, archive):
    wide = copy.deepcopy(model).double()
    rows = {}
    device = model.raw.device
    for name, (x_np, y_np) in panels.items():
        x = torch.as_tensor(x_np, device=device, dtype=torch.long)
        y = torch.as_tensor(y_np, device=device, dtype=torch.long)
        z, h = replay(model, x)
        w, h64 = replay(wide, x)
        g = gradient(model, x, y)
        gw = gradient(wide, x, y)
        row = stats(z, w, y_np)
        row.update(
            health32=h,
            health64=h64,
            grad32=finite(g.norm()),
            grad64=finite(gw.norm()),
            relative_grad_error=finite((g - gw).norm() / gw.norm().clamp_min(1e-12)),
        )
        rows[name] = row
        archive[f"{model.arm}_{name}_32"] = z
        archive[f"{model.arm}_{name}_64"] = w
    return rows
