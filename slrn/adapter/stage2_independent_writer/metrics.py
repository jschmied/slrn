"""Isolated minus contextual contrasts with the background as the resampling unit."""

import numpy as np

from ..bench import require
from ..stage2_value_position.metrics import intervals, switches
from .inference import CELLS, SITES

DRAWS = 100_000
TAIL = 0.05 / 48
PAIRS = {"I-D": ("D", "I"), "I-A": ("A", "I"), "A-D": ("D", "A")}


def effects(cells):
    return {**cells, **{k: cells[right] - cells[left] for k, (left, right) in PAIRS.items()}}


def decide(rows, exact):
    if not exact:
        return {"status": "withheld_wrong_slot"}

    def sign(k):
        lo, hi = rows[k]["adjusted"]
        if lo > 0:
            return "positive"
        if hi < 0:
            return "negative"
        return "unresolved"

    signs = {k: sign(k) for k in rows}
    return {
        "status": "review",
        "signs": signs,
        "early_harm": signs["early"] == "negative",
        "late_recovery": signs["late"] == "positive",
        "tradeoff": signs["early"] == "negative" and signs["late"] == "positive",
    }


def contrasts(delta, q, w):
    early = delta[q == 0].reshape(len(q), 2).mean(1)
    late = delta[q == 3].reshape(len(q), 2).mean(1)
    v = np.column_stack((delta.mean(1), early, late, late - early))
    samples = w @ v / len(q)
    ci = np.quantile(samples, [TAIL, 1 - TAIL], axis=0, method="linear")
    return {
        name: {"mean": float(v[:, j].mean()), "adjusted": ci[:, j].tolist()}
        for j, name in enumerate(("overall", "early", "late", "late_minus_early"))
    }


def weights(n, draws):
    rng = np.random.default_rng(114)
    w = np.empty((draws, n), dtype=float)
    for start in range(0, draws, 2000):
        batch = w[start : start + 2000]
        ids = rng.integers(0, n, size=batch.shape, dtype=np.int32)
        ids += np.arange(len(batch), dtype=np.int32)[:, None] * n
        batch[:] = np.bincount(ids.ravel(), minlength=batch.size).reshape(batch.shape)
    return w


def vector_change(a, b, mask):
    if not mask.any():
        return None
    x, y = a[mask].astype(float), b[mask].astype(float)
    nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
    require((nx > 0).all() and (ny > 0).all(), "empty signal")
    return {
        "cosine": float(((x * y).sum(1) / nx / ny).mean()),
        "relative_l2": float((np.linalg.norm(y - x, axis=1) / nx).mean()),
    }


def recount(a, draws=DRAWS):
    y = a["y"]
    q = a["target"] // 4
    require(
        q.shape == y.shape and all(((q == k).sum(1) == 2).all() for k in range(4)), "quarter drift"
    )
    ok = a["selected"] == a["target"]
    dots = a["dots"]
    best = dots.max(2)
    truth = np.take_along_axis(dots, a["target"][:, :, None], 2)[:, :, 0]
    margin = truth - np.where(np.arange(16) == a["target"][:, :, None], -np.inf, dots).max(2)
    address = {
        "hits": int(ok.sum()),
        "total": y.size,
        "ties": int(((dots == best[:, :, None]).sum(2) > 1).sum()),
        "min_target_margin": float(margin.min()),
    }
    top = {arm: {c: a[c + "/" + arm + "/top"] for c in CELLS} for arm in SITES}
    hit = {arm: effects({c: 100.0 * (t == y) for c, t in top[arm].items()}) for arm in SITES}
    nll = {
        arm: effects({c: a[c + "/" + arm + "/ce"].astype(float) for c in CELLS}) for arm in SITES
    }
    w = weights(len(y), draws)
    reports = {}
    decisions = {}
    paired = {}
    for arm in SITES:
        paired[arm] = {k: contrasts(hit[arm][k], q, w) for k in ("I-D", "I-A")}
        decisions[arm] = {k: decide(stats, bool(ok.all())) for k, stats in paired[arm].items()}
    masks = {
        "all": np.ones_like(ok),
        **{f"quarter{k + 1}": q == k for k in range(4)},
        "correct_slots": ok,
        "first_slot": a["target"] == 0,
    }
    for name, mask in masks.items():
        report = reports[name] = {
            "total": int(mask.sum()),
            "correct_slots": int((mask & ok).sum()),
            "vectors": {
                pair: vector_change(a[left + "/signal"], a[right + "/signal"], mask)
                for pair, (left, right) in PAIRS.items()
            },
        }
        for arm in SITES:
            t = top[arm]
            rows = report[arm] = {
                "hits": {c: int(((t[c] == y) & mask).sum()) for c in CELLS},
                "switches": {
                    pair: switches(t[left], t[right], y, mask)
                    for pair, (left, right) in PAIRS.items()
                },
            }
            for label, metric in (("hit_pp", hit), ("nll_nats", nll)):
                rows[label] = intervals(metric[arm], w, mask)
        for ref in ("H", "KV"):
            report["L_minus_" + ref] = {
                label: intervals({c: metric["L"][c] - metric[ref][c] for c in CELLS}, w, mask)
                for label, metric in (("hit_pp", hit), ("nll_nats", nll))
            }
    return {
        "results": reports,
        "address": address,
        "interpretation": decisions,
        "paired": paired,
        "tail": TAIL,
        "draws": draws,
    }
