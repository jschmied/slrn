"""Paired decomposition with the background as the resampling unit."""

import numpy as np

from ..bench import require
from ..stage2_value_position.metrics import intervals, switches
from .inference import CELLS, SITES

DRAWS = 100_000
TAIL = 0.05 / 42
FAMILY = ("T", "P", "X", "X-P", "U", "S", "Q")
PAIRS = ("AD", "AC", "CD", "AB", "BC")


def effects(cells):
    a, b, c, d = (cells[k] for k in CELLS)
    total = a - d
    position = a - c
    context = c - d
    shift = a - b
    rest = b - c
    require(
        np.allclose(total, position + context) and np.allclose(position, shift + rest),
        "decomposition drift",
    )
    return {
        **cells,
        "T": total,
        "P": position,
        "X": context,
        "X-P": context - position,
        "U": shift,
        "S": rest,
    }


def decide(rows, exact):
    def lo(k):
        return rows[k]["adjusted"][0]

    replicated = lo("T") > 0
    if not exact:
        larger = "withheld_wrong_slot"
    elif not replicated:
        larger = "loss_not_replicated"
    elif lo("X") > 0 and lo("X-P") > 0:
        larger = "added_context"
    elif lo("P") > 0 and rows["X-P"]["adjusted"][1] < 0:
        larger = "position_geometry"
    else:
        larger = "unresolved"
    return {"loss_replicated": replicated, "larger": larger, "larger_last_quarter": lo("Q") > 0}


def weights(n, draws):
    rng = np.random.default_rng(111)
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
    masks = {
        "all": np.ones_like(ok),
        **{f"quarter{k + 1}": q == k for k in range(4)},
        "correct_slots": ok,
    }
    for name, mask in masks.items():
        report = reports[name] = {
            "total": int(mask.sum()),
            "correct_slots": int((mask & ok).sum()),
            "vectors": {
                pair: vector_change(a[pair[0] + "/signal"], a[pair[1] + "/signal"], mask)
                for pair in PAIRS
            },
        }
        for arm in SITES:
            t = top[arm]
            rows = report[arm] = {
                "hits": {c: int(((t[c] == y) & mask).sum()) for c in CELLS},
                "switches": {pair: switches(t[pair[0]], t[pair[1]], y, mask) for pair in PAIRS},
            }
            for label, metric in (("hit_pp", hit), ("nll_nats", nll)):
                fields = dict(metric[arm])
                if name == "all":
                    delta = fields["T"]
                    diff = (delta[q == 3].reshape(-1, 2) - delta[q == 0].reshape(-1, 2)).mean(1)
                    fields["Q"] = np.broadcast_to(diff[:, None], q.shape)
                stats = rows[label] = intervals(fields, w, mask)
                if label == "hit_pp" and name == "all":
                    means = np.column_stack([fields[k].mean(1) for k in FAMILY])
                    bound = np.quantile(
                        w @ means / len(y), [TAIL, 1 - TAIL], axis=0, method="linear"
                    )
                    for k, v in zip(FAMILY, bound.T, strict=True):
                        stats[k]["adjusted"] = v.tolist()
                    decisions[arm] = decide(stats, bool(ok.all()))
        for ref in ("H", "KV"):
            report["L_minus_" + ref] = {
                label: intervals({c: metric["L"][c] - metric[ref][c] for c in CELLS}, w, mask)
                for label, metric in (("hit_pp", hit), ("nll_nats", nll))
            }
    return {
        "results": reports,
        "address": address,
        "interpretation": decisions,
        "tail": TAIL,
        "draws": draws,
    }
