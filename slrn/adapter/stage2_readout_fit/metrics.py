"""Cross the training source with the evaluation input, pairing intact backgrounds."""

import numpy as np

from ..bench import require
from ..stage2_value_position.metrics import intervals, switches
from .inference import CELLS, SITES

DRAWS = 100_000
TAIL = 0.05 / 240
PAIRS = (
    "F/A-F/I",
    "F/M-F/I",
    "I/I-F/I",
    "I/I-F/M",
    "A/A-F/A",
    "A/I-F/I",
    "I/I-A/I",
    "I/A-A/A",
    "I/I-A/A",
)
FAMILY = (*PAIRS, "interaction")
SUBSETS = ("overall", "early", "late", "late_minus_early")


def effects(cells):
    d = {k: cells[k[:3]] - cells[k[-3:]] for k in PAIRS}
    return {**cells, **d, "interaction": d["I/I-A/I"] - d["I/A-A/A"]}


def weights(n, draws):
    rng = np.random.default_rng(132)
    w = np.empty((draws, n), dtype=float)
    for start in range(0, draws, 2000):
        batch = w[start : start + 2000]
        ids = rng.integers(0, n, size=batch.shape, dtype=np.int32)
        ids += np.arange(len(batch), dtype=np.int32)[:, None] * n
        batch[:] = np.bincount(ids.ravel(), minlength=batch.size).reshape(batch.shape)
    return w


def contrasts(delta, q, w, adjust=True):
    early = delta[q == 0].reshape(len(q), 2).mean(1)
    late = delta[q == 3].reshape(len(q), 2).mean(1)
    v = np.column_stack((delta.mean(1), early, late, late - early))
    samples = w @ v / len(q)
    tail = TAIL if adjust else 0.025
    ci = np.quantile(samples, [tail, 1 - tail], axis=0, method="linear")
    return {
        name: {"mean": float(v[:, j].mean()), "adjusted" if adjust else "ci95": ci[:, j].tolist()}
        for j, name in enumerate(SUBSETS)
    }


def decide(paired, exact):
    if not exact:
        return {"status": "withheld_wrong_slot"}

    def sign(v):
        lo, hi = v["adjusted"]
        return "positive" if lo > 0 else "negative" if hi < 0 else "unresolved"

    signs = {k: {s: sign(v) for s, v in rows.items()} for k, rows in paired.items()}
    advantage = {
        s: all(signs[k][s] == "positive" for k in ("I/I-F/M", "I/I-F/I", "I/I-A/I"))
        for s in SUBSETS[:3]
    }
    return {
        "status": "review",
        "signs": signs,
        "matched_advantage": advantage,
        "input_specific_benefit": {
            s: ok and signs["interaction"][s] == "positive" for s, ok in advantage.items()
        },
        "contextual_harm": {s: signs["I/A-A/A"][s] == "negative" for s in advantage},
    }


def address(a):
    target = a["target"]
    dots = a["dots"]
    truth = np.take_along_axis(dots, target[..., None], axis=-1)[..., 0]
    rival = np.where(np.arange(16) == target[..., None], -np.inf, dots).max(-1)
    return {
        "hits": int((a["selected"] == target).sum()),
        "total": target.size,
        "ties": int(((dots == dots.max(-1, keepdims=True)).sum(-1) > 1).sum()),
        "min_target_margin": float((truth - rival).min()),
    }


def recount(a, train_exact, draws=DRAWS):
    y = a["y"]
    q = a["target"] // 4
    require(
        q.shape == y.shape and all(((q == k).sum(1) == 2).all() for k in range(4)), "quarter drift"
    )
    ok = a["target"] == a["selected"]
    w = weights(len(y), draws)
    masks = {
        "all": np.ones_like(ok),
        **{f"quarter{k + 1}": q == k for k in range(4)},
        "first_slot": a["target"] == 0,
        "correct_slots": ok,
    }
    results = {
        name: {"total": int(mask.sum()), "correct_slots": int((mask & ok).sum())}
        for name, mask in masks.items()
    }
    paired = {}
    nll_delta = {}
    decisions = {}
    for arm in SITES:
        top = {c: a[f"{arm}/{c}/top"] for c in CELLS}
        hit = effects({c: 100.0 * (t == y) for c, t in top.items()})
        nll = effects({c: a[f"{arm}/{c}/ce"].astype(float) for c in CELLS})
        paired[arm] = {k: contrasts(hit[k], q, w) for k in FAMILY}
        nll_delta[arm] = {k: contrasts(nll[k], q, w, False) for k in FAMILY}
        decisions[arm] = decide(paired[arm], train_exact and ok.all())
        for name, mask in masks.items():
            results[name][arm] = {
                "hits": {c: int(((t == y) & mask).sum()) for c, t in top.items()},
                "switches": {k: switches(top[k[-3:]], top[k[:3]], y, mask) for k in PAIRS},
                "hit_pp": intervals({c: hit[c] for c in CELLS}, w, mask),
                "nll_nats": intervals(nll, w, mask),
                "relative": {
                    c: float(a[f"{arm}/{c}/relative"][mask].mean()) if mask.any() else None
                    for c in CELLS
                },
            }
    return {
        "results": results,
        "address": address(a),
        "interpretation": decisions,
        "paired": paired,
        "nll_delta": nll_delta,
        "primary": paired["L"]["I/I-F/M"]["overall"],
        "draws": draws,
        "tail": TAIL,
    }
