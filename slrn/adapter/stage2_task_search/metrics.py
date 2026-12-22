"""Recount the sealed rows without model access. Both modes use every gate."""

from itertools import combinations

import numpy as np

from ..bench import require
from .inputs import COUNT


def metadata(group):
    rows = [(c, r) for c in group for r in c["rows"]]
    return {
        "index": np.array([c["index"] for c, r in rows]),
        "choices": np.array([c["tokens"] for c, r in rows]),
        **{k: np.array([r[k] for c, r in rows]) for k in ("layout", "a", "b", "gold", "end")},
        "start": np.array([c["start"] for c, r in rows]),
    }


def gates(hit, classes, n):
    require(hit.shape == (COUNT, 2, n, n) and hit.dtype == bool, "grid drift")
    total = int(hit.sum())
    strict = int(hit.all(axis=(1, 2, 3)).sum())
    passed = 10 * total >= 9 * hit.size and strict >= 58
    layouts = []
    for j in range(2):
        grid = hit[:, j]
        counts = []
        for k in range(3 if n == 3 else 4):
            part = grid[classes == k]
            require(part.size == (288 if n == 3 else 96), "unbalanced class")
            counts.append(int(part.sum()))
            passed &= 100 * counts[-1] >= 85 * part.size
        pairs = []
        for axis in (1, 2):
            x = grid.swapaxes(axis, 2)
            both = sum(int((x[:, :, u] & x[:, :, v]).sum()) for u, v in combinations(range(n), 2))
            pairs.append(both)
            passed &= 5 * both >= 4 * (COUNT * n * n * (n - 1) // 2)
        hits = int(grid.sum())
        passed &= 100 * hits >= 85 * grid.size
        layouts.append(
            {"hits": hits, "total": grid.size, "by_class": counts, "both_correct": pairs}
        )
    return {
        "passed": bool(passed),
        "hits": total,
        "total": hit.size,
        "strict": strict,
        "layouts": layouts,
    }


def recount(panel, x):
    cases = panel["cases"]
    n = 3 if panel["task"] == "path" else 2
    require(len(cases) == COUNT and all(np.isfinite(v).all() for v in x.values()), "bad panel")
    require(all(np.array_equal(x[k], v) for k, v in metadata(cases).items()), "metadata drift")
    i, layout, a, b = np.indices((COUNT, 2, n, n)).reshape(4, -1)
    require(
        all(
            np.array_equal(x[k], v)
            for k, v in zip(("index", "layout", "a", "b"), (i, layout, a, b), strict=True)
        ),
        "row order drift",
    )
    choices = x["choices"]
    gold = x["gold"]
    target = (i + a + b) % 3 if n == 3 else 2 * a + b
    require(
        choices.shape == (i.size, 3 if n == 3 else 4)
        and (np.diff(np.sort(choices, axis=1), axis=1) > 0).all()
        and np.array_equal(gold, choices[np.arange(len(i)), target]),
        "target drift",
    )
    z = x["candidate"]
    require(z.shape == choices.shape and x["top"].shape == i.shape, "logit layout")
    best = z == z.max(1, keepdims=True)
    forced = np.where(best, choices, np.iinfo(np.int64).max).min(1)
    correct = z[np.arange(len(i)), target]
    rival = x["other"]
    expected_top = np.where(
        correct > rival,
        gold,
        np.where(correct < rival, x["other_id"], np.minimum(gold, x["other_id"])),
    )
    require(
        np.array_equal(x["forced"], forced)
        and np.array_equal(x["forced_ties"], best.sum(1))
        and np.array_equal(x["top"], expected_top)
        and (gold != x["other_id"]).all()
        and np.array_equal(x["top_logit"], np.maximum(correct, rival))
        and (x["top_logit"] >= z.max(1)).all()
        and np.array_equal(x["margin"], correct - rival)
        and np.array_equal(
            x["forced_margin"], correct - np.where(choices == gold[:, None], -np.inf, z).max(1)
        )
        and np.array_equal(x["lse"] - correct, x["nll"])
        and (x["nll"] >= 0).all()
        and (x["ties"] >= 1).all(),
        "score drift",
    )
    classes = ((i + a) % 3 if n == 3 else target).reshape(COUNT, 2, n, n)[:, 0]
    result = {}
    for mode, pred in (("full", x["top"]), ("forced", forced)):
        hit = (pred == gold).reshape(COUNT, 2, n, n)
        first, last = hit[:, 0], hit[:, 1]
        left, right = pred.reshape(COUNT, 2, n, n).transpose(1, 0, 2, 3)
        info = gates(hit, classes, n)
        result[mode] = dict(
            **info,
            flips=int((left != right).sum()),
            gains=int((~first & last).sum()),
            losses=int((first & ~last).sum()),
            tied=int((x["ties" if mode == "full" else "forced_ties"] > 1).sum()),
        )
    mids = np.array([c["intermediates"] for c in cases])[i]
    copies = int((mids == x["top"][:, None]).any(1).sum())
    off = int((choices != x["top"][:, None]).all(1).sum())
    return dict(
        **result,
        panel=panel["panel"],
        model=panel["model"],
        task=panel["task"],
        passed=result["full"]["passed"] and result["forced"]["passed"],
        intermediate=copies,
        other_off_list=off - copies,
        nll=float(x["nll"].astype(float).mean()),
    )
