"""Exact registered thresholds and paired inference for the shared panel."""

import numpy as np

from ..bench import require
from .inputs import COUNT, TOKENS, decks

SHAPE = (COUNT, 2, 4, 4, 4)


def metadata(cases):
    pairs = [(c, row) for c in cases for row in c["rows"]]
    return {
        "choices": np.tile(TOKENS, (len(pairs), 1)),
        **{k: np.array([c[k] for c, row in pairs]) for k in ("start", "index")},
        **{
            k: np.array([row[k] for c, row in pairs])
            for k in (
                "layout",
                "heading",
                "turn",
                "remap",
                "card",
                "direction",
                "line",
                "end",
                "gold",
            )
        },
    }


def gate(n, total, cut):
    require(0 <= n <= total and 0 < cut <= total, "bad denominator")
    return {"hits": int(n), "total": total, "required": cut, "shortfall": max(0, cut - int(n))}


def gates(hit, fields):
    require(hit.shape == SHAPE and hit.dtype == bool, "grid drift")
    checks = {"overall": gate(hit.sum(), 6144, 5530)}
    for layout in range(2):
        prefix = f"order{layout}/"
        part = hit[:, layout]
        checks[prefix + "overall"] = gate(part.sum(), 3072, 2612)
        for k in ("heading", "turn", "direction", "line", "label"):
            levels = fields[k].reshape(SHAPE)[:, layout]
            for j in range(4):
                mask = levels == j
                require(mask.sum() == 768, "marginal imbalance")
                checks[prefix + f"{k}/{j}"] = gate(part[mask].sum(), 768, 653)
        for h in range(4):
            for t in range(4):
                checks[prefix + f"cell/{h}/{t}"] = gate(part[:, h, t, :].sum(), 192, 164)
        for axis, name in enumerate(("heading", "turn", "remap"), 1):
            count = part.sum(axis)
            both = int((count * (count - 1) // 2).sum())
            checks[prefix + "pairs/" + name] = gate(both, 4608, 3687)
    both = hit.all(axis=1)
    checks["both_orders"] = gate(both.sum(), 3072, 2458)
    checks["perfect_remaps_and_orders"] = gate(both.all(-1).sum(), 768, 461)
    return {
        "passed": all(v["shortfall"] == 0 for v in checks.values()),
        "checks": checks,
        "perfect_backgrounds": int(hit.all(axis=(1, 2, 3, 4)).sum()),
        "by_background": hit.sum(axis=(1, 2, 3, 4)).tolist(),
    }


def validate_grid(panel, x):
    require(
        len(panel["cases"]) == COUNT and all(np.isfinite(v).all() for v in x.values()), "bad panel"
    )
    require(
        all(np.array_equal(x[k], v) for k, v in metadata(panel["cases"]).items()), "metadata drift"
    )
    i, layout, h, t, m = np.indices(SHAPE).reshape(5, -1)
    require(
        all(
            np.array_equal(x[k], v)
            for k, v in zip(
                ("index", "layout", "heading", "turn", "remap"), (i, layout, h, t, m), strict=True
            )
        ),
        "row order drift",
    )
    orders, bases, shifts = np.asarray(decks()).transpose(1, 0, 2)
    d = (h + t) % 4
    card = bases[i[:, None], (np.arange(4) + shifts[i, m, None]) % 4]
    label = card[np.arange(i.size), d]
    line = orders.argsort(1)[i, d]
    require(
        np.array_equal(x["card"], card)
        and np.array_equal(x["direction"], d)
        and np.array_equal(x["line"], line)
        and np.array_equal(x["gold"], np.asarray(TOKENS)[label]),
        "answer key drift",
    )
    for j in (0, 1):
        mask = layout == j
        require(
            np.array_equal(
                np.bincount(4 * line[mask] + label[mask], minlength=16), np.full(16, 192)
            ),
            "line and label imbalance",
        )
    return label


def confusion(correct, pred):
    return np.bincount(4 * correct + pred, minlength=16).reshape(4, 4).tolist()


def recount(panel, x):
    target = validate_grid(panel, x)
    require(
        np.array_equal(x["valid"], np.arange(panel["width"]) <= x["end"][:, None]),
        "padding mask drift",
    )
    choices = x["choices"]
    gold = x["gold"]
    rows = np.arange(len(gold))
    z = x["candidate"]
    require(z.shape == choices.shape and x["top"].shape == gold.shape, "logit layout")
    best = z == z.max(1, keepdims=True)
    forced = np.where(best, choices, np.iinfo(np.int64).max).min(1)
    correct = z[rows, target]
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
    mass = np.exp(z.astype(float) - x["lse"][:, None]).sum(1)
    require(
        np.allclose(mass, x["mass"], rtol=1e-10, atol=1e-12) and (mass <= 1.0001).all(),
        "mass drift",
    )
    hit = (forced == gold).reshape(SHAPE)
    pred = (choices == forced[:, None]).argmax(1)
    direction = (x["card"] == pred[:, None]).argmax(1)
    left, right = hit[:, 0], hit[:, 1]
    labels = forced.reshape(SHAPE)
    return {
        **gates(hit, {**x, "label": target}),
        "label_confusion": confusion(target, pred),
        "direction_confusion": confusion(x["direction"], direction),
        "flips": int((labels[:, 0] != labels[:, 1]).sum()),
        "gains": int((~left & right).sum()),
        "losses": int((left & ~right).sum()),
        "forced_ties": int((x["forced_ties"] > 1).sum()),
        "full_ties": int((x["ties"] > 1).sum()),
        "full_hits": int((x["top"] == gold).sum()),
        "off_list": int((choices != x["top"][:, None]).all(1).sum()),
        "mean_candidate_mass": float(x["mass"].mean()),
        "mean_nll": float(x["nll"].astype(float).mean()),
    }


def paired(results):
    hits = np.array([r["by_background"] for r in results], dtype=float)
    require(hits.shape == (2, COUNT), "paired panels")
    draw = np.random.default_rng(122).integers(0, COUNT, (100000, COUNT), dtype=np.int32)
    series = {"1.5": hits[0], "3": hits[1], "3_minus_1.5": hits[1] - hits[0]}
    return {
        k: {
            "mean_pp": float(v.mean() * 100 / 128),
            "ci95_pp": np.quantile(
                v[draw].mean(1) * 100 / 128, [0.025, 0.975], method="linear"
            ).tolist(),
        }
        for k, v in series.items()
    }
