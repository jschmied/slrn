"""Independent task decisions and paired background estimates."""

import numpy as np

from ..bench import require
from ..stage2_forced_choice.metrics import confusion, gate
from .inputs import COUNT, TASKS, TOKENS, decks

SHAPE = (COUNT, 2, 4, 4)


def metadata(cases):
    pairs = [(c, row) for c in cases for row in c["rows"]]
    return {
        "choices": np.array([TOKENS[row["task"]] for _, row in pairs]),
        **{k: np.array([c[k] for c, _ in pairs]) for k in ("index", "start")},
        **{
            k: np.array([row[k] for _, row in pairs])
            for k in ("task", "layout", "first", "second", "line", "card", "gold", "end")
        },
    }


def validate_grid(panel, x):
    require(
        len(panel["cases"]) == COUNT and all(np.isfinite(v).all() for v in x.values()), "bad panel"
    )
    require(
        all(np.array_equal(x[k], v) for k, v in metadata(panel["cases"]).items()), "metadata drift"
    )
    i, q, l, a, b = np.indices((COUNT, 2, 2, 4, 4)).reshape(5, -1)
    require(
        all(
            np.array_equal(x[k], v)
            for k, v in zip(
                ("index", "task", "layout", "first", "second"), (i, q, l, a, b), strict=True
            )
        ),
        "row order drift",
    )
    orders, bases, shifts = np.asarray(decks()).transpose(1, 0, 2)
    cards = bases[i[:, None], (np.arange(4) + shifts[i, b, None]) % 4]
    line = orders.argsort(1)[i, a]
    target = np.where(q == 0, cards[np.arange(i.size), a], (a + b) % 4)
    require(
        np.array_equal(x["card"], np.where(q[:, None] == 0, cards, -1))
        and np.array_equal(x["line"], np.where(q == 0, line, -1))
        and np.array_equal(x["gold"], np.asarray(TOKENS)[q, target]),
        "answer key drift",
    )
    for layout in range(2):
        mask = (q == 0) & (l == layout)
        for u, v in ((a, target), (a, line), (line, target)):
            require(
                np.array_equal(np.bincount(4 * u[mask] + v[mask], minlength=16), np.full(16, 48)),
                "card imbalance",
            )
    return target


def gates(task, hit, fields, target):
    require(task in TASKS and hit.shape == SHAPE and hit.dtype == bool, "grid drift")
    first, second = fields["first"], fields["second"]
    if task == "C":
        levels = {"direction": first, "line": fields["line"], "letter": target}
        axes = ("direction", "remap")
        column = target
    else:
        levels = {"heading": first, "turn": second, "direction": target}
        axes = ("heading", "turn")
        column = second
    checks = {"overall": gate(hit.sum(), 1536, 1383)}
    for layout in range(2):
        prefix = f"order{layout}/"
        part = hit[:, layout]
        checks[prefix + "overall"] = gate(part.sum(), 768, 653)
        for name, values in levels.items():
            for j in range(4):
                mask = values.reshape(SHAPE)[:, layout] == j
                require(mask.sum() == 192, "marginal imbalance")
                checks[prefix + f"{name}/{j}"] = gate(part[mask].sum(), 192, 164)
        for a in range(4):
            for b in range(4):
                mask = ((first == a) & (column == b)).reshape(SHAPE)[:, layout]
                require(mask.sum() == 48, "cell imbalance")
                checks[prefix + f"cell/{a}/{b}"] = gate(part[mask].sum(), 48, 41)
        for axis, name in enumerate(axes, 1):
            n = part.sum(axis)
            checks[prefix + "pairs/" + name] = gate((n * (n - 1) // 2).sum(), 1152, 922)
    both = hit.all(axis=1)
    checks["both_orders"] = gate(both.sum(), 768, 615)
    checks["perfect_groups"] = gate(both.all(-1).sum(), 192, 116)
    require(len(checks) == 65, "incomplete checks")
    return {
        "passed": all(v["shortfall"] == 0 for v in checks.values()),
        "checks": checks,
        "by_background": hit.sum(axis=(1, 2, 3)).tolist(),
        "perfect_backgrounds": int(hit.all(axis=(1, 2, 3)).sum()),
    }


def diagnostics(task, x, target, pred):
    a = x["first"]
    if task == "C":
        direction = (x["card"] == pred[:, None]).argmax(1)
        order = np.asarray(decks())[:, 0]
        line = order.argsort(1)[x["index"], direction]
        return {
            "direction_confusion": confusion(a, direction),
            "line_confusion": confusion(x["line"], line),
            "selected_lines": np.bincount(line, minlength=4).tolist(),
        }
    b = x["second"]
    other = (a != 0) & (b != 0)
    heading = (pred == a) & other
    turn = (pred == b) & other
    hit = pred == target
    return {
        "north_or_straight": {"hits": int(hit[~other].sum()), "total": int((~other).sum())},
        "neither": {
            "hits": int(hit[other].sum()),
            "total": int(other.sum()),
            "heading": int(heading.sum()),
            "turn_from_north": int(turn.sum()),
            "overlap": int((heading & turn).sum()),
            "union": int((heading | turn).sum()),
        },
    }


def summarize(task, x, target):
    hit = (x["forced"] == x["gold"]).reshape(SHAPE)
    pred = (x["choices"] == x["forced"][:, None]).argmax(1)
    left, right = hit[:, 0], hit[:, 1]
    answers = pred.reshape(SHAPE)
    return {
        **gates(task, hit, x, target),
        **diagnostics(task, x, target, pred),
        "answer_confusion": confusion(target, pred),
        "flips": int((answers[:, 0] != answers[:, 1]).sum()),
        "gains": int((~left & right).sum()),
        "losses": int((left & ~right).sum()),
        "forced_ties": int((x["forced_ties"] > 1).sum()),
        "full_ties": int((x["ties"] > 1).sum()),
        "full_hits": int((x["top"] == x["gold"]).sum()),
        "off_list": int((x["choices"] != x["top"][:, None]).all(1).sum()),
        "mean_candidate_mass": float(x["mass"].mean()),
        "mean_nll": float(x["nll"].astype(float).mean()),
    }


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
    results = {}
    for i, task in enumerate(TASKS):
        mask = x["task"] == i
        results[task] = summarize(task, {k: v[mask] for k, v in x.items()}, target[mask])
    return results


def paired(results):
    hits = {
        f"{size}/{task}": np.asarray(r[task]["by_background"], dtype=float)
        for size, r in zip(("1.5", "3"), results, strict=True)
        for task in TASKS
    }
    require(all(v.shape == (COUNT,) for v in hits.values()), "paired panels")
    for task in TASKS:
        hits[f"3_minus_1.5/{task}"] = hits[f"3/{task}"] - hits[f"1.5/{task}"]
    for size in ("1.5", "3"):
        hits[f"{size}/C_minus_T"] = hits[f"{size}/C"] - hits[f"{size}/T"]
    draw = np.random.default_rng(127).integers(0, COUNT, (100000, COUNT), dtype=np.int32)
    return {
        k: {
            "mean_pp": float(v.mean() * 100 / 32),
            "ci95_pp": np.quantile(
                v[draw].mean(1) * 100 / 32, [0.025, 0.975], method="linear"
            ).tolist(),
        }
        for k, v in hits.items()
    }
