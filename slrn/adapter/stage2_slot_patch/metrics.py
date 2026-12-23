"""Recount all primary and diagnostic outcomes from saved per-row predictions."""

from string import ascii_lowercase

import numpy as np

from ..bench import WORDS, require
from .inputs import INSTRUCTIONS

TAIL = 0.05 / 15
LIMITS = {"first": 0.8, "last": 0.8, "all_four": 0.5, "first_gain": 0.0, "last_gain": 0.0}


def draws():
    return np.random.Generator(np.random.PCG64(164)).integers(
        0, 128, size=(100000, 128), dtype=np.int64
    )


def check_scores(panel, a):
    gold = np.array([r["gold"] for r in panel["true"]])
    ids = np.asarray(panel["letters"])
    z = a["candidate"]
    require(
        z.shape == (512, 26)
        and all(
            v.shape == ((512, 26) if k == "candidate" else (512,)) and np.isfinite(v).all()
            for k, v in a.items()
        ),
        "score coverage",
    )
    require(np.array_equal(a["gold"], gold) and np.isin(gold, ids).all(), "target drift")
    col = np.argmax(gold[:, None] == ids, axis=1)
    g = z[np.arange(512), col]
    tied = z == z.max(1, keepdims=True)
    forced = np.where(tied, ids, np.iinfo(np.int64).max).min(1)
    rival = np.where(gold[:, None] == ids, -np.inf, z).max(1)
    other = a["other"]
    expected = np.where((g > other) | ((g == other) & (gold < a["other_id"])), gold, a["other_id"])
    require(
        np.array_equal(expected, a["top"])
        and np.array_equal(a["top_logit"], np.maximum(g, other))
        and (other >= rival).all()
        and (a["other_id"] != gold).all()
        and (a["lse"] >= a["top_logit"]).all()
        and (a["ties"] >= 1).all()
        and np.array_equal(a["margin"], g - other)
        and np.array_equal(a["nll"], a["lse"] - g)
        and np.array_equal(a["forced"], forced)
        and np.array_equal(a["forced_ties"], tied.sum(1))
        and np.array_equal(a["forced_margin"], g - rival),
        "logit recount",
    )
    return gold


def joint(x, y):
    return {f"{i}{j}": int(((x == i) & (y == j)).sum()) for i in (0, 1) for j in (0, 1)}


def counts(x):
    return {"hits": int(x.sum()), "total": x.size}


def summarize(panel, a):
    gold = check_scores(panel, a)
    top = a["top"]
    hit = top == gold
    g = gold.reshape(128, 4)
    h = hit.reshape(128, 4)
    t = top.reshape(128, 4)
    lengths = np.array([len(WORDS[r["word"]]) for r in panel["true"]])
    letters = np.array(panel["letters"])
    neutral = letters[[ascii_lowercase.index(c) for c in "un"]]
    pairs = {}
    for name, i, j in (
        ("donor_first", 0, 2),
        ("donor_last", 1, 3),
        ("instruction_A", 0, 1),
        ("instruction_B", 2, 3),
    ):
        pairs[name] = {
            "joint": joint(h[:, i], h[:, j]),
            "changed": int((t[:, i] != t[:, j]).sum()),
            "left_hits_right": int((t[:, i] == g[:, j]).sum()),
            "right_hits_left": int((t[:, j] == g[:, i]).sum()),
        }
    result = {
        "overall": counts(hit),
        "all_four": counts(h.all(1)),
        "by_role": {"A": counts(h[:, :2]), "B": counts(h[:, 2:])},
        "by_instruction": {s: counts(hit[i::2]) for i, s in enumerate(INSTRUCTIONS)},
        "by_length": {str(n): counts(hit[lengths == n]) for n in (4, 5, 6)},
        "pairs": pairs,
        "neutral_spelling": counts(top.reshape(-1, 2) == neutral),
        "opposite_endpoint": counts(top.reshape(-1, 2) == gold.reshape(-1, 2)[:, ::-1]),
        "forced": counts(a["forced"] == gold),
        "ties": int((a["ties"] > 1).sum()),
        "forced_ties": int((a["forced_ties"] > 1).sum()),
        "nll": float(a["nll"].mean(dtype=np.float64)),
        "margin": float(a["margin"].mean(dtype=np.float64)),
        "letter_mass": float(
            np.exp(a["candidate"].astype(float) - a["lse"][:, None]).sum(1).mean()
        ),
    }
    rates = {
        "first": h[:, ::2].mean(1),
        "last": h[:, 1::2].mean(1),
        "all_four": h.all(1).astype(float),
        "overall": h.mean(1),
    }
    return result, rates


def interval(x, index, q):
    # Avoid a 100000 x 128 float temporary per contrast.
    samples = np.concatenate([x[b].mean(1) for b in np.array_split(index, 20)])
    return np.quantile(samples, q, method="linear").tolist()


def gate(rates, neutral, index):
    values = {**rates, **{s + "_gain": rates[s] - neutral[s] for s in INSTRUCTIONS}}
    checks = {}
    for key, floor in LIMITS.items():
        x = values[key]
        lower = interval(x, index, TAIL)
        strict = key.endswith("_gain")
        checks[key] = {
            "rate": float(x.mean()),
            "lower": lower,
            "minimum": floor,
            "strict": strict,
            "passed": lower > floor if strict else lower >= floor,
        }
    failed = [k for k, v in checks.items() if not v["passed"]]
    return {
        "passed": not failed,
        "failed": failed,
        "missed_instructions": [s for s in INSTRUCTIONS if s in failed or s + "_gain" in failed],
        "checks": checks,
    }


def recount(panel, data, index):
    require(set(data) in ({"T", "N"}, {"T", "N", "P14", "P26"}), "partial grid")
    outcome, rates = {}, {}
    for arm, a in data.items():
        outcome[arm], rates[arm] = summarize(panel, a)
    for k in ("top", "top_logit", "candidate", "lse", "ties"):
        x = data["N"][k]
        require(
            np.array_equal(x[::4], x[2::4]) and np.array_equal(x[1::4], x[3::4]),
            "neutral duplicates",
        )
    gates = {a: gate(r, rates["N"], index) for a, r in rates.items() if a != "N"}
    letters = panel["letters"]
    balance = {
        s: {
            str(n): np.bincount(
                [
                    letters.index(r["gold"])
                    for r in panel["true"][i::2]
                    if len(WORDS[r["word"]]) == n
                ],
                minlength=26,
            ).tolist()
            for n in (4, 5, 6)
        }
        for i, s in enumerate(INSTRUCTIONS)
    }
    differences = {}
    if "P14" in data:
        require(gates["T"]["passed"], "patches after text miss")
        for a, b in (("P14", "P26"), ("P14", "T"), ("P26", "T")):
            d = {}
            for k, x in rates[a].items():
                delta = x - rates[b][k]
                d[k] = {
                    "difference": float(delta.mean()),
                    "ci95": interval(delta, index, [0.025, 0.975]),
                }
            d["joint_all_four"] = joint(rates[a]["all_four"], rates[b]["all_four"])
            differences[a + "_minus_" + b] = d
    return {
        "outcomes": outcome,
        "gates": gates,
        "letter_counts": balance,
        "differences": differences,
    }


def verify_decision(data, index, result):
    """Use row order and integer hit counts as an independent check of the gate."""
    hits = {k: (v["gold"] == v["top"]).astype(np.int16).reshape(128, 2, 2) for k, v in data.items()}
    for arm, h in hits.items():
        if arm == "N":
            continue
        per_instruction = h.sum(1)
        columns = np.column_stack(
            (per_instruction, 2 * h.all((1, 2)), per_instruction - hits["N"].sum(1))
        )
        bounds = []
        for column in columns.T:
            counts = column[index].sum(axis=1)
            bounds.append(float(np.quantile(counts / 256, 0.05 / 15, method="linear")))
        gate_result = result["gates"][arm]
        require(
            bounds
            == [
                gate_result["checks"][k]["lower"]
                for k in ("first", "last", "all_four", "first_gain", "last_gain")
            ]
            and gate_result["passed"]
            == (min(bounds[:2]) >= 0.8 and bounds[2] >= 0.5 and min(bounds[3:]) > 0),
            "independent gate drift",
        )
