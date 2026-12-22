"""Paired recount from saved predictions. Reference failure is a valid stop."""

import numpy as np

from ..bench import require
from .inference import ARMS, ONE
from .inputs import COUNT, GOLD, NO, PAIRS, YES

DRAWS = 100_000
TAIL = 0.05 / 6
EDGES = {"uu-uv": (0, 1), "uu-vu": (0, 2), "uv-vv": (1, 3), "vu-vv": (2, 3)}


def predictions(data, arm):
    top, yes, no, m, forced, gold, nll = [
        data[arm + "/" + k] for k in ("top", "yes", "no", "margin", "forced", "gold", "nll")
    ]
    require(
        all(
            x.shape == (COUNT, 4) and np.isfinite(x).all()
            for x in (top, yes, no, m, forced, gold, nll)
        )
        and (nll >= 0).all()
        and (gold == GOLD).all()
        and (m == yes - no).all()
        and (forced == np.where(m > 0, YES, NO)).all()
        and (~np.isin(top, [YES, NO]) | (top == forced)).all(),
        "prediction drift " + arm,
    )
    return top == gold, forced == gold, (m.astype(float) @ np.array([1, -1, -1, 1])) / 2


def summary(data, arm, order):
    full, forced, interaction = predictions(data, arm)

    def counts(x):
        return {
            "hits": int(x.sum()),
            "total": x.size,
            "accuracy": float(x.mean()),
            "strict": int(x.all(1).sum()),
            "quartets": len(x),
            "strict_rate": float(x.all(1).mean()),
            "edges": {
                k: {
                    "hits": int(x[:, list(pair)].all(1).sum()),
                    "rate": float(x[:, list(pair)].all(1).mean()),
                }
                for k, pair in EDGES.items()
            },
        }

    def subset(idx):
        return {
            "full": counts(full[idx]),
            "forced": counts(forced[idx]),
            "mean_nll": float(data[arm + "/nll"][idx].mean(dtype=float)),
            "forced_yes": int((data[arm + "/forced"][idx] == YES).sum()),
            "ties": int((data[arm + "/margin"][idx] == 0).sum()),
            "interaction": float(interaction[idx].mean()),
        }

    return dict(
        **subset(slice(None)),
        by_order={
            k: subset(order == j)
            for j, k in enumerate(
                ("write_AB_cue_AB", "write_BA_cue_AB", "write_AB_cue_BA", "write_BA_cue_BA")
            )
        },
    )


def reference_report(d):
    idx = d["index"]
    require(
        np.array_equal(np.sort(idx), np.arange(COUNT))
        and np.array_equal(d["donor"], idx[np.arange(COUNT) ^ 1])
        and all(
            d[k].shape == (COUNT, 2) and ((d[k] >= 0) & (d[k] < 16)).all()
            for k in ("slots", "selected", "other_selected")
        ),
        "incomplete pairs or slots",
    )
    single = d["single_top"] == d["single_gold"]
    v = d["signals"]
    require(
        single.shape == (COUNT, 2, 2)
        and (d["single_gold"] == d["codes"][:, None, :2]).all()
        and np.isfinite(v).all()
        and v.shape[:3] == (COUNT, 4, 2)
        and (v[:, [0, 2], 0] == v[:, [1, 3], 0]).all()
        and (v[:, [0, 1], 1] == v[:, [2, 3], 1]).all(),
        "single-key input drift",
    )
    rows = {}
    for j, key in enumerate(("A", "B")):
        hits = int(single[:, j].sum())
        rows[key] = {
            "hits": hits,
            "total": 2 * COUNT,
            "passed": hits >= 154,
            "mean_nll": float(d["single_nll"][:, j].mean(dtype=float)),
            "slot_hits": int((d["selected"][:, j] == d["slots"][:, j]).sum()),
            "slots": COUNT,
            "slot_accuracy": float((d["selected"][:, j] == d["slots"][:, j]).mean()),
            "accuracy": hits / (2 * COUNT),
        }
    explicit = summary(d, "explicit", idx % 4)
    explicit["passed"] = explicit["forced"]["hits"] >= 410
    misses = [k for k, x in dict(explicit=explicit, **rows).items() if not x["passed"]]
    return {"explicit": explicit, "single": rows, "misses": misses, "passed": not misses}


def bounds(d):
    full, forced, interaction = predictions(d, "both")
    strict = full.all(1).astype(float)
    cols = {"forced_minus_half": forced.mean(1) - 0.5}
    for arm in ONE:
        cols["strict_minus_" + arm] = strict - predictions(d, arm)[0].all(1)
    cols["interaction"] = interaction
    pairs = np.stack(list(cols.values()), 1).reshape(COUNT // 2, 2, 6).mean(1)
    rng = np.random.default_rng(98)
    draws = np.empty((DRAWS, 6))
    for start in range(0, DRAWS, 2000):
        batch = draws[start : start + 2000]
        batch[:] = pairs[
            rng.integers(0, len(pairs), (len(batch), len(pairs)), dtype=np.int32)
        ].mean(1)
    lower = np.quantile(draws, TAIL, axis=0, method="linear")
    return {
        k: {
            "effect": float(x.mean()),
            "lower": float(lb),
            "point_pass": bool(x.mean() > 0),
            "passed": bool(lb > 0),
        }
        for (k, x), lb in zip(cols.items(), lower, strict=True)
    }


def retention(d):
    # Did a control happen to retain the correct binary relation?
    labels = np.repeat(d["labels"][:, None, :], 4, axis=1)
    for role in range(2):
        labels[np.arange(COUNT), :, d["slots"][:, role]] = d["codes"][:, np.array(PAIRS)[:, role]]

    def kept(bank, indices):
        pair = np.take_along_axis(bank, indices[:, None, :], axis=2)
        return int(((pair[:, :, 0] == pair[:, :, 1]) == (np.array(GOLD) == YES)).sum())

    donor = labels[np.arange(COUNT) ^ 1, 1:2]
    return {
        "wrong": kept(
            np.take_along_axis(labels, d["permutation"][:, None, :], axis=2), d["selected"]
        ),
        "rotated": kept(np.roll(labels, 1, axis=2), d["selected"]),
        "other": kept(np.repeat(donor, 4, axis=1), d["other_selected"]),
        "total": COUNT * 4,
    }


def recount(refs, d=None):
    health = reference_report(refs)
    result = {
        "references": health,
        "decision": "stop_for_review",
        "comparison_scored": d is not None,
    }
    if not health["passed"]:
        require(d is None, "comparison after reference miss")
        return dict(result, interpretation="reference_miss")
    require(d is not None, "missing comparison")
    rows = {a: summary(d, a, refs["index"] % 4) for a in ARMS}
    for arm in (*ONE, "zero", "bypass", "masked", "masked_bypass", "H", "other"):
        # Check the observable part of the full-logit invariance again on disk.
        source = {
            "a_only": [0, 0, 2, 2],
            "donor_b": [0, 0, 2, 2],
            "b_only": [0, 1, 0, 1],
            "donor_a": [0, 1, 0, 1],
        }.get(arm, [0] * 4)
        for key in ("top", "yes", "no"):
            values = d[arm + "/" + key]
            require(np.array_equal(values, values[:, source]), "control leakage " + arm)
    for a in (*ONE, "zero", "bypass", "masked", "masked_bypass", "H", "other"):
        full, forced, _ = predictions(d, a)
        require((forced.sum(1) == 2).all() and (full.sum(1) <= 2).all(), "control leakage " + a)
    for x, y in (("masked", "masked_bypass"), ("zero", "bypass"), ("H", "bypass")):
        require(
            all(
                np.array_equal(d[x + "/" + k], d[y + "/" + k])
                for k in ("top", "yes", "no", "nll", "forced")
            ),
            "control mismatch",
        )
    limits = bounds(d)
    passed = all(x["passed"] for x in limits.values())
    strict = predictions(d, "both")[0].all(1)
    return dict(
        result,
        rows=rows,
        bounds=limits,
        passed=passed,
        pairs_with_success=int(strict.reshape(-1, 2).any(1).sum()),
        retained_relation=retention(refs),
        parity=True,
        interpretation="pilot_positive" if passed else "review_depth_hypothesis",
        point_misses=[k for k, x in limits.items() if not x["point_pass"]],
        imprecise=[k for k, x in limits.items() if x["point_pass"] and not x["passed"]],
    )
