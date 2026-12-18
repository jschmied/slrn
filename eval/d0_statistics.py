"""Paired first-query accounting and decisions for the A-K D0 diagnostic."""

import math
from numbers import Real

import numpy as np

_MATRICES = ("M0", "M0-d")
_ARMS = ("D0", *_MATRICES)
_LOSSES = ("intact", "target_only", "patch1", "patch2", "undamped", "matched_undamped")
_HITS = ("native_correct", "probe_correct")
_CONTEXT = ("penalty", "single1", "single2", "interaction")
_TAIL = 2.5 / 17


def _scores(rows):
    """Check alignment without sorting. The caller verifies the original manifest."""
    if rows.keys() != set(_ARMS):
        raise ValueError(f"expected {_ARMS}, got {list(rows)}")
    n = len(rows["D0"])
    scores = {}
    for arm in _ARMS:
        if not n or len(rows[arm]) != n:
            raise ValueError(f"invalid history count for {arm}: {len(rows[arm])}, D0: {n}")
        losses = _LOSSES + (("uniform", "matched_uniform") if arm == "D0" else ())
        fields = losses + _HITS
        values = {key: np.empty(n, dtype=np.float64) for key in fields}
        seen = set()
        for i, row in enumerate(rows[arm]):
            case, lag = row.get("case_id"), row.get("lag")
            where = f"{arm} row {i} case {case}"
            if not isinstance(case, str) or not case or case in seen:
                raise ValueError(f"{where}: missing or duplicate case_id")
            seen.add(case)
            if type(lag) is not int or not 128 <= lag <= 255:
                raise ValueError(f"{where}: invalid lag {lag}")
            ref = rows["D0"][i]
            if (case, lag) != (ref["case_id"], ref["lag"]):
                raise ValueError(f"{where}: lag {lag} disagrees with {ref['case_id']} {ref['lag']}")
            for key in fields:
                x = row.get(key)
                if key in _HITS:
                    valid = type(x) is int and x in (0, 1)
                else:
                    valid = isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)
                if not valid:
                    raise ValueError(f"{where}: invalid {key} {x!r}")
                values[key][i] = x
        scores[arm] = values
    return scores


def _check(rows, name, actual, reference, tolerance=1e-10):
    error = np.abs(actual - reference)
    bad = np.flatnonzero(~np.isfinite(error) | (error > tolerance))
    if bad.size:
        i = bad[0]
        case = rows["D0"][i]["case_id"]
        raise ValueError(f"{case}: {name} error {error[i]} ({actual[i]} vs {reference[i]})")


def _measure(rows):
    arms = _scores(rows)
    contrasts = {}
    for arm, x in arms.items():
        intact, target = x["intact"], x["target_only"]
        if arm != "D0":
            tolerance = 2e-5 + 2e-5 * np.abs(target)
            _check(rows, f"{arm} matched_undamped", x["matched_undamped"], target, tolerance)
            if arm == "M0":
                _check(rows, "M0 undamped", x["undamped"], target, tolerance)

        x["penalty"] = intact - target
        x["single1"] = intact - x["patch1"]
        x["single2"] = intact - x["patch2"]
        x["after2"] = x["patch2"] - target
        x["after1"] = x["patch1"] - target
        x["interaction"] = x["single1"] - x["after2"]
        x["B1"] = (x["single1"] + x["after2"]) / 2
        x["B2"] = (x["single2"] + x["after1"]) / 2
        _check(rows, f"{arm} B1+B2=P", x["B1"] + x["B2"], x["penalty"])
        contrasts[f"probe_pp_{arm}"] = 100 * (x["probe_correct"] - x["native_correct"])

    d = arms["D0"]
    gaps = {}
    for arm in _MATRICES:
        x = arms[arm]
        gaps[arm] = d["intact"] - x["intact"]
        g = d["target_only"] - x["target_only"]
        c = d["penalty"] - x["penalty"]
        b1, b2 = d["B1"] - x["B1"], d["B2"] - x["B2"]
        _check(rows, f"{arm} G+C=intact gap", g + c, gaps[arm])
        _check(rows, f"{arm} excess B1+B2=C", b1 + b2, c)
        contrasts[f"G_{arm}"], contrasts[f"C_{arm}"] = g, c
        contrasts[f"B1_{arm}"], contrasts[f"B2_{arm}"] = b1, b2

    for key in ("undamped", "matched_undamped", "uniform", "matched_uniform"):
        contrasts[f"{key}_D0"] = d["target_only"] - d[key]
    damped = arms["M0-d"]
    contrasts["undamped_M0-d"] = damped["target_only"] - damped["undamped"]
    contrasts["undamped_difference"] = contrasts["undamped_D0"] - contrasts["undamped_M0-d"]
    return contrasts, arms, gaps


def effects(rows) -> dict[str, np.ndarray]:
    """The 17 FP64 vectors in input order. G, C and B suffixes name the subtracted arm."""
    return _measure(rows)[0]


def _bootstrap(values, draws):
    """One draw of history multiplicities applies to every column, including context."""
    rng = np.random.Generator(np.random.PCG64(11))
    n, width = values.shape
    samples = np.empty((draws, width))
    for start in range(0, draws, 100):
        batch = samples[start : start + 100]
        indices = rng.integers(n, size=(len(batch), n), dtype=np.int64)
        # Disjoint bins for each row avoid materializing a batch x n x width tensor.
        indices += n * np.arange(len(batch))[:, None]
        counts = np.bincount(indices.ravel(), minlength=indices.size).reshape(indices.shape)
        batch[:] = counts @ values / n
    return np.percentile(samples, [2.5, 97.5, _TAIL, 100 - _TAIL], axis=0, method="linear")


def _label(low, high, threshold):
    if low > threshold:
        return "positive"
    if high < -threshold:
        return "negative"
    if low >= -threshold and high <= threshold:
        return "small"
    return "unresolved"


def _priority(left, right):
    if {left, right} == {"positive", "negative"}:
        return "comparator_dependent"
    if left == right == "positive":
        return "priority"
    if left == "positive":
        return "compare_M0_only"
    if right == "positive":
        return "review_M0-d"
    return "open" if "unresolved" in (left, right) else "closed"


def _target(labels):
    actions = []
    raw, matched = labels["undamped_D0"], labels["matched_undamped_D0"]
    if raw == "positive":
        actions.append("Investigate attenuation.")
        if matched != "positive":
            actions.append("Test an amplitude control.")
    elif raw == "negative":
        actions.append("Keep attenuation over the tested undamped replacement.")
    if matched == "positive":
        actions.append("Investigate relative mode weighting at fixed magnitude.")
    if labels["undamped_difference"] == "positive":
        actions.append("Undamping narrows the gap to M0-d.")
    else:
        actions.append("Do not attribute the excess D0 loss to decay.")

    raw, matched = labels["uniform_D0"], labels["matched_uniform_D0"]
    if raw == "negative":
        actions.append("Keep the native gate over a raw uniform replacement.")
    if matched == "positive":
        actions.append("Test gate allocation while preserving scale.")
    elif raw == "positive" and matched == "small":
        actions.append("Investigate gate scale first.")

    if raw == "positive" and matched == "negative":
        actions.append("The uniform gate benefit reverses under norm matching.")

    if labels["probe_pp_D0"] == "positive":
        arms = [arm for arm in _ARMS if labels[f"probe_pp_{arm}"] == "positive"]
        actions.append(f"Investigate downstream decoding for {', '.join(arms)}.")
    if not any(
        labels[key] == "positive"
        for key in (
            "undamped_D0",
            "matched_undamped_D0",
            "uniform_D0",
            "matched_uniform_D0",
            "probe_pp_D0",
        )
    ):
        actions.append(
            "The isolated gap remains unexplained. Binding failure needs separate evidence."
        )
    return actions


def _decisions(contrasts, means):
    labels = {key: entry["label"] for key, entry in contrasts.items()}
    status = {k: _priority(labels[f"{k}_M0"], labels[f"{k}_M0-d"]) for k in ("G", "C")}
    priority = [k for k in status if status[k] == "priority"]
    if len(priority) == 2:
        actions = [
            "Investigate isolated retrieval and competing writes separately.",
            "Report both effects for each change.",
        ]
    elif priority == ["G"]:
        actions = ["Investigate isolated retrieval. Defer changes aimed at competing writes."]
    elif priority == ["C"]:
        actions = ["Investigate competing writes. Leave the isolated reader alone."]
    else:
        actions = ["Stop general D0 redesign. Retain comparator-specific findings."]
    guidance = {
        "comparator_dependent": "Opposite signs across matrices. Defer a general change.",
        "compare_M0_only": "Compare with the undamped reference only.",
        "review_M0-d": "Review the learned solution of M0-d.",
        "open": "Leave unresolved deficits open without escalation.",
        "closed": "Close small or reversed deficits.",
    }
    actions.extend(f"{k} — {guidance[v]}" for k, v in status.items() if v in guidance)
    if "G" in priority:
        actions.extend(_target(labels))

    blocks, reversals = [], []
    if "C" in priority:
        for i in (1, 2):
            if all(labels[f"B{i}_{arm}"] == "positive" for arm in _MATRICES):
                blocks.append(i)
                if means[f"single{i}"] * means[f"after{3 - i}"] < 0:
                    reversals.append(i)
        if not blocks:
            actions.append("Retain the whole-path result. Defer block-specific changes.")
        elif reversals or len(blocks) == 2:
            actions.append("Test both blocks jointly before targeting either alone.")
        else:
            actions.append(f"Test block {blocks[0]} for interference.")
    return {
        **status,
        "priority": priority,
        "nominated_blocks": blocks,
        "marginal_sign_reversals": reversals,
        "offsets": [
            k for k, v in labels.items() if k.startswith(("B1_", "B2_")) and v == "negative"
        ],
        "recommendations": actions,
    }


def _analyze(rows, draws):
    family, arms, gaps = _measure(rows)
    if len(family) != 17 or draws <= 0:
        raise ValueError("expected 17 contrasts and positive draw count")
    context = {(arm, key): x[key] for arm, x in arms.items() for key in _CONTEXT}
    columns = np.column_stack([*family.values(), *context.values()])
    intervals = _bootstrap(columns, draws).T.tolist()
    contrasts = {}
    for key, (lo, hi, low, high) in zip(family, intervals[:17], strict=True):
        probe = key.startswith("probe_pp_")
        threshold = 3.0 if probe else 0.10
        contrasts[key] = {
            "mean": float(family[key].mean()),
            "unit": "pp" if probe else "nats",
            "ci95": [lo, hi],
            "adjusted_ci": [low, high],
            "threshold": threshold,
            "label": _label(low, high, threshold),
        }
    means = {arm: {k: float(v.mean()) for k, v in x.items()} for arm, x in arms.items()}
    ci95 = {arm: {} for arm in arms}
    for (arm, key), interval in zip(context, intervals[17:], strict=True):
        ci95[arm][key] = interval[:2]
    return {
        "histories": len(rows["D0"]),
        "bootstrap": {
            "generator": "PCG64",
            "seed": 11,
            "draws": draws,
            "batch_size": 100,
            "adjusted_percentiles": [_TAIL, 100 - _TAIL],
            "method": "linear",
        },
        "means": means,
        "ci95": ci95,
        "intact_gap": {arm: float(gap.mean()) for arm, gap in gaps.items()},
        "contrasts": contrasts,
        "decisions": _decisions(contrasts, means["D0"]),
    }


def analyze(rows) -> dict:
    """Summarize 1,000 verified histories with shared paired bootstrap draws.

    contrasts uses the same keys as effects(). means and ci95 are indexed by arm,
    then field. single1 and after2 are the two block 1 marginals (likewise 2 and 1).
    Correctness means are fractions, lifts are pp. decisions uses adjusted CIs only
    for qualification and checks both mean marginals of each nominated D0 block.
    """
    if len(rows.get("D0", ())) != 1000:
        raise ValueError("expected 1000 D0 histories")
    return _analyze(rows, 100_000)
