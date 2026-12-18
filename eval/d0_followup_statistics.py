"""One checkpoint pair of the frozen A-K D0 follow-up, in manifest order."""

import math
from numbers import Real

import numpy as np

_CONDITIONS = ("intact", "target_only")
_FAMILY = 18
_TAIL = 2.5 / _FAMILY
_BATCH = 100


def _scalar(value):
    return isinstance(value, Real) and not isinstance(value, bool) and 0 <= value < math.inf


def _validate_arm(where, arm, tests, scores, native):
    where = f"{where} {arm}"
    if not isinstance(scores, dict) or not scores:
        raise ValueError(f"{where}: expected scores")
    for condition in _CONDITIONS:
        loss = scores.get(condition)
        hit = scores.get(f"{condition}_correct")
        norms = scores.get(f"{condition}_norms")
        name = f"{where} {condition}"
        if not _scalar(loss):
            raise ValueError(f"{name}: invalid NLL {loss!r}")
        if type(hit) is not int or hit not in (0, 1):
            raise ValueError(f"{name}: invalid correctness {hit!r}")
        if not isinstance(norms, list) or len(norms) != 2 or not all(map(_scalar, norms)):
            raise ValueError(f"{name}: invalid norms {norms!r}")
        if arm == "native":
            if ("A" in tests or "B" in tests) and min(norms) < 1e-8:
                raise ValueError(f"{name}: native norm below 1e-8 in {norms}")
            continue
        if arm in ("A", "B") and min(norms) == 0:
            raise ValueError(f"{name}: zero changed norm in {norms}")
        if arm == "A":
            continue

        first, second = native[f"{condition}_norms"]
        expected = [first if arm == "B" else min(first, 6.0), second]
        if not np.allclose(norms, expected, rtol=2e-5, atol=2e-5):
            raise ValueError(f"{name}: got norms {norms}, expected {expected}")
        if arm == "C" and first <= 6:
            # The replay copies the native score on inactive rows.
            reference = native[condition], native[f"{condition}_correct"]
            if (loss, hit) != reference:
                raise ValueError(f"{name}: inactive cap got {(loss, hit)}, expected {reference}")


def _validate(rows, tests):
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty history list")
    if not isinstance(tests, tuple) or not tests or tests != tuple(t for t in "ABC" if t in tests):
        raise ValueError("expected a nonempty sorted unique tuple of A, B, C")
    seen = set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not row:
            raise ValueError(f"row {i}: expected a history dict")
        case, lag, prediction = row.get("case_id"), row.get("lag"), row.get("prediction")
        where = f"row {i} case {case}"
        if not isinstance(case, str) or not case or case in seen:
            raise ValueError(f"{where}: missing or duplicate case_id")
        seen.add(case)
        if type(lag) is not int or not 128 <= lag <= 255:
            raise ValueError(f"{where}: invalid lag {lag!r}")
        if type(prediction) is not int or not 0 <= prediction < 256:
            raise ValueError(f"{where}: invalid prediction {prediction!r}")
        for arm in ("native", *tests):
            _validate_arm(where, arm, tests, row.get(arm), row.get("native"))


def _scores(rows, arm):
    def column(key):
        return np.array([row[arm][key] for row in rows], dtype=np.float64)

    scores = {}
    for condition in _CONDITIONS:
        scores[condition] = column(condition)
        scores[f"{condition}_accuracy"] = column(f"{condition}_correct")
        scores[f"{condition}_norms"] = column(f"{condition}_norms")
    scores["penalty"] = scores["intact"] - scores["target_only"]
    return scores


def _benefits(rows, test, native, changed):
    g = native["target_only"] - changed["target_only"]
    c = native["penalty"] - changed["penalty"]
    i = native["intact"] - changed["intact"]
    error = i - g - c
    bad = np.flatnonzero(~np.isfinite(error) | (np.abs(error) > 1e-10))
    if bad.size:
        j = bad[0]
        raise ValueError(
            f"{rows[j]['case_id']} {test}: i-g-c = {error[j]} for {i[j]}, {g[j]}, {c[j]}"
        )
    return {"g": g, "c": c, "i": i}


def _bootstrap(values, draws):
    """Reuse whole-history multiplicities across all tests and all three benefits."""
    rng = np.random.Generator(np.random.PCG64(11))
    n, width = values.shape
    samples = np.empty((draws, width))
    for start in range(0, draws, _BATCH):
        batch = samples[start : start + _BATCH]
        indices = rng.integers(n, size=(len(batch), n), dtype=np.int64)
        indices += n * np.arange(len(batch))[:, None]
        counts = np.bincount(indices.ravel(), minlength=indices.size).reshape(indices.shape)
        batch[:] = counts @ values / n
    levels = [2.5, 97.5, _TAIL, 100 - _TAIL]
    return np.percentile(samples, levels, axis=0, method="linear").T.tolist()


def _criterion(test, key, interval):
    lo, hi, lower, upper = interval
    guard = "g" if test == "C" else "c"
    threshold = -0.10 if key == guard else 0.10
    passed = lower > threshold
    return {
        "ci95": [lo, hi],
        "adjusted_ci": [lower, upper],
        "threshold": threshold,
        "pass": passed,
        "outcome": "pass" if passed else "miss" if upper <= threshold else "unresolved",
        "material_harm": upper < -0.10,
    }


def _blocks(values):
    """Each statistic is in block order, computed over histories."""
    return {
        "mean": values.mean(axis=0).tolist(),
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
    }


def _summary(scores, index):
    return {
        key: _blocks(x[index]) if key.endswith("_norms") else float(x[index].mean())
        for key, x in scores.items()
    }


def _describe(scores, benefits, index):
    native = scores["native"]
    tests = {}
    for test, effects in benefits.items():
        changed = scores[test]
        entry = {
            "changed": _summary(changed, index),
            "contrasts": {key: {"mean": float(x[index].mean())} for key, x in effects.items()},
        }
        if test == "C":
            intact = native["intact_norms"][index, 0] > 6
            target = native["target_only_norms"][index, 0] > 6
            entry["activations"] = {
                "intact": int(intact.sum()),
                "target_only": int(target.sum()),
                "overlap": int((intact & target).sum()),
            }
        else:
            entry["norm_ratios"] = {}
            for condition in _CONDITIONS:
                key = f"{condition}_norms"
                entry["norm_ratios"][condition] = _blocks(changed[key][index] / native[key][index])
        tests[test] = entry
    return {"native": _summary(native, index), "tests": tests}


def _analyze(rows, tests, draws):
    if type(draws) is not int or draws <= 0:
        raise ValueError("expected a positive integer draw count")
    _validate(rows, tests)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        scores = {arm: _scores(rows, arm) for arm in ("native", *tests)}
        benefits = {t: _benefits(rows, t, scores["native"], scores[t]) for t in tests}
        report = _describe(scores, benefits, slice(None))
        lags = np.array([row["lag"] for row in rows])
        bins = {}
        for start in range(128, 256, 32):
            mask = (lags >= start) & (lags < start + 32)
            bucket = {"count": int(mask.sum())}
            if bucket["count"]:
                bucket.update(_describe(scores, benefits, mask))
            bins[f"{start}-{start + 31}"] = bucket

        columns = {(t, k): x for t, effects in benefits.items() for k, x in effects.items()}
        intervals = _bootstrap(np.column_stack(list(columns.values())), draws)
    for (test, key), interval in zip(columns, intervals, strict=True):
        report["tests"][test]["contrasts"][key].update(_criterion(test, key, interval))
    for entry in report["tests"].values():
        failed = [k for k, v in entry["contrasts"].items() if not v["pass"]]
        entry["failed_criteria"] = failed
        entry["pass"] = not failed
    return {
        **report,
        "histories": len(rows),
        "by_lag": bins,
        "bootstrap": {
            "generator": "PCG64",
            "seed": 11,
            "draws": draws,
            "batch_size": _BATCH,
            "family_size": _FAMILY,
            "adjusted_percentiles": [_TAIL, 100 - _TAIL],
            "method": "linear",
        },
        "survivors": [t for t in tests if report["tests"][t]["pass"]],
    }


def analyze(rows, tests) -> dict:
    """Evaluate one pair. The runner checks manifest order and gates transfer.

    Accuracy is a fraction. Norm ratios are changed / native per history, then
    summarized by block. Only overall adjusted intervals determine survivors.
    """
    if not isinstance(rows, list) or len(rows) != 1000:
        raise ValueError("expected 1000 histories")
    return _analyze(rows, tests, 100_000)
