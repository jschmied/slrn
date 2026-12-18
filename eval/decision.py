"""One-seed G2a screening, independently by task (plan 6 and 7.1).

Run python -m eval.decision runs/T0/report.json runs/T1/report.json ...
Pass exact final report paths, one budget per task. Read-only, JSON on stdout.
tasks[task].decision is invalid, incomplete, escalate, stop, review or screen_pass.
Only matched validation controls select the budget. A screen_pass concerns the
controls and data quality only. All H1/H2 differences are descriptive, in pp.
For each far A1/A2 or AT1/AT2 cell, compare the upper end of a two-sided
95% sequence bootstrap interval to 1/256 + 0.01. T0 holdout is diagnostic.
The 1000-query minimum includes the single-query N=1 sweep point.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import numpy as np

from data.manifests import AK_CELLS, AT_CELLS
from data.synthetic import LAG_BINS, LOADS, OFFSETS, SPACING_OFFSETS, SPACINGS
from slrn.budget import ESCALATION_UPDATES, SCREENING_UPDATES
from slrn.model import configurations

TARGET = {"A-K": ("far", 16), "A-T": ("seen", 4)}
CONTROL_TARGET = 0.90
CHANCE_LIMIT = 1 / 256 + 0.01
MIN_QUERIES = 1000
Cell = tuple[str, str, int]


def _key(row) -> Cell:
    return row["name"], row["split"], row["n"]


def _target(task, variant):
    split, n = TARGET[task]
    if variant == "T1":
        split = "near"
    elif variant != "T0":
        raise ValueError("validation control must be T0 or T1")
    return split, n


def _validation(task, variant, evaluation):
    split, n = _target(task, variant)
    matches = [c["accuracy"] for c in evaluation["cells"] if _key(c) == ("validation", split, n)]
    if len(matches) != 1 or type(matches[0]) not in (int, float) or not 0 <= matches[0] <= 1:
        raise ValueError(f"expected one validation {split} N={n} accuracy for {variant}")
    return matches[0]


def validation_passes(task, variant, evaluation) -> bool:
    """Check only the matched validation accuracy, including on validation-only runs."""
    return _validation(task, variant, evaluation) >= CONTROL_TARGET


def _grid(task):
    far, _ = TARGET[task]
    cells = {("validation", s, n) for s in ("near", far) for n in LOADS}
    if task == "A-K":
        for name in ("A-Near", "A1", "A2-H2-K", "A-Boundary", "A1-sequence"):
            loads, splits = AK_CELLS["A1" if name == "A1-sequence" else name]
            cells.update((name, s, n) for s in splits for n in loads)
    else:
        for name, (loads, split) in AT_CELLS.items():
            if not name.startswith("AT-Intervention"):
                cells.update((name, split, n) for n in loads)
        cells.add(("AT-Spacing", "spacing", 2))
    return cells


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_cells(task, evaluation, count):
    cells = {}
    histories = Counter()
    _require(
        math.isfinite(evaluation["validation_query_nll"])
        and evaluation["validation_query_nll"] >= 0,
        "invalid validation query nll",
    )
    for c in evaluation["cells"]:
        key = name, _, n = _key(c)
        _require(key not in cells and type(n) is int, f"duplicate or invalid cell {key}")
        sequences = count * (len(SPACINGS) if name == "AT-Spacing" else 1)
        queries = sequences * (1 if task == "A-T" else min(8, n))
        _require(
            all(type(c[k]) is int for k in ("sequences", "queries", "correct"))
            and c["sequences"] == sequences
            and c["queries"] == queries
            and 0 <= c["correct"] <= queries
            and type(c["accuracy"]) in (int, float)
            and math.isclose(c["accuracy"], c["correct"] / queries, abs_tol=1e-8)
            and math.isfinite(c["nll"])
            and c["nll"] >= 0,
            f"invalid totals, accuracy or nll for {key}",
        )
        if task == "A-K" and key[1] == "far" and name != "A1-sequence":
            loads = evaluation["load_at_query_counts"].get(f"{name}/far/{n}")
            if loads is not None:
                _require(loads == {str(n): queries}, f"expected full load for {key}")
        cells[key] = c
        histories[name] += sequences
    expected = _grid(task)
    _require(cells.keys() == expected, f"unexpected or missing cells {expected ^ cells.keys()}")
    manifests = evaluation["manifests"]
    _require(manifests.keys() == histories.keys(), "missing or extra manifest")
    hashes = {}
    for name, size in histories.items():
        m = manifests[name]
        digest = m["sha256"]
        _require(
            isinstance(digest, str) and digest and m["histories"] == size,
            f"invalid manifest for {name}",
        )
        hashes[name] = digest
    return cells, hashes


def _paired(task, directory, evaluation, cells, reference, checksum, *, on_row=None):
    """Match IDs and ordered query lags, independently of JSONL row order.

    Retain only one reference index. Histograms of correct counts per sequence
    suffice for both the offset-weighted means and T1's cluster bootstrap.
    """
    filename = evaluation["paired_file"]
    _require(Path(filename).name == filename and filename, "expected paired_file basename")
    pairs = {}
    hist = defaultdict(lambda: defaultdict(Counter))
    digest = sha256()
    with (directory / filename).open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            key = _, split, n = _key(row)
            case = row["case_id"]
            _require(
                key in cells and type(n) is int and isinstance(case, str) and case,
                f"invalid paired case {key}",
            )
            _require((key, case) not in pairs, f"duplicate case {case} in {key}")
            q, hits, lags = row["queries"], row["correct"], row["lags"]
            _require(
                type(q) is int
                and q == (1 if task == "A-T" else min(n, 8))
                and type(hits) is int
                and 0 <= hits <= q
                and isinstance(lags, list)
                and len(lags) == q
                and all(type(d) is int for d in lags),
                f"invalid paired counts or lags for {key}",
            )
            if task == "A-K":
                lo, hi = LAG_BINS[split]
                _require(all(lo <= d <= hi for d in lags), f"wrong lag bin {key}")
                offset = 0
            else:
                offset = lags[0]
                allowed = SPACING_OFFSETS if split == "spacing" else OFFSETS[split]
                _require(offset in allowed, f"incorrect offset for {key}")
            pairs[key, case] = tuple(lags)
            hist[key][offset][hits] += 1
            if on_row is not None:
                on_row(row)
    if checksum is not None:
        _require(digest.hexdigest() == checksum, "paired file checksum mismatch")
    if reference is not None:
        _require(reference == pairs, "unmatched paired case IDs or lags")
    means = {}
    for key, cell in cells.items():
        strata = hist[key]
        sizes = [h.total() for h in strata.values()]
        correct = sum(hits * freq for h in strata.values() for hits, freq in h.items())
        _require(
            sum(sizes) == cell["sequences"] and correct == cell["correct"],
            f"paired totals disagree for {key}",
        )
        split = key[1]
        if task == "A-T" and split != "spacing":
            _require(
                len(strata) == len(OFFSETS[split]) and max(sizes) - min(sizes) <= 1,
                f"missing or unbalanced offsets for {key}",
            )
            means[key] = fmean(h[1] / h.total() for h in strata.values())
        else:
            means[key] = cell["accuracy"]
    return pairs, means, hist


def _upper95(strata, queries_per_case):
    """97.5th percentile of 10k sequence bootstraps, stratified by A-T offset.

    Resampling the histogram by multinomial counts is equivalent to drawing
    sequence IDs with replacement. Keep every query in a case together.
    """
    # With no successes the empirical bootstrap degenerates to zero. Bound
    # P(any hit in a sequence) instead, conservatively using equal stratum sizes.
    if all(max(h) == 0 for h in strata.values()):
        size = len(strata) * min(h.total() for h in strata.values())
        return 1 - 0.025 ** (1 / size)
    rng = np.random.default_rng(11)
    draws = np.zeros(10_000)
    for offset in sorted(strata):
        counts = strata[offset]
        size = counts.total()
        hits = sorted(counts)
        weights = [counts[k] / size for k in hits]
        sample = rng.multinomial(size, weights, size=len(draws))
        draws += (sample * hits).sum(axis=1) / (size * queries_per_case)
    return float(np.quantile(draws / len(strata), 0.975))


def _controls(task, means, hist):
    split, n = TARGET[task]
    near = ("A-Near" if task == "A-K" else "AT-Near", "near", n)
    far = ("A1" if task == "A-K" else "AT1-seen", split, n)
    scores = {
        "T0_near": means["T0"][near],
        "T1_near": means["T1"][near],
        "T0_far": means["T0"][far],
    }
    issues = [name for name, acc in scores.items() if acc < CONTROL_TARGET]
    bounds = []
    for key, acc in sorted(means["T1"].items()):
        name, s, load = key
        if s not in ("far", "seen", "holdout") or name in ("validation", "A1-sequence"):
            continue
        q = min(8, load) if task == "A-K" else 1
        upper = _upper95(hist[key], q)
        sequences = sum(h.total() for h in hist[key].values())
        bounds.append(
            {
                "name": name,
                "split": s,
                "n": load,
                "accuracy": acc,
                "upper95": upper,
                "sequences": sequences,
                "queries": sequences * q,
            }
        )
        if upper > CHANCE_LIMIT:
            issues.append(f"T1 far upper95 above chance + 1 pp in {name} N={load}")
    return dict(**scores, T1_far=bounds, chance_limit=CHANCE_LIMIT, issues=issues)


def _contrast(means, left, right, name, split, loads):
    cells = []
    for n in loads:
        key = name, split, n
        a, b = means[left][key], means[right][key]
        cells.append(
            {
                "n": n,
                "left": a,
                "right": b,
                "delta_pp": 100 * (a - b),
                "floor": max(a, b) <= 0.10,
                "ceiling": min(a, b) >= 0.97,
            }
        )
    return {
        "left": left,
        "right": right,
        "cells": cells,
        "mean_pp": fmean(c["delta_pp"] for c in cells),
        "floor": all(c["floor"] for c in cells),
        "ceiling": all(c["ceiling"] for c in cells),
    }


def _descriptive(task, means, flags):
    if task == "A-K":
        h2 = _contrast(means, "D1", "D0", "A2-H2-K", "far", (4, 16))
        if h2["floor"] or h2["ceiling"]:
            flags.append("H2-K floor or ceiling, inspect capacity and binding")
        return {"H1": _contrast(means, "D1", "T0", "A1", "far", (16,)), "H2-K": h2}

    results = {}
    for split in ("seen", "holdout"):

        def compare(left, right, split=split):
            return _contrast(means, left, right, f"AT2-{split}", split, (2, 4))

        phases = ("D1-L-P1", "D1-L-P2")
        for n, label in ((4, "H1-T"), (16, "stress")):
            results[f"{label}-{split}"] = {
                v: _contrast(means, v, "T0", f"AT1-{split}", split, (n,))
                for v in ("D0-L", "L16-L", *phases)
            }
        if means["T0"][f"AT1-{split}", split, 4] < CONTROL_TARGET:
            flags.append(f"T0 below 90% on {split} N=4")
        p1, p2 = (compare(v, "D0-L") for v in phases)
        a, b = p1["mean_pp"], p2["mean_pp"]
        results[f"H2-T-{split}"] = {
            "P1": p1,
            "P2": p2,
            "mean_pp": (a + b) / 2,
            "P2_minus_P1_pp": b - a,
            "opposite_signs": a * b < 0,
        }
        if a * b < 0:
            flags.append(f"opposite permutation signs on {split}")
        for p in (p1, p2):
            if p["floor"] or p["ceiling"]:
                flags.append(f"{p['left']} vs D0-L floor or ceiling on {split}")
        binding = compare("D0-L", "D0")
        if binding["mean_pp"] < 0:
            flags.append(f"D0 stronger than D0-L on {split}")
        results[f"secondary-{split}"] = [
            binding,
            compare("L16-L", "T0"),
            *(compare(v, "L16-L") for v in (*phases, "D0-L")),
        ]
    return results


def _label(variant, permutation):
    return f"{variant}-{permutation}" if variant == "D1-L" else variant


def _validate_runs(task, reports):
    from slrn import gain, single_write

    expected = set(configurations(task))
    first = reports[0][1]
    protocol = single_write if first.get("experiment") == single_write.VERSION else gain
    gain_run = first.get("experiment") == protocol.VERSION
    if gain_run:
        _require(task == "A-K", "gain experiment requires A-K")
        protocol.check_seeds(first["init_seed"], first["data_seed"])
    init_seed = first["init_seed"] if gain_run else 11
    runs = {}
    run_ids = set()
    updates = reports[0][1]["optimizer_updates"]
    count = reports[0][1]["eval_count"]
    for path, report in reports:
        variant, permutation = report["variant"], report["permutation"]
        label = _label(variant, permutation)
        _require((variant, permutation) in expected, f"unexpected {variant} {permutation}")
        _require(label not in runs and report["run_id"] not in run_ids, f"duplicate run {label}")
        _require(report["status"] == "complete", f"{label} status is not complete")
        _require(report.get("experiment") == first.get("experiment"), "mixed experiments")
        if protocol is single_write:
            expected_options = protocol.settings(
                variant, init_seed=init_seed, data_seed=first["data_seed"]
            )
            _require(
                all(report.get(k) == v for k, v in expected_options.items()),
                "inconsistent single-write settings",
            )
        if gain_run:
            protocol.check_seeds(report["init_seed"], report["data_seed"])
            _require(
                report["init_seed"] == init_seed
                and report["data_seed"] == first["data_seed"] == report["training"]["seed"]
                and report["calibration_sha256"] == gain.RECORD_SHA256
                and report["audit_sha256"] == first["audit_sha256"]
                and not report["unscaled"],
                "inconsistent A-K gain reports",
            )
        _require(
            report["precision"] == "fp32"
            and type(report["seed"]) is int
            and report["seed"] == init_seed,
            f"{label} requires fp32 and seed {init_seed}",
        )
        _require(
            type(report["optimizer_updates"]) is int
            and report["optimizer_updates"] == updates
            and updates in (SCREENING_UPDATES, ESCALATION_UPDATES),
            "wrong or mixed budget",
        )
        _require(
            type(report["eval_count"]) is int and report["eval_count"] == count > 0,
            "wrong or mixed eval_count",
        )
        run_ids.add(report["run_id"])
        runs[label] = path.parent, report["evaluation"], report.get("paired_sha256")

    missing = sorted({_label(*v) for v in expected} - runs.keys())
    validation = {}
    for model in ("T0", "T1"):
        if model in runs:
            split, n = _target(task, model)
            accuracy = _validation(task, model, runs[model][1])
            validation[model] = {
                "split": split,
                "n": n,
                "accuracy": accuracy,
                "passed": accuracy >= CONTROL_TARGET,
            }
    failed = any(not v["passed"] for v in validation.values())
    escalate = failed and updates == SCREENING_UPDATES
    flags = []
    result = {
        "optimizer_updates": updates,
        "eval_count": count,
        "missing": missing,
        "validation": validation,
        "escalate": escalate,
        "diagnostics": flags,
        "descriptive": {},
    }
    # The driver may have only validation results when choosing the arm budget.
    if missing:
        result["decision"] = ("escalate" if escalate else "stop") if failed else "incomplete"
    return runs, result


def _arm(task, reports):
    runs, result = _validate_runs(task, reports)
    if result["missing"]:
        return result
    return _finish(task, result, *_read_pairs(task, runs, result["eval_count"]))


def _read_pairs(task, runs, count, collector=None):
    reference = hashes = t1_hist = None
    means = {}
    leakage = []
    for label, (directory, evaluation, checksum) in runs.items():
        cells, digests = _check_cells(task, evaluation, count)
        if hashes is None:
            hashes = digests
        _require(hashes == digests, f"{label} manifest hash mismatch")
        callback = collector(label) if collector is not None else None
        pairs, means[label], hist = _paired(
            task, directory, evaluation, cells, reference, checksum, on_row=callback
        )
        if reference is None:
            reference = pairs
        if label == "T1":
            t1_hist = hist
        leakage_ok = evaluation.get("leakage_ok")
        if leakage_ok is not True and not (label == "T0" and leakage_ok is None):
            leakage.append(label)

    return means, t1_hist, leakage


def _finish(task, result, means, t1_hist, leakage):
    count = result["eval_count"]
    flags = result["diagnostics"]
    failed = any(not v["passed"] for v in result["validation"].values())
    escalate = result["escalate"]
    controls = _controls(task, means, t1_hist)
    controls["leakage_failures"] = sorted(leakage)
    if leakage:
        controls["issues"].append("leakage check failed or missing")
    # Section 7.1 counts paired queries, including the N=1 sweep point.
    if count < MIN_QUERIES:
        controls["issues"].append("fewer than 1000 paired queries per screening bin")
    result["controls"] = controls
    result["descriptive"] = _descriptive(task, means, flags)
    if failed:
        result["decision"] = "escalate" if escalate else "stop"
    else:
        result["decision"] = "review" if controls["issues"] else "screen_pass"
    return result


def decide(paths: list[Path]) -> dict:
    """Summarize exactly the supplied reports. Keep integrity failures local to each task."""
    grouped = defaultdict(list)
    _require(paths, "expected report paths")
    for path in paths:
        report = json.loads(path.read_text())
        _require(report["task"] in TARGET, f"unknown task in {path}")
        grouped[report["task"]].append((path, report))
    tasks = {}
    for task, reports in grouped.items():
        try:
            tasks[task] = _arm(task, reports)
        except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
            tasks[task] = {
                "decision": "invalid",
                "escalate": False,
                "validation": {},
                "diagnostics": [str(exc)],
                "descriptive": {},
            }
    return {"stage": "G2a", "confirmatory": False, "tasks": tasks}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("reports", type=Path, nargs="*", metavar="REPORT")
    parser.add_argument("--summary", type=Path, help="read final paths from the driver CSV")
    args = parser.parse_args()
    if bool(args.summary) == bool(args.reports):
        parser.error("provide either --summary or explicit reports")
    if args.summary:
        with args.summary.open(newline="") as stream:
            args.reports = [Path(row["report"]) for row in csv.DictReader(stream)]
    print(json.dumps(decide(args.reports), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
