"""Descriptive A-K contrasts and the frozen single-write screen on completed reports."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from data.manifests import _id
from data.synthetic import LOADS
from eval.decision import _contrast, _finish, _key, _read_pairs, _require, _validate_runs
from slrn.model import KEY_MODELS
from slrn.single_write import ORIGINALS, PARENTS

_FIELDS = ("position", "write_position", "target", "lag", "load_at_query", "intervening_writes")


def _queries(row):
    """Fingerprint ordered query identities, excluding model outputs and replay diagnostics."""
    details = row.get("query_metadata")
    _require(
        isinstance(details, list) and len(details) == row["queries"],
        "missing or incomplete query metadata",
    )
    identity = []
    for query, lag in zip(details, row["lags"], strict=True):
        fields = tuple(query.get(k) for k in _FIELDS)
        _require(
            all(type(x) is int for x in fields[:4])
            and query["lag"] == lag == query["position"] - query["write_position"],
            "invalid ordered query metadata",
        )
        identity.append(fields)
    if any("correct" in q for q in details):
        _require(
            all(q.get("correct") in (0, 1) for q in details)
            and sum(q["correct"] for q in details) == row["correct"],
            "inconsistent query hits",
        )
    return sha256(json.dumps(identity).encode()).digest()


def _collector(hits, reference, first):
    # _paired validates IDs, counts and ordered lags. Also match targets and positions
    # across every cell, keeping just reference digests and the two A1 hit vectors.
    def collect(row):
        key, case = _key(row), row["case_id"]
        digest = _queries(row)
        if first:
            reference[key, case] = digest
        else:
            _require((key, case) in reference, f"unmatched paired case {case} in {key}")
            _require(reference[key, case] == digest, f"unmatched queries for {case} in {key}")
        name, split, n = key
        if (name, split) == ("A1", "far") and n in hits:
            hits[n][case] = row["correct"]

    return collect


def _read(paths, reports, count):
    queries, runs = {}, {}
    hits = {label: {1: {}, 16: {}} for label in reports}
    for label, report in reports.items():
        _require(
            type(report["eval_count"]) is int and report["eval_count"] == count,
            f"wrong eval_count for {label}",
        )
        runs[label] = paths[label].parent, report["evaluation"], report["paired_sha256"]

    def collector(label):
        return _collector(hits[label], queries, label == "T0")

    means, hist, leakage = _read_pairs("A-K", runs, count, collector)
    # A1 case IDs are hashes of manifest coordinates. Recover the shared order
    # even when JSONL files have been shuffled independently.
    recipe = reports["T0"]["evaluation"]["manifests"]["A1"]["recipe"]
    scores = {label: {} for label in hits}
    for n, rows in hits["T0"].items():
        ids = [_id(recipe["seed"], "screening", "A1", n, "far", i) for i in range(count)]
        _require(rows.keys() == set(ids), "A1 case IDs disagree with manifest")
        for label in hits:
            scores[label][n] = np.array([hits[label][n][i] for i in ids])
    return means, scores, hist, leakage


def _comparison(scores, left, right, n, tail=1.25):
    a, b = scores[left][n], scores[right][n]
    count, queries = len(a), min(n, 8)
    delta = a - b
    # Restart the same generator for common indices across comparisons. Bound
    # temporary storage and resample whole histories, including all eight N=16 hits.
    rng = np.random.Generator(np.random.PCG64(11))
    draws = np.empty(10_000)
    for start in range(0, len(draws), 100):
        indices = rng.integers(count, size=(100, count))
        draws[start : start + 100] = 100 * delta[indices].sum(axis=1) / (count * queries)
    interval = np.percentile(draws, [tail, 100 - tail], method="linear")
    return {
        "left": left,
        "right": right,
        "n": n,
        "sequences": count,
        "accuracy": float(a.sum()) / (count * queries),
        "parent_accuracy": float(b.sum()) / (count * queries),
        "difference_pp": 100 * int(delta.sum()) / (count * queries),
        "percentiles": [tail, 100 - tail],
        "interval_pp": interval.tolist(),
        "bootstrap_seed": 11,
        "draws": len(draws),
    }


def _descriptive(means, scores):
    def a1(left, right, loads):
        return _contrast(means, left, right, "A1", "far", loads)

    results = {
        "H-Bind": [a1("D0", v, (4, 16)) for v in ("A0", "A0-abs") if v in means],
        "H-Decay": a1("M0-d", "M0", LOADS),
        "matrix": [a1("M0-d", v, LOADS) for v in ("D0", "D1", "D1-relative") if v in means],
    }
    readers = [v for v in ("D1", "D1-relative") if v in means]
    results["H1"] = [a1(v, "T0", (16,)) for v in readers]
    for contrast in results["H1"]:
        stats = _comparison(scores, contrast["left"], "T0", 16, tail=2.5)
        contrast["ci95_pp"] = stats["interval_pp"]
    results["H2-K"] = [_contrast(means, v, "D0", "A2-H2-K", "far", (4, 16)) for v in readers]
    return results


def evaluate(paths: dict[str, Path], reports: dict, count: int):
    """Validate all pairings in one pass. Keep chapter 6 on native arms only."""
    _require(type(count) is int and count > 0, "expected positive history count")
    candidates = [v for v in PARENTS if v in paths]
    labels = (*ORIGINALS, *candidates)
    _require(
        candidates and paths.keys() == reports.keys() == set(labels),
        "unexpected or missing single-write arms",
    )
    native = [(paths[v], reports[v]) for v in KEY_MODELS]
    _, control = _validate_runs("A-K", native)
    means, scores, hist, leakage = _read(paths, {v: reports[v] for v in labels}, count)
    chapter6 = _finish("A-K", control, {v: means[v] for v in KEY_MODELS}, hist, leakage)
    _require(chapter6["decision"] in ("review", "screen_pass"), "chapter 6 validation failed")
    return chapter6, _compare(means, scores, chapter6)


def _compare(means, scores, chapter6):
    """Only far A1 N=1 gates passage, retaining the two-candidate correction on repeat."""
    candidates = [v for v in PARENTS if v in scores]
    passed = []
    results = {}
    for label in candidates:
        parent = PARENTS[label]
        primary = _comparison(scores, label, parent, 1)
        if (
            chapter6["decision"] == "screen_pass"
            and primary["accuracy"] > 0.10
            and primary["difference_pp"] >= 3
            and primary["interval_pp"][0] > 0
        ):
            passed.append(label)
        results[label] = {"N1": primary, "N16": _comparison(scores, label, parent, 16)}
    return {
        "passed": passed,
        "candidates": results,
        "descriptive": _descriptive(means, scores),
        "paired_d0": _comparison(scores, "D0", "D0-unit", 16, tail=2.5),
    }
