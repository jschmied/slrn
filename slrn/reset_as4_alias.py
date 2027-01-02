"""Finite AS-4 under ambiguous successor observations, single CPU thread."""

import argparse
import os
import resource
import signal
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations, permutations, product
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import reset_as4 as e0
from . import reset_as4_census as census
from . import reset_as4_sensor as sensor
from . import reset_generator_check as ck
from . import reset_generators as models
from .reset_generators import DOMAIN, require

LIMIT = 720
MEMORY = 4 * 1024**3
METHODS = ("direct", "even", "union", "cycles", "fingerprint", "both")
OUTSIDE = ((2, 3, 1, 0, 6, 7, 5, 4), (1, 3, 4, 5, 6, 0, 7, 2))


COUNTS = (1, 28, 210, 420, 105)


def partitions(smoke):
    for k in range(5):
        sets = (
            pairs for subset in combinations(DOMAIN, 2 * k) for pairs in census.matchings(subset)
        )
        for pairs in sets:
            classes = list(DOMAIN)
            for x, y in pairs:
                classes[y] = x
            yield k, tuple(classes)
            if smoke:
                break


def reference():
    """Explicit named tables under right-translation anchoring, independent of blocks."""
    moves = sorted({ck.op(i, j) for i in DOMAIN for j in DOMAIN})
    left = {ck.op(i, 0) for i in DOMAIN}
    laws = [ck.law(s, t) for s, t in product((1, 3), (0, 2))]
    both, union = set(), set()
    for tail in permutations(DOMAIN[1:]):
        g = (0,) + tail
        inv = tuple(g.index(i) for i in DOMAIN)

        def rename(row, g=g, inv=inv):
            return bytes(g[row[i]] for i in inv)

        named = {m: rename(m) for m in moves}
        both.update(a + b for a in named.values() for b in named.values())
        union.update(named[a] + named[b] for a in left for b in left)
        union.update(rename(a) + rename(b) for a, b in laws)
    require(len(both) == 91036 and len(union) == 28036 and union <= both, "I-053 libraries")
    return both, union


def decode(model, evidence):
    return tuple(tuple(sensor.winners(sensor.scores(model, x)) for x in row) for row in evidence)


def assignments(choices):
    require(len(choices) == 7 and all(0 < len(c) <= 2 for c in choices), "choice size")
    return sorted(
        row + (next(iter(set(DOMAIN) - set(row))),)
        for row in product(*choices)
        if len(set(row)) == 7
    )


def classify(rows, union):
    """No sensor configuration or target is available at this stage."""
    candidates = list(product(*map(assignments, rows)))
    bits = dict.fromkeys(METHODS, 0)
    for i, (a, b) in enumerate(candidates):
        bit = 1 << i
        bits["direct"] |= bit
        if models.even(a) and models.even(b):
            bits["even"] |= bit
        if bytes(a + b) in union:
            bits["union"] |= bit
        fp = ck.fingerprint((a, b))
        if all(shape in census.CYCLES for shape in fp):
            bits["cycles"] |= bit
        if fp in ck.classes("both"):
            bits["fingerprint"] |= bit
        if census.compatible(a) & census.compatible(b):
            bits["both"] |= bit
    return candidates, bits


def independent_index(classes):
    index = defaultdict(list)
    for row in permutations(DOMAIN):
        index[bytes(classes[i] for i in row[:7])].append(row)
    return index


def check_sensor(classes, pair, model, project, evidence, rows):
    """Scoring only. The oracle checks every score, including all ties."""
    raw_misses = 0
    for a, x in product((0, 1), DOMAIN[:7]):
        obs = evidence[a][x]
        truth = pair[a][x]
        expected = tuple(i for i in DOMAIN if classes[i] == classes[truth])
        raw, projected = project(obs)
        raw_misses += raw != expected
        require(rows[a][x] == projected == expected, "endpoint labels")
        require(
            all(
                s * len(expected) == model[1] * int(i in expected)
                for i, s in enumerate(sensor.scores(model, obs))
            ),
            "score calibration",
        )
    return raw_misses


def trial(classes, pair, model, project, index, library):
    both, union = library
    obs = sensor.evidence(classes, pair)
    t = time.perf_counter_ns()
    rows = decode(model, obs)
    decode_ns = time.perf_counter_ns() - t
    t = time.perf_counter_ns()
    space, bits = classify(rows, union)
    search_ns = time.perf_counter_ns() - t
    t = time.perf_counter_ns()
    raw_misses = check_sensor(classes, pair, model, project, obs, rows)
    full = [index[bytes(classes[i] for i in r[:7])] for r in pair]
    require(space == list(product(*full)), "permutation enumeration")
    folds = 8 - len(set(classes))
    require(len(space) == 4**folds, "candidate count")
    target = space.index(pair)
    expected = sum(1 << j for j, (a, b) in enumerate(space) if bytes(a + b) in both)
    require(bits["both"] == expected, "block reference")
    for a, b in (
        ("union", "both"),
        ("both", "fingerprint"),
        ("fingerprint", "cycles"),
        ("cycles", "even"),
    ):
        require(bits[a] & ~bits[b] == 0, "nesting")
    require(bits["even"].bit_count() == (1 if not folds else len(space) // 4), "parity count")
    record = {
        "input_sha256": e0.digest(e0.encode(obs)),
        "raw_set_misses": raw_misses,
        "decoded": rows,
        "sets": bits,
        "target": target,
        "decode_ns": decode_ns,
        "search_ns": search_ns,
    }
    if folds:
        # A distinct odd partner for every in-family truth, with identical raw observations.
        i, j = next((i, j) for i, j in combinations(DOMAIN, 2) if classes[i] == classes[j])
        twin = pair[0], tuple(j if v == i else i if v == j else v for v in pair[1])
        require(sensor.evidence(classes, twin) == obs and bytes(sum(twin, ())) not in both, "twins")
        record["twin"] = space.index(twin)
    if bits["both"].bit_count() == 1:
        winner = space[bits["both"].bit_length() - 1]
        # Verify the predicted pair as a mathematical object, even on an outside truth.
        require(ck.accepted(winner, "both"), "conditional witness")
        record["prediction"] = winner
    record["check_ns"] = time.perf_counter_ns() - t
    return record


def summarize(records):
    out = {}
    for key in METHODS:
        counts = Counter(census.outcome(r["sets"][key], r["target"]) for r in records)
        out[key] = {k: counts[k] for k in ("correct", "ambiguous", "unsupported", "wrong")}
    return {
        "logs": len(records),
        "outcomes": out,
        "raw_set_misses": sum(r["raw_set_misses"] for r in records),
        "wrong_on_twin": sum("twin" in r and "prediction" in r for r in records),
        "comparisons": {
            key: {
                "different": sum(r["sets"][key] != r["sets"]["both"] for r in records),
                "only_other_correct": sum(
                    r["sets"][key] == 1 << r["target"] and r["sets"]["both"] != 1 << r["target"]
                    for r in records
                ),
                "only_both_correct": sum(
                    r["sets"]["both"] == 1 << r["target"] and r["sets"][key] != 1 << r["target"]
                    for r in records
                ),
            }
            for key in ("even", "union", "cycles", "fingerprint")
        },
    }


def analyze(report, checkpoint, smoke):
    census.compatible.cache_clear()
    ck.classes.cache_clear()
    start = time.perf_counter_ns()
    library = reference()
    table = census.catalog()["both"]
    keys = census.smoke_keys() if smoke else sorted(table)
    worlds = [table[key] for key in keys] + [OUTSIDE]
    require(
        not ck.accepted(OUTSIDE, "both") and ck.fingerprint(OUTSIDE) in ck.classes("both"),
        "short-cycle counterexample",
    )
    shared = [bytes(a + b) in library[1] for a, b in worlds]
    require(sum(shared) == (3 if smoke else 14) and not shared[-1], "union classes")
    report.update(worlds=worlds, in_union=shared, library_ns=time.perf_counter_ns() - start)
    for k, classes in partitions(smoke):
        anchors = sensor.calibration(classes)
        t = time.perf_counter_ns()
        model = sensor.fit(anchors)
        fit_ns = time.perf_counter_ns() - t
        require(len(model[0]) == 10 - k, "calibration rank")
        t = time.perf_counter_ns()
        index = independent_index(classes)
        project = sensor.projected(anchors)
        panel = {
            "folds": k,
            "classes": classes,
            "fit_ns": fit_ns,
            "model": model,
            "anchor_sha256": e0.digest(e0.encode(anchors)),
            "reference_ns": time.perf_counter_ns() - t,
            "records": [trial(classes, p, model, project, index, library) for p in worlds],
        }
        report["panels"].append(panel)
        if len(report["panels"]) % 100 == 1:
            checkpoint()
    groups = {}
    for k in range(5):
        panels = [p for p in report["panels"] if p["folds"] == k]
        require(len(panels) == (1 if smoke else COUNTS[k]), "partitions")
        labels = ["shared" if flag else "extra" for flag in shared[:-1]] + ["outside"]
        for label in ("shared", "extra", "outside"):
            records = [
                r
                for p in panels
                for group, r in zip(labels, p["records"], strict=True)
                if group == label
            ]
            stats = summarize(records)
            groups[f"{k}_{label}"] = stats
            if label != "outside":
                require(
                    stats["outcomes"]["both"]["wrong"] == 0
                    and stats["outcomes"]["both"]["unsupported"] == 0,
                    "positive",
                )
            if k == 0:
                require(stats["outcomes"]["direct"]["correct"] == len(records), "injective")
    require(len({p["classes"] for p in report["panels"]}) == len(report["panels"]), "duplicate")
    report["summary"] = groups
    report["checks"] = {
        "logs": sum(g["logs"] for g in groups.values()),
        "candidates": sum(len(p["records"]) * 4 ** p["folds"] for p in report["panels"]),
    }


def run():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--open", action="store_true")
    args = parser.parse_args()
    sources = [Path(m.__file__) for m in (models, ck, e0, census, sensor)] + [Path(__file__)]
    report = {
        "study": "as4-alias",
        "mode": "smoke" if args.smoke else "open",
        "python": sys.version.split()[0],
        "pins": {p.name: e0.digest(p.read_bytes()) for p in sources},
        "limit_s": LIMIT,
        "memory_limit": MEMORY,
        "calibration_resets": 16,
        "transition_calls": 14,
        "complete": False,
        "outcome": "INCOMPLETE",
        "panels": [],
    }
    args.out.touch(exist_ok=False)

    def usage():
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024

    def save(check=True):
        report.update(
            wall_s=time.monotonic() - start, cpu_s=time.process_time(), peak_bytes=usage()
        )
        report["artifact_bytes"] = 0
        while True:
            data = e0.encode(report)
            if len(data) == report["artifact_bytes"]:
                break
            report["artifact_bytes"] = len(data)
        with NamedTemporaryFile(dir=args.out.parent, delete=False) as tmp:
            try:
                tmp.write(data)
                tmp.flush()
                if check and (usage() >= MEMORY or time.monotonic() - start >= LIMIT):
                    raise TimeoutError("resource budget")
                os.replace(tmp.name, args.out)
            finally:
                Path(tmp.name).unlink(missing_ok=True)

    save(False)
    previous = signal.signal(signal.SIGALRM, e0.alarm)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, LIMIT - 10 - (time.monotonic() - start)))
    try:
        analyze(report, save, args.smoke)
        report.update(complete=True, outcome="SMOKE" if args.smoke else "DIAGNOSTIC")
        save()
    except Exception as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        limited = isinstance(exc, (TimeoutError, MemoryError))
        report.update(
            complete=False,
            outcome="INCOMPLETE" if limited else "INVALID",
            reason=f"{type(exc).__name__}: {exc}",
        )
        save(False)
        if not limited:
            raise
        return 2
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
