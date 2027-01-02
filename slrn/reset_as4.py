"""AS-4 finite extraction from common observation logs, one CPU thread."""

import argparse
import hashlib
import json
import os
import resource
import signal
import sys
import time
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import reset_generator_check as verify
from . import reset_generators as models
from .reset_generators import DOMAIN, PRIORS, require

LIMIT = 720
MEMORY = 4 * 1024**3
GAUGES = ((3, 6, 0, 4, 2, 7, 5, 1), (4, 1, 7, 3, 2, 6, 0, 5), (2, 0, 6, 5, 7, 1, 3, 4))


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def worlds(gauge):
    # Ground truth uses a four-cycle and its partner on two disjoint layers.
    # Actions operate on named labels. Layout changes are never passed to fit().
    a = (1, 2, 3, 0, 5, 6, 7, 4)
    partners = {
        "quaternion": (4, 7, 6, 5, 2, 1, 0, 3),
        "dihedral": (4, 7, 6, 5, 0, 3, 2, 1),
        "commuting": (4, 5, 6, 7, 0, 1, 2, 3),
        "two_orbits": (3, 0, 1, 2, 7, 4, 5, 6),
        "outside": (4, 5, 7, 6, 0, 1, 3, 2),
    }

    def rename(row):
        return tuple(gauge.index(row[k]) for k in gauge)

    out = {name: (rename(a), rename(b)) for name, b in partners.items()}
    lhs, rhs = out["quaternion"]
    out["impostor"] = lhs, rhs[:6] + rhs[:5:-1]
    require(
        verify.fingerprint(out["dihedral"])[:2] == verify.fingerprint(out["outside"])[:2],
        "matched cycles",
    )
    require(verify.fingerprint(out["outside"])[2] == (2, 6), "outside product")
    return out


def prefix(pair, n):
    return tuple(row[:n] for row in pair)


def follow(step, x, word):
    for a in word:
        x = step(a, x)
    return x


def shortest(step, start):
    paths = [None] * 8
    paths[start] = ()
    pending = [start]
    for x in pending:
        for a in (0, 1):
            y = step(a, x)
            if paths[y] is None:
                paths[y] = paths[x] + (a,)
                pending.append(y)
    return paths


def exercise(step, truth):
    # All words of lengths 2 through 6, all starts, including both orders.
    start = time.perf_counter_ns()
    seen = 0
    for d in range(2, 7):
        for word in product((0, 1), repeat=d):
            for x in DOMAIN:
                y = x
                for a in word:
                    y = truth[a][y]
                require(follow(step, x, word) == y, "composition")
                seen += 1
    d = verify.distances(truth)
    paths = [shortest(step, x) for x in DOMAIN]
    absent = 0
    for x, y in product(DOMAIN, repeat=2):
        word = paths[x][y]
        if word is None:
            require(d[x][y] == 99, "false impossibility")
            absent += 1
        else:
            end = x
            for a in word:
                end = truth[a][end]
            require(len(word) == d[x][y] and end == y, "goal certificate")
    check_ns = time.perf_counter_ns() - start
    # Same cached shortest-path task for every successful export. Cold cache per Q.
    costs = []
    for q in (1, 16, 64, 256):
        cache = {}
        answers = []
        start = time.perf_counter_ns()
        for j in range(q):
            x, y = j % 8, (j // 8 + j + 1) % 8
            if x not in cache:
                cache[x] = shortest(step, x)
            answers.append(cache[x][y])
        elapsed = time.perf_counter_ns() - start
        require(answers == [paths[j % 8][(j // 8 + j + 1) % 8] for j in range(q)], "cache")
        costs.append(
            {
                "q": q,
                "execute_ns": elapsed,
                "sources": len(cache),
                "cache_bytes": len(encode(cache)),
            }
        )
    return {
        "words": seen,
        "goals": paths,
        "unreachable": absent,
        "checks_ns": check_ns,
        "workloads": costs,
    }


def validate(data, prior, source):
    mathematical = verify.mathematical(data, prior)
    require(source == mathematical, "source fidelity")
    step = models.load(data, prior)
    verify.parity(mathematical, step)
    return step


def evaluate(rows, prior, truth, source):
    start = time.perf_counter_ns()
    candidates, charts = models.fit(rows, prior)
    fit_ns = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    # Only unique fits submit an executable. Preserve two behavioral
    # witnesses when ambiguous, and bind the complete set by a hash.
    ordered = sorted(candidates)
    records = [models.pack(prior, candidates[pair]) for pair in ordered[:2]]
    compile_ns = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    require(candidates.keys() == verify.completions(rows, prior), "completion set")
    loaded = [validate(data, prior, pair) for data, pair in zip(records, ordered[:2], strict=True)]
    eligible = verify.accepted(truth, prior)
    require(eligible == (truth in candidates), "coverage")
    unique = len(ordered) == 1
    correct = unique and ordered[0] == truth
    # Source refers only to the independently certified unrestricted fit at seven.
    if source is not None:
        require(source == truth and unique == eligible, "certified acquisition")
    status = (
        "AMBIGUOUS"
        if len(ordered) > 1
        else "UNSUPPORTED"
        if not ordered
        else ("CERTIFIED" if source is not None else "CONDITIONAL")
    )
    outcome = {
        "prior": prior,
        "status": status,
        "count": len(ordered),
        "charts": charts,
        "completion_sha256": digest(encode(ordered)),
        "records_hex": [x.hex() for x in records],
        "record_bytes": len(records[0]) if unique else None,
        "chart_bytes": 8 if unique and charts else 0,
        "truth_in_class": eligible,
        "exact": correct,
        "wrong_unique": unique and not correct,
        "fit_ns": fit_ns,
        "compile_ns": compile_ns,
    }
    if unique:
        pred = ordered[0]
        outcome["truth_errors"] = sum(pred[a][x] != truth[a][x] for a, x in product((0, 1), DOMAIN))
        outcome["source_errors"] = (
            sum(pred[a][x] != source[a][x] for a, x in product((0, 1), DOMAIN))
            if source is not None
            else None
        )
        outcome["reload_errors"] = sum(
            loaded[0](a, x) != pred[a][x] for a, x in product((0, 1), DOMAIN)
        )
        require(
            outcome["source_errors"] in (None, 0) and outcome["reload_errors"] == 0,
            "export fidelity",
        )
    if len(ordered) > 1:
        a, x = next(
            (a, x) for a, x in product((0, 1), DOMAIN) if ordered[0][a][x] != ordered[1][a][x]
        )
        require(x >= len(rows[0]), "observed disagreement")
        outcome["separator"] = [a, x, ordered[0][a][x], ordered[1][a][x]]
    outcome["verify_ns"] = time.perf_counter_ns() - start
    if source is not None and unique:
        outcome["execution"] = exercise(loaded[0], truth)
    return outcome


def controls(cells):
    by_name = {c["name"]: c for c in cells}
    for c in cells:
        name = c["name"]
        full = c["prefixes"][-1]["fits"]
        allowed = {"direct", "even", "relation", "left", "both"}
        if name in ("dihedral", "commuting"):
            allowed.remove("left")
        if name == "two_orbits":
            allowed.remove("relation")
        if name == "outside":
            allowed = {"direct", "even"}
        if name == "impostor":
            allowed = {"direct"}
        require(
            {p for p, t in full.items() if t["status"] == "CERTIFIED"} == allowed, "typed support"
        )
        for p in allowed:
            require(
                full[p]["execution"]["unreachable"] == (32 if name == "two_orbits" else 0),
                "goal support",
            )
    q = by_name["quaternion"]
    bad = by_name["impostor"]
    for i in range(2):
        a, b = q["prefixes"][i], bad["prefixes"][i]
        require(a["input_sha256"] == b["input_sha256"], "shared evidence")
        for prior in PRIORS:
            for field in ("completion_sha256", "records_hex", "status"):
                require(a["fits"][prior][field] == b["fits"][prior][field], "hidden selection")
    require(bad["prefixes"][1]["fits"]["both"]["wrong_unique"], "impostor")
    record = bytes.fromhex(q["prefixes"][-1]["fits"]["both"]["records_hex"][0])

    def reject(data, source, reason):
        try:
            validate(data, "both", source)
        except ValueError as exc:
            require(str(exc) == reason, "wrong refusal")
            return reason
        raise ValueError("invalid export accepted")

    sign = bytearray(record)
    sign[12] ^= 1
    negatives = {
        "sign": reject(bytes(sign), q["truth"], "source fidelity"),
        "schema": reject(record[:3] + bytes([3]) + record[4:], q["truth"], "record type"),
        "outside": reject(record, by_name["outside"]["truth"], "source fidelity"),
        "impostor": reject(record, bad["truth"], "source fidelity"),
    }
    step = models.load(record, "both")
    try:
        verify.parity(q["truth"], lambda a, x, back=False: step(a, x))
    except ValueError as exc:
        negatives["inverse"] = str(exc)
    else:
        raise ValueError("invalid inverse accepted")
    return negatives


def study(name, truth):
    panels = []
    for n in (5, 6, 7):
        rows = prefix(truth, n)
        t = time.perf_counter_ns()
        unrestricted = verify.completions(rows, "direct")
        source = next(iter(unrestricted)) if len(unrestricted) == 1 else None
        check_ns = time.perf_counter_ns() - t
        fits = {prior: evaluate(rows, prior, truth, source) for prior in PRIORS}
        require(fits["direct"]["count"] == {5: 36, 6: 4, 7: 1}[n], "unrestricted count")
        require(
            fits["even"]["count"] == {5: 9, 6: 1, 7: int(name != "impostor")}[n], "parity count"
        )
        panels.append(
            {
                "calls": 2 * n,
                "resets": 2 * n,
                "transitions": 2 * n,
                "rows": rows,
                "input_sha256": digest(encode(rows)),
                "source_check_ns": check_ns,
                "fits": fits,
            }
        )
    return {"name": name, "truth": truth, "prefixes": panels}


def alarm(*_):
    raise TimeoutError("wall reserve reached")


def run():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--open", action="store_true")
    args = parser.parse_args()
    sources = [Path(m.__file__) for m in (models, verify)]
    sources.append(Path(__file__))
    report = {
        "study": "as4-finite",
        "mode": "smoke" if args.smoke else "open",
        "python": sys.version.split()[0],
        "pins": {p.name: digest(p.read_bytes()) for p in sources},
        "limit_s": LIMIT,
        "memory_limit": MEMORY,
        "calls": [10, 12, 14],
        "complete": False,
        "outcome": "INCOMPLETE",
        "layouts": [],
    }
    args.out.touch(exist_ok=False)
    verify.classes.cache_clear()

    def usage():
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
        report.update(wall_s=time.monotonic() - start, cpu_s=time.process_time(), peak_bytes=peak)
        return peak

    def save():
        usage()
        report["artifact_bytes"] = 0
        while True:
            data = encode(report)
            if len(data) == report["artifact_bytes"]:
                break
            report["artifact_bytes"] = len(data)
        with NamedTemporaryFile(dir=args.out.parent, delete=False) as tmp:
            try:
                tmp.write(data)
                tmp.flush()
                if report["complete"] and (usage() >= MEMORY or time.monotonic() - start >= LIMIT):
                    raise TimeoutError("serialization budget")
                os.replace(tmp.name, args.out)
            finally:
                Path(tmp.name).unlink(missing_ok=True)

    save()
    previous_handler = signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, LIMIT - 10 - (time.monotonic() - start)))
    try:
        for gauge in (DOMAIN,) if args.smoke else GAUGES:
            start_layout = time.monotonic()
            row = {"gauge": gauge, "cells": [], "checked": False}
            report["layouts"].append(row)
            for name, truth in worlds(gauge).items():
                row["cells"].append(study(name, truth))
                save()
                if usage() >= MEMORY:
                    raise MemoryError("peak RSS")
            row["negatives"] = controls(row["cells"])
            row.update(checked=True, wall_s=time.monotonic() - start_layout)
            save()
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
        save()
        if not limited:
            raise
        return 2
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
