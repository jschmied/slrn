"""Open AS-3 control. Transfer a calibrated channel, never an action table."""

import argparse
import os
import resource
import signal
import sys
import time
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import reset_as4 as e0
from . import reset_as4_sensor as sensor
from . import reset_generator_check as ck
from . import reset_generators as models
from .reset_generators import DOMAIN, require

LIMIT = 720
MEMORY = 4 * 1024**3


def view(i, j):
    def sign(k, x):
        return 1 - 2 * ((k & x).bit_count() % 2)

    return tuple(sign(k, i) + sign(k, 8 + j) for k in range(16))


def source():
    return tuple((view(i, i), view(i, (i + 1) % 8)) for i in DOMAIN)


def calibrate(samples):
    t = time.perf_counter_ns()
    model = sensor.fit(samples)
    fit_ns = time.perf_counter_ns() - t
    require(len(model[0]) == 15, "rank")
    t = time.perf_counter_ns()
    differences = tuple(sensor.difference(b, a) for a, b in samples)
    contrast_ns = time.perf_counter_ns() - t

    def first(obs):
        scores = sensor.scores(model, obs)
        i = scores.index(max(scores))
        require(scores == tuple(model[1] * int(x == i) for x in DOMAIN), "off grid")
        return i

    def second(obs):
        scores = tuple(sensor.dot(obs, d) for d in differences)
        require(sorted(scores) == [-16] + [0] * 6 + [16], "contrast")
        return scores.index(-16)

    return (
        first,
        second,
        {"model": model, "differences": differences, "fit_ns": fit_ns, "contrast_ns": contrast_ns},
    )


def scene(g, phase, reverse):
    common, c = e0.worlds(g)["commuting"]
    d = tuple(g.index(4 * (1 - x // 4) + (phase - x % 4) % 4) for x in g)
    require(ck.fingerprint((common, d))[:2] == ck.fingerprint((common, c))[:2], "cycles")
    left, right = (d, c) if reverse else (c, d)
    anchors = tuple(view(x, x) for x in g)
    log = tuple(view(g[i], g[j]) for i, j in zip(common + left, common + right, strict=True))
    return anchors, log, ((common, left), (common, right))


def nearest(anchors, obs):
    return sensor.winners(tuple(sensor.dot(obs, a) for a in anchors))


def halves(values):
    require(
        len(values) == 16 and all(tuple(sorted(row)) == DOMAIN for row in (values[:8], values[8:])),
        "rows",
    )
    return values[:8], values[8:]


def transfer(anchors, log, reader, reads_second):
    names = tuple(map(reader, anchors))
    require(tuple(sorted(names)) == DOMAIN, "alignment")
    own, other = [], []
    for obs in log:
        x = names.index(reader(obs))
        choices = nearest(anchors, obs)
        require(x in choices and len(choices) <= 2, "assignment")
        own.append(x)
        other.append(choices[-1] if x == choices[0] else choices[0])
    rows = halves(tuple(own)), halves(tuple(other))
    return rows[::-1] if reads_second else rows


def gram(anchors, log, trial, other):
    points = anchors + log
    labels = tuple(zip(DOMAIN + sum(trial, ()), DOMAIN + sum(other, ()), strict=True))
    return all(
        sensor.dot(u, v) == 16 * ((i == k) + (j == l))
        for (u, (i, j)) in zip(points, labels, strict=True)
        for (v, (k, l)) in zip(points, labels, strict=True)
    )


def assignments(choices):
    for row in product(*choices):
        if tuple(sorted(row)) != DOMAIN:
            continue
        alt = tuple(c[-1] if x == c[0] else c[0] for x, c in zip(row, choices, strict=True))
        if tuple(sorted(alt)) == DOMAIN:
            yield row, alt


def scratch(anchors, log):
    require(len(log) == 16 and len(anchors) == 8, "log length")
    choices = tuple(nearest(anchors, o) for o in log)
    require(all(len(c) <= 2 for c in choices), "tie")
    rows = [list(assignments(part)) for part in (choices[:8], choices[8:])]
    result = []
    for (a, u), (b, v) in product(*rows):
        if gram(anchors, log, (a, b), (u, v)):
            result.append((a, b))
    require(result, "no compatible sensor")
    return tuple(sorted(result))


def components(left, right):
    edges = set(zip(sum(left, ()), sum(right, ()), strict=True))
    groups = [{x} for x in DOMAIN]
    for i, j in edges:
        merged = groups[i] | groups[j]
        for x in merged:
            groups[x] = merged
    return sorted({tuple(sorted(s)) for s in groups if len(s) > 1})


def swaps(left, right):
    edges = tuple(zip(sum(left, ()), sum(right, ()), strict=True))
    return sorted(
        {
            halves(tuple(e[mask[e[0]]] for e in edges))
            for mask in product((0, 1), repeat=8)
            if all(mask[i] == mask[j] for i, j in edges)
        }
    )


def law(pair):
    a, b = pair
    if all(b[a[x]] == a[b[x]] for x in DOMAIN):
        return "commuting"
    if all(a[b[a[x]]] == b[x] for x in DOMAIN):
        return "inverting"
    return "unknown"


def narrow(pool, action, x, label):
    remaining = tuple(p for p in pool if p[action][x] == label)
    require(0 < len(remaining) < len(pool), "inconsistent or redundant repeat")
    return remaining


def recover(pool, anchors, repeat):
    steps = []
    while len(pool) > 1:
        action, x = next(
            (a, i) for a, i in product(range(2), DOMAIN) if len({p[a][i] for p in pool}) > 1
        )
        obs = repeat(action, x)
        require(obs in anchors, "repeat outside calibration")
        label = anchors.index(obs)
        pool = narrow(pool, action, x, label)
        steps.append(
            {"action": action, "x": x, "reading": obs, "label": label, "remaining": len(pool)}
        )
    return pool[0], steps


def certify(pair, truth):
    t = time.perf_counter_ns()
    data = models.pack("direct", sum(pair, ()))
    step = e0.validate(data, "direct", truth)
    verify_ns = time.perf_counter_ns() - t
    return dict(direct_hex=data.hex(), verify_ns=verify_ns, **e0.exercise(step, truth))


def panel(g, phase, reverse, first, second):
    anchors, log, truths = scene(g, phase, reverse)
    t = time.perf_counter_ns()
    slots = transfer(anchors, log, first, False)
    ols_ns = time.perf_counter_ns() - t
    t = time.perf_counter_ns()
    classical = transfer(anchors, log, second, True)
    contrast_ns = time.perf_counter_ns() - t
    t = time.perf_counter_ns()
    candidates = scratch(anchors, log)
    scratch_ns = time.perf_counter_ns() - t
    require(slots == classical == truths, "slot recovery")
    groups = components(*slots)
    require(
        list(candidates) == swaps(*slots) and len(candidates) == 2 ** len(groups), "scratch check"
    )
    require(set(map(law, truths)) == {"commuting", "inverting"}, "edit")
    require(truths[0][0] == truths[1][0] and truths[0][1] != truths[1][1], "scope")
    library = [p for p in candidates if law(p) == "commuting"]
    records = []
    for index, truth in enumerate(truths):

        def repeat(action, x, world=truth):
            y = g[world[action][x]]
            return view(y, y)

        traces = {}
        for name, pool, expected in (
            ("transfer", slots, 1),
            ("contrast", classical, 1),
            ("scratch", candidates, len(groups)),
        ):
            t = time.perf_counter_ns()
            answer, steps = recover(pool, anchors, repeat)
            recover_ns = time.perf_counter_ns() - t
            require(answer == truth and len(steps) == expected, "recovery")
            traces[name] = {"steps": steps, "calls": 16 + len(steps), "recover_ns": recover_ns}
        require(traces["transfer"]["steps"] == traces["contrast"]["steps"], "control")
        a, b = truth
        records.append(
            {
                "swapped": bool(index),
                "law": law(truth),
                "stale_correct": slots[0] == truth,
                "stale_hits": [
                    sum(x == y for x, y in zip(row, ref, strict=True))
                    for row, ref in zip(slots[0], truth, strict=True)
                ],
                "library_status": (
                    "abstain"
                    if len(library) != 1
                    else "correct"
                    if library[0] == truth
                    else "wrong"
                ),
                "ab": [b[a[x]] for x in DOMAIN],
                "ba": [a[b[x]] for x in DOMAIN],
                "traces": traces,
                "certificate": certify(answer, truth),
            }
        )
    return {
        "gauge": g,
        "phase": phase,
        "reverse": reverse,
        "evidence_sha256": e0.digest(e0.encode((anchors, log))),
        "slots": slots,
        "components": groups,
        "candidates": candidates,
        "library": library,
        "records": records,
        "ols_ns": ols_ns,
        "contrast_ns": contrast_ns,
        "scratch_ns": scratch_ns,
    }


def edit_check(before, after):
    """Replace B at fixed channel orientation and compare the two certified exports."""
    require(before["phase"] == after["phase"] and before["gauge"] == after["gauge"], "layout")
    edits = []
    for r, s in zip(before["records"], after["records"], strict=True):
        require(r["swapped"] == s["swapped"] and r["law"] != s["law"], "orientation")
        old, new = (
            ck.mathematical(bytes.fromhex(t["certificate"]["direct_hex"]), "direct") for t in (r, s)
        )
        changed = [i for i in DOMAIN if old[1][i] != new[1][i]]
        require(
            old[0] == new[0] and changed and r["ab"] != s["ab"] and r["ba"] != s["ba"],
            "edit fidelity",
        )
        edits.append({"swapped": r["swapped"], "changed_b": changed})
    return edits


def analyze(report, checkpoint, smoke):
    samples = source()
    first, second, info = calibrate(samples)
    for i, j in product(DOMAIN, repeat=2):
        require((first(view(i, j)), second(view(i, j))) == (i, j), "source grid")
    report.update(
        source=info,
        source_sha256=e0.digest(e0.encode(samples)),
        prefix_counts={"0": 40320**2, "4": 24 * 40320},
    )
    for g in (DOMAIN,) if smoke else e0.GAUGES:
        for phase, reverse in product(range(4), range(2)):
            report["panels"].append(panel(g, phase, bool(reverse), first, second))
            if reverse:
                before, after = report["panels"][-2:]
                after["edits"] = edit_check(before, after)
        checkpoint()
    rows = [r for p in report["panels"] for r in p["records"]]
    report["checks"] = {
        "worlds": len(rows),
        "stable_guesses": sum(r["stale_correct"] for r in rows),
        "library_wrong": sum(r["library_status"] == "wrong" for r in rows),
        "words": sum(r["certificate"]["words"] for r in rows),
    }
    report["summary"] = {}
    for name in ("transfer", "contrast", "scratch"):
        calls = [r["traces"][name]["calls"] for r in rows]
        report["summary"][name] = {
            "total": sum(calls),
            "solved": {str(k): sum(n <= k for n in calls) for k in (0, 4, 16, 17, 18, 19, 20, 64)},
            "target_resets": 8 * len(rows),
            "source_resets": 0 if name == "scratch" else 16,
        }


def run():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--open", action="store_true")
    args = parser.parse_args()
    sources = [Path(m.__file__) for m in (models, ck, e0, sensor)] + [Path(__file__)]
    report = {
        "study": "as3-reader",
        "mode": "smoke" if args.smoke else "open",
        "python": sys.version.split()[0],
        "pins": {p.name: e0.digest(p.read_bytes()) for p in sources},
        "limit_s": LIMIT,
        "memory_limit": MEMORY,
        "source_resets": 16,
        "target_resets": 8,
        "passive_transition_calls": 16,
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
