"""AS-3 open streams. Pool target evidence under a persistent sensor shift."""

import argparse
import os
import resource
import signal
import sys
import time
from functools import lru_cache
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import reset_as3_reader as base
from . import reset_as4 as e0
from . import reset_as4_sensor as sensor
from . import reset_generator_check as ck
from . import reset_generators as models
from .reset_generators import DOMAIN, require

LIMIT = 720
MEMORY = 4 * 1024**3
ALL = tuple(range(256))
SPARSE = tuple(m for m in ALL if m.bit_count() <= 2)


def bit(mask, i):
    return (mask >> i) & 1


def shifted(i, j, mask):
    # Exchange the two physical columns at each affected anchor.
    u = i + 8 * bit(mask, i)
    v = j + 8 * (1 - bit(mask, j))
    return tuple((-1) ** ((u & k).bit_count()) + (-1) ** ((v & k).bit_count()) for k in range(16))


def source_readers(samples):
    t = time.perf_counter_ns()
    model = sensor.fit(samples)
    fit_ns = time.perf_counter_ns() - t
    t = time.perf_counter_ns()
    # Integrate V_(i+1)-V_i and center, giving eight times (V_i - mean V).
    path = [(0,) * 16]
    for a, b in samples:
        path.append(sensor.difference(path[-1], sensor.difference(a, b)))
    require(path.pop() == path[0], "source cycle")
    centered = tuple(
        tuple(8 * v - sum(col) for v, col in zip(row, zip(*path, strict=True), strict=True))
        for row in path
    )
    contrast_ns = time.perf_counter_ns() - t
    names = {a: i for i, (a, _) in enumerate(samples)}
    require(len(names) == 8, "source names")

    def linear(obs, anchor):
        scores = sensor.scores(model, obs)
        delta = 2 * scores[names[anchor]] - model[1]
        require(delta != 0, "linear tie")
        return int(delta < 0)

    def contrast(obs, anchor):
        value = sensor.dot(obs, centered[names[anchor]])
        require(value in (-16, 0, 96, 112), "contrast grid")
        return int(value > 0)

    return (
        linear,
        contrast,
        {"model": model, "centered": centered, "fit_ns": fit_ns, "contrast_ns": contrast_ns},
    )


def encode_rows(anchors, log, refs, reader):
    """Return each possible endpoint and its local column bit for each reading."""
    require(len(set(anchors)) == 8 and len(log) == 16, "shape")
    keys = sorted(anchors)
    rows = []
    for obs in log:
        choices = base.nearest(anchors, obs)
        require(1 <= len(choices) <= 2, "anchor match")
        if len(choices) == 1:
            require(obs == anchors[choices[0]], "diagonal")
            rows.append(choices)
            continue
        row = []
        for x in choices:
            anchor = anchors[x]
            if reader is None:
                # A nonzero dot with the first discordant exposure touching x
                # means the same local column, even on a repeated matched pair.
                ref = refs.setdefault(anchor, obs)
                overlap = sensor.dot(ref, obs)
                require(overlap in (0, 16, 32), "reference")
                side = int(overlap == 0)
            else:
                side = reader(obs, anchor)
            row.append((x, keys.index(anchor), side))
        rows.append(tuple(row))
    return rows


def candidates(rows, masks):
    by_table = {}
    for mask in masks:
        left = []
        right = []
        for row in rows:
            if len(row) == 1:
                left.append(row[0])
                right.append(row[0])
                continue
            (x, i, u), (y, j, v) = row
            first = u ^ bit(mask, i)
            if first == (v ^ bit(mask, j)):
                break
            left.append((x, y)[first])
            right.append((y, x)[first])
        else:
            if any(sorted(r) != list(DOMAIN) for r in (left[:8], left[8:], right[:8], right[8:])):
                continue
            for key in (tuple(left), tuple(right)):
                by_table.setdefault(key, set()).add(mask)
    return by_table


def choose(pool):
    """Minimize worst depth, then total calls among recursively chosen subtrees."""

    @lru_cache(None)
    def search(group):
        if len(group) == 1:
            return 0, 0, None
        options = []
        seen = set()
        for k in range(16):
            parts = {}
            for row in group:
                parts.setdefault(row[k], []).append(row)
            split = tuple(tuple(v) for v in parts.values())
            if len(split) < 2 or split in seen:
                continue
            seen.add(split)
            costs = [search(child) for child in split]
            options.append((1 + max(t[0] for t in costs), len(group) + sum(t[1] for t in costs), k))
        return min(options)

    result = search(tuple(sorted(pool)))
    search.cache_clear()
    return result


class Solver:
    def __init__(self, masks, reader=None):
        self.masks = set(masks)
        self.refs = {}
        self.reader = reader
        self.keys = None

    def solve(self, anchors, log, repeat):
        keys = sorted(anchors)
        require(self.keys is None or keys == self.keys, "anchor drift")
        self.keys = keys
        start = time.perf_counter_ns()
        before = len(self.masks)
        rows = encode_rows(anchors, log, self.refs, self.reader)
        support = candidates(rows, self.masks)
        require(support, "no compatible shift")
        pool = sorted(support)
        initial = pool
        steps = []
        while len(pool) > 1:
            depth, total, k = choose(pool)
            raw = repeat(k)
            require(raw in anchors, "repeat off grid")
            y = anchors.index(raw)
            keep = [p for p in pool if p[k] == y]
            require(0 < len(keep) < len(pool), "inconsistent repeat")
            steps.append(
                {"index": k, "label": y, "remaining": len(keep), "depth": depth, "total": total}
            )
            pool = keep
        answer = pool[0]
        self.masks = support[answer]
        return {
            "pool": initial,
            "steps": steps,
            "answer": answer,
            "before": before,
            "after": len(self.masks),
            "masks": hex(sum(1 << m for m in self.masks)),
            "refs": len(self.refs),
            "calls": 16 + len(steps),
            "solve_ns": time.perf_counter_ns() - start,
        }


def world(g, phase, rev, channel, mask):
    anchors, _, slots = base.scene(g, phase, rev)
    left, right = (sum(p, ()) for p in slots)
    log = tuple(shifted(g[i], g[j], mask) for i, j in zip(left, right, strict=True))
    truth = slots[channel]

    def repeat(k):
        x = g[sum(truth, ())[k]]
        return shifted(x, x, mask)

    return anchors, log, slots, truth, repeat


def oracle(g, slots, actual, allowed, history):
    """Scoring only. Compare a possible physical sensor directly to the true one."""
    left, right = (sum(p, ()) for p in slots)
    edges = {(g[x], g[y]) for x, y in zip(left, right, strict=True) if x != y}
    active = sum(1 << i for i in {v for e in edges for v in e})
    answers = set()
    for trial in allowed:
        diff = actual ^ trial
        # A previous certified table admits just one global channel per episode.
        if any((diff & h) not in (0, h) for h in history):
            continue
        if any(bit(diff, i) != bit(diff, j) for i, j in edges):
            continue
        for side in (0, 1):
            answers.add(
                tuple((x, y)[side ^ bit(diff, g[x])] for x, y in zip(left, right, strict=True))
            )
    return sorted(answers), active


def stale(anchors, log, repeat, linear):
    # This ablation assumes no shift. Its submissions are guesses only.
    pool = sorted(candidates(encode_rows(anchors, log, {}, linear), (0,)))
    if not pool:
        return {"status": "refused", "repeats": 0}
    require(len(pool) == 2, "stale pair")
    k = next(i for i in range(16) if pool[0][i] != pool[1][i])
    y = anchors.index(repeat(k))
    (p,) = [t for t in pool if t[k] == y]
    return {"status": "guess", "repeats": 1, "index": k, "label": y, "answer": p}


def schedule(order, gauges):
    # Vary layout between episodes. Neither the schedule nor the pairing is a prior.
    phases = ((0, 1, 2, 3), (1, 0, 3, 2))[order]
    for reverse, channel, phase in product((False, True), (0, 1), phases):
        i = 8 * int(reverse) + 4 * channel + phase
        yield gauges[i % len(gauges)], phase, reverse, channel


def stream(mask, order, gauges, linear, contrast, prior):
    solvers = {
        "pooled": Solver(ALL),
        "linear": Solver(prior, linear),
        "contrast": Solver(prior, contrast),
        "unrestricted": Solver(ALL, contrast),
    }
    history = []
    records = []
    for g, phase, rev, channel in schedule(order, gauges):
        anchors, log, slots, truth, repeat = world(g, phase, rev, channel, mask)
        traces = {"cold": Solver(ALL).solve(anchors, log, repeat)}
        for name, solver in solvers.items():
            traces[name] = solver.solve(anchors, log, repeat)
        frozen = stale(anchors, log, repeat, linear)
        # Truth enters scoring only after all solvers have stopped.
        if frozen["status"] == "guess":
            frozen["status"] = "correct" if frozen["answer"] == sum(truth, ()) else "wrong"
        target, active = oracle(g, slots, mask, ALL, history)
        limited, _ = oracle(g, slots, mask, prior, history)
        cold, _ = oracle(g, slots, mask, ALL, [])
        require(cold == [sum(p, ()) for p in base.scratch(anchors, log)], "cold Gram")
        require(set(limited) <= set(target) <= set(cold) and len(limited) >= 2, "nesting")
        for arm, result in traces.items():
            expected = (
                cold if arm == "cold" else limited if arm in ("linear", "contrast") else target
            )
            require(result["pool"] == expected and result["answer"] == sum(truth, ()), "oracle")
        require(
            traces["linear"]["steps"] == traces["contrast"]["steps"]
            and traces["linear"]["masks"] == traces["contrast"]["masks"],
            "source parity",
        )
        require(traces["pooled"]["steps"] == traces["unrestricted"]["steps"], "free shift")
        history.append(active)
        answer = base.halves(traces["pooled"]["answer"])
        records.append(
            {
                "gauge": g,
                "phase": phase,
                "reverse": rev,
                "channel": channel,
                "law": base.law(truth),
                "evidence_sha256": e0.digest(e0.encode((anchors, log))),
                "traces": traces,
                "stale": frozen,
                "certificate": base.certify(answer, truth),
            }
        )
    return {"mask": mask, "order": order, "prior": len(prior), "records": records}


def summarize(panels):
    rows = [r for p in panels for r in p["records"]]
    result = {}
    for arm in rows[0]["traces"]:
        calls = [r["traces"][arm]["calls"] for r in rows]
        source = 0 if arm in ("cold", "pooled") else 16 * len(panels)
        result[arm] = {
            "transitions": sum(calls),
            "repeats": sum(calls) - 16 * len(rows),
            "target_resets": 8 * len(rows),
            "source_resets": source,
            "unit_cost": sum(calls) + 8 * len(rows) + source,
            "solved": {str(k): sum(n <= k for n in calls) for k in (0, 4, 16, 17, 18, 19, 20, 64)},
            "by_episode": [
                sum(p["records"][i]["traces"][arm]["calls"] - 16 for p in panels) for i in range(16)
            ],
        }
    result["stale"] = {
        s: sum(r["stale"]["status"] == s for r in rows) for s in ("wrong", "correct", "refused")
    }
    return result


def analyze(report, checkpoint, smoke):
    samples = base.source()
    linear, contrast, info = source_readers(samples)
    report.update(source=info, source_sha256=e0.digest(e0.encode(samples)))
    gauges = (DOMAIN,) if smoke else e0.GAUGES
    groups = {
        "stable": (0,),
        "one": (1,) if smoke else tuple(1 << x for x in DOMAIN),
        "two": (3,) if smoke else tuple(m for m in SPARSE if m.bit_count() == 2),
        "dense": (0x33,) if smoke else (0x33, 0x5A, 0xF0),
    }
    summary = {}
    for name, masks in groups.items():
        for order in range(2):
            subset = []
            for mask in masks:
                item = stream(
                    mask, order, gauges, linear, contrast, ALL if name == "dense" else SPARSE
                )
                item["group"] = name
                subset.append(item)
                report["panels"].append(item)
            summary[f"{name}_{order}"] = summarize(subset)
            checkpoint()
    report["summary"] = summary
    rows = [r for p in report["panels"] for r in p["records"]]
    report["checks"] = {
        "streams": len(report["panels"]),
        "worlds": len(rows),
        "words": sum(r["certificate"]["words"] for r in rows),
        "stale_errors": sum(r["stale"]["status"] == "wrong" for r in rows),
    }


def run():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--open", action="store_true")
    args = parser.parse_args()
    sources = [Path(m.__file__) for m in (models, ck, e0, sensor, base)] + [Path(__file__)]
    report = {
        "study": "as3-shift",
        "mode": "smoke" if args.smoke else "open",
        "python": sys.version.split()[0],
        "pins": {p.name: e0.digest(p.read_bytes()) for p in sources},
        "limit_s": LIMIT,
        "memory_limit": MEMORY,
        "source_resets_per_stream": 16,
        "target_resets_per_episode": 8,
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
