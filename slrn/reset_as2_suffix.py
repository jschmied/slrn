"""AS-2 separating words for AS-4 ambiguous sensors. No action family prior."""

import argparse
import os
import resource
import signal
import sys
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import reset_as4 as e0
from . import reset_as4_alias as alias
from . import reset_as4_census as census
from . import reset_as4_sensor as sensor
from . import reset_generator_check as ck
from . import reset_generators as models
from . import reset_probe_policy as policy
from .reset_generators import DOMAIN, require

LIMIT = 720
MEMORY = 4 * 1024**3


def design(labels, rows):
    """Use only the calibration partition and two passive sequences of classes."""
    full = []
    for row in rows:
        rest = list(labels)
        for v in row:
            require(v in rest, "inconsistent passive evidence")
            rest.remove(v)
        require(len(rest) == 1, "passive length")
        full.append(row + (rest[0],))
    pairs = sorted(b for b in set(labels) if len(b) == 2)
    require(
        len(full) == 2 and all(x in b and len(b) <= 2 for x, b in enumerate(labels)),
        "passive schema",
    )
    suffix = {}
    for _ in pairs:
        layer = {}
        for pair in pairs:
            if pair in suffix:
                continue
            x, y = pair
            for a, row in enumerate(full):
                if row[x] != row[y]:
                    layer[pair] = (a,)
                    break
                if row[x] in suffix:
                    layer[pair] = (a,) + suffix[row[x]]
                    break
        if not layer:
            break
        suffix.update(layer)
    probes = []
    for pair in sorted(suffix, key=lambda b: (len(suffix[b]), b)):
        for a, row in enumerate(full):
            probes.append((row.index(pair), (a,) + suffix[pair]))
    return probes


def read(model, classes, truth, probe):
    """Environment. No intermediate state, exposure or destination returned."""
    x, word = probe
    y = x
    for a in word:
        y = truth[a][y]
    signal = sensor.observe(classes, y, 11 + len(word) + x, -10 - word[-1])
    return sensor.winners(sensor.scores(model, signal))


def answer(pair, labels, probe):
    x, word = probe
    for a in word:
        x = pair[a][x]
    return labels[x]


def recover(space, labels, probes, values):
    survivors = list(range(len(space)))
    for probe, value in zip(probes, values, strict=True):
        survivors = [i for i in survivors if answer(space[i], labels, probe) == value]
    return survivors


def refinement(truth, classes):
    """Independently split state colors by the two true successors until stable."""
    colors = classes
    depths = []
    for i in range(1, 6):
        keys = [(colors[x], colors[truth[0][x]], colors[truth[1][x]]) for x in DOMAIN]
        new = tuple(keys.index(key) for key in keys)
        if new == colors:
            return colors, depths
        depths.extend([i] * (len(set(new)) - len(set(colors))))
        colors = new
    raise ValueError("refinement depth")


def verify(space, truth, classes, labels, probes, values, survivors):
    colors, depths = refinement(truth, classes)
    require([len(word) - 1 for _, word in probes] == sorted(depths * 2), "suffix depth")
    require(
        all(answer(truth, labels, q) == v for q, v in zip(probes, values, strict=True)),
        "active reading",
    )
    # Two rules agree on all words from every named reset exactly when
    # their outgoing edges land in the same stable classes of the truth.
    expected = [
        i
        for i, pair in enumerate(space)
        if all(
            colors[u] == colors[v]
            for r, t in zip(pair, truth, strict=True)
            for u, v in zip(r, t, strict=True)
        )
    ]
    require(survivors == expected and truth in [space[i] for i in survivors], "stable quotient")
    groups = defaultdict(int)
    for i, pair in enumerate(space):
        signature = tuple(answer(pair, labels, q) for q in probes)
        groups[signature] |= 1 << i
    require(
        len(groups) == 1 << len(probes)
        and all(b.bit_count() == len(expected) for b in groups.values()),
        "balanced transcript",
    )
    by_colors = defaultdict(int)
    for i, pair in enumerate(space):
        signature = tuple(colors[x] for row in pair for x in row)
        by_colors[signature] |= 1 << i
    require(set(by_colors.values()) == set(groups.values()), "all quotient classes")
    return list(groups.values())


def study(model, classes, labels, truth, library):
    observations = sensor.evidence(classes, truth)
    t = time.perf_counter_ns()
    rows = alias.decode(model, observations)
    space = list(product(*map(alias.assignments, rows)))
    probes = design(labels, rows)
    plan_ns = time.perf_counter_ns() - t
    t = time.perf_counter_ns()
    values = [read(model, classes, truth, q) for q in probes]
    survivors = recover(space, labels, probes, values)
    acquire_ns = time.perf_counter_ns() - t
    t = time.perf_counter_ns()
    k = 8 - len(set(classes))
    require(len(space) == 4**k, "direct space")
    eq = verify(space, truth, classes, labels, probes, values, survivors)
    target = space.index(truth)
    row = {
        "input_sha256": e0.digest(e0.encode(observations)),
        "target": target,
        "probes": probes,
        "values": values,
        "survivors": survivors,
        "plan_ns": plan_ns,
        "acquire_ns": acquire_ns,
    }
    # The old structured result is scored only after unrestricted acquisition.
    prior = [i for i, p in enumerate(space) if bytes(p[0] + p[1]) in library]
    row["prior"] = prior
    if len(survivors) == 1:
        a, b = space[survivors[0]]
        blob = models.pack("direct", a + b)
        e0.validate(blob, "direct", truth)
        row["direct_hex"] = blob.hex()
    else:
        other = next(i for i in survivors if i != target)
        row["witness"] = other
    if k:
        x, y = min(b for b in labels if len(b) == 2)
        twin = truth[0], tuple(y if z == x else x if z == y else z for z in truth[1])
        require(sensor.evidence(classes, twin) == observations, "passive twin")
        twin_values = [read(model, classes, twin, q) for q in probes]
        twin_set = recover(space, labels, probes, twin_values)
        twin_id = space.index(twin)
        require(twin_id in twin_set and len(twin_set) == len(survivors), "twin posterior")
        require((twin_id in survivors) == (values == twin_values), "twin split")
        row.update(twin=twin_id, twin_values=twin_values)
    row["verify_ns"] = time.perf_counter_ns() - t
    if k == 2:
        t = time.perf_counter_ns()
        row["policy"] = policy.solve(space, labels, eq)
        require(row["policy"]["fixed"] <= 16 * len(probes), "fixed ceiling")
        row["policy_ns"] = time.perf_counter_ns() - t
    return row


def summarize(rows):
    counts = Counter()
    for r in rows:
        counts["logs"] += 1
        counts["certified"] += len(r["survivors"]) == 1
        counts["refused"] += len(r["survivors"]) > 1
        counts["probes"] += len(r["probes"])
        counts["steps"] += sum(len(w) for x, w in r["probes"])
        counts["passive_candidates"] += len(r["survivors"]) * 2 ** len(r["probes"])
        counts["survivors"] += len(r["survivors"])
        prior = r["prior"]
        if len(prior) == 1:
            counts["prior_unique"] += 1
            counts["confirmed"] += prior == r["survivors"]
            counts["disproved"] += prior[0] not in r["survivors"]
            counts["still_conditional"] += prior[0] in r["survivors"] and len(r["survivors"]) > 1
        else:
            counts["newly_unique"] += len(r["survivors"]) == 1
        if "twin" in r:
            counts["twins"] += 1
            counts["twin_split"] += r["values"] != r["twin_values"]
            counts["twin_certified"] += len(r["survivors"]) == 1
        if "policy" in r:
            counts["policy_population"] += 16
            counts["suffix_calls"] += 16 * len(r["probes"])
            for name in ("adaptive", "greedy", "fixed"):
                counts[name + "_calls"] += r["policy"][name]
        for cap in range(1, 6):
            counts[f"certified_depth_{cap}"] += len(r["survivors"]) == 1 and all(
                len(w) <= cap for x, w in r["probes"]
            )
    return dict(counts)


def analyze(report, checkpoint, smoke):
    ck.classes.cache_clear()
    t = time.perf_counter_ns()
    library, union = alias.reference()
    table = census.catalog()["both"]
    keys = census.smoke_keys() if smoke else sorted(table)
    worlds = [table[key] for key in keys] + [alias.OUTSIDE]
    groups = ["shared" if bytes(a + b) in union else "extra" for a, b in worlds[:-1]] + ["outside"]
    report.update(worlds=worlds, groups=groups, library_ns=time.perf_counter_ns() - t)
    for k, classes in alias.partitions(smoke):
        t = time.perf_counter_ns()
        anchors = sensor.calibration(classes)
        model = sensor.fit(anchors)
        labels = tuple(sensor.winners(sensor.scores(model, x)) for x, _ in anchors)
        require(
            tuple(min(b) for b in labels) == classes and len(set(labels)) == 8 - k, "calibration"
        )
        panel = {
            "folds": k,
            "classes": classes,
            "fit_ns": time.perf_counter_ns() - t,
            "records": [study(model, classes, labels, p, library) for p in worlds],
        }
        report["panels"].append(panel)
        if len(report["panels"]) % 100 == 1:
            checkpoint()
    summary = {}
    for k, n in enumerate(alias.COUNTS):
        panels = [p for p in report["panels"] if p["folds"] == k]
        require(len(panels) == (1 if smoke else n), "coverage")
        for group in ("shared", "extra", "outside"):
            rows = [
                r for p in panels for r, g in zip(p["records"], groups, strict=True) if g == group
            ]
            summary[f"{k}_{group}"] = summarize(rows)
    report["summary"] = summary
    report["checks"] = {
        key: sum(s.get(key, 0) for s in summary.values())
        for key in ("logs", "passive_candidates", "twins", "policy_population")
    }


def run():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--open", action="store_true")
    args = parser.parse_args()
    sources = [Path(m.__file__) for m in (models, ck, e0, census, sensor, alias, policy)] + [
        Path(__file__)
    ]
    report = {
        "study": "as2-suffix",
        "mode": "smoke" if args.smoke else "open",
        "python": sys.version.split()[0],
        "pins": {p.name: e0.digest(p.read_bytes()) for p in sources},
        "limit_s": LIMIT,
        "memory_limit": MEMORY,
        "calibration_resets": 16,
        "passive_transition_calls": 14,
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
