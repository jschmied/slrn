"""AS-4 finite prior census. Exhaustive shared five-source masks, no training."""

import argparse
import os
import resource
import signal
import sys
import time
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import reset_as4 as e0
from . import reset_generator_check as ck
from . import reset_generators as models
from .reset_generators import DOMAIN, require

LIMIT = 720
MEMORY = 4 * 1024**3
MASKS = tuple(combinations(DOMAIN, 5))
CYCLES = {(1,) * 8, (2,) * 4, (4, 4), (1, 1, 1, 1, 2, 2)}


def matchings(states):
    if not states:
        yield ()
        return
    for j in range(1, len(states)):
        for tail in matchings(states[1:j] + states[j + 1 :]):
            yield ((states[0], states[j]),) + tail


BLOCKS = tuple(matchings(DOMAIN))


@lru_cache(maxsize=40320)
def compatible(row):
    """Bit i means the move is an even signed translation in pairing i."""
    if not models.even(row):
        return 0
    bits = 0
    for i, blocks in enumerate(BLOCKS):
        # The four sorted blocks have addresses 0..3. A translation is XOR.
        image = tuple(sorted((row[blocks[0][0]], row[blocks[0][1]])))
        if image not in blocks:
            continue
        delta = blocks.index(image)
        if all(
            tuple(sorted((row[x], row[y]))) == blocks[k ^ delta]
            for k, (x, y) in enumerate(blocks[1:], 1)
        ):
            bits |= 1 << i
    return bits


def canonical(pair):
    """Canonical colored graph code by rooted traversal within each orbit."""
    pending = set(DOMAIN)
    parts = []
    while pending:
        codes = []
        root = min(pending)
        component = {root}
        for start in sorted(pending):
            if start not in component:
                continue
            order = [start]
            code = []
            for x in order:
                for row in pair:
                    y = row[x]
                    if y not in order:
                        order.append(y)
                    code.append(order.index(y))
            if start == root:
                component = set(order)
            codes.append(tuple(code))
        pending -= component
        parts.append(min(codes))
    return tuple(sorted(parts))


def catalog():
    """Enumerate in model coordinates, cross-check with Hamilton graph search."""
    require(len(set(BLOCKS)) == 105, "pairings")
    tables = {}
    for prior in ("left", "relation", "both"):
        moves = [op for _, op in models.templates(prior)]
        pairs = moves if prior == "relation" else product(moves, repeat=2)
        table = {}
        for pair in pairs:
            table.setdefault(canonical(pair), pair)
        refs = [p for bucket in ck.classes(prior).values() for p in bucket]
        require(len(table) == len(refs) and table.keys() == set(map(canonical, refs)), "orbits")
        tables[prior] = table
    return tables


def observe(pair, mask):
    return tuple(tuple(row[x] for x in mask) for row in pair)


def universe(mask, rows):
    """Only public labels and observed transitions enter the completion search."""
    require(mask in MASKS and len(rows) == 2, "mask")
    options = []
    for row in rows:
        require(len(row) == len(set(row)) == 5 and set(row) <= set(DOMAIN), "log")
        fixed = dict(zip(mask, row, strict=True))
        missing = [x for x in DOMAIN if x not in fixed]
        group = []
        for tail in permutations(sorted(set(DOMAIN) - set(row))):
            values = fixed | dict(zip(missing, tail, strict=True))
            group.append(tuple(values[x] for x in DOMAIN))
        options.append(group)
    return tuple(product(*options))


def fit(mask, rows, tables):
    space = universe(mask, rows)
    sets = dict.fromkeys(
        ("direct", "even", "cycles", "fingerprint", "left", "relation", "both", "blocks"), 0
    )
    for k, pair in enumerate(space):
        bit = 1 << k
        sets["direct"] |= bit
        if ck.accepted(pair, "even"):
            sets["even"] |= bit
        fp = ck.fingerprint(pair)
        if all(shape in CYCLES for shape in fp):
            sets["cycles"] |= bit
        if fp in ck.classes("both"):
            sets["fingerprint"] |= bit
        # The graph verifier searches for a common relabeling, independently
        # of the pairing test and the fitter's canonical traversal.
        key = canonical(pair)
        for prior in ("left", "relation", "both"):
            member = key in tables[prior]
            require(member == ck.accepted(pair, prior), "graph membership")
            if member:
                sets[prior] |= bit
        if compatible(pair[0]) & compatible(pair[1]):
            sets["blocks"] |= bit
    sets["union"] = sets["left"] | sets["relation"]
    require(sets["direct"] == (1 << 36) - 1 and sets["even"].bit_count() == 9, "counts")
    require(sets["blocks"] == sets["both"], "signed pairing")
    for a, b in (("both", "fingerprint"), ("fingerprint", "cycles"), ("cycles", "even")):
        require(sets[a] & ~sets[b] == 0, "nesting")
    return space, sets


def outcome(bits, target):
    if not bits:
        return "unsupported"
    if bits.bit_count() > 1:
        return "ambiguous"
    return "correct" if bits == 1 << target else "wrong"


def case(pair, mask, tables, replay=False):
    rows = observe(pair, mask)
    space, sets = fit(mask, rows, tables)
    target = space.index(pair)
    require(sets["both"] & (1 << target), "lost positive")
    record = {"mask": mask, "rows": rows, "target": target, "sets": sets}
    if replay:
        require(mask == DOMAIN[:5], "prefix replay")
        for prior in ("relation", "left", "both"):
            original, _ = models.fit(rows, prior)
            expected = {p for i, p in enumerate(space) if sets[prior] & (1 << i)}
            require(original.keys() == expected, "chart replay")
            for p, params in original.items():
                e0.validate(models.pack(prior, params), prior, p)
        record["replayed"] = True
    return record


def summarize(records):
    tally = {}
    contrasts = {}
    alternatives = {}
    for rec in records:
        sets, target = rec["sets"], rec["target"]
        for prior, bits in sets.items():
            totals = tally.setdefault(
                prior, dict.fromkeys(("correct", "wrong", "ambiguous", "unsupported"), 0)
            )
            totals[outcome(bits, target)] += 1
        # Alternatives are distinct truths with the very same ten calls.
        # Count only alternatives outside the two-sided family.
        for pool in ("direct", "even", "cycles", "fingerprint"):
            n = (sets[pool] & ~sets["both"]).bit_count()
            sub = alternatives.setdefault(pool, {"outside": 0, "wrong_conditional": 0})
            sub["outside"] += n
            if sets["both"].bit_count() == 1:
                sub["wrong_conditional"] += n
        for other in ("union", "cycles", "fingerprint", "blocks"):
            counts = contrasts.setdefault(
                other, dict.fromkeys(("different", "only_both", "only_other"), 0)
            )
            counts["different"] += sets["both"] != sets[other]
            win = outcome(sets["both"], target) == "correct"
            other_win = outcome(sets[other], target) == "correct"
            counts["only_both"] += win and not other_win
            counts["only_other"] += other_win and not win
    return {
        "logs": len(records),
        "outcomes": tally,
        "contrasts": contrasts,
        "alternatives": alternatives,
    }


def smoke_keys():
    fixtures = e0.worlds(DOMAIN)
    keys = {canonical(fixtures[k]) for k in ("quaternion", "two_orbits", "dihedral")}
    # Conjugation by i fixes four points and moves four.
    keys.add(canonical((DOMAIN, ck.op(2, 2))))
    return sorted(keys)


def analyze(report, checkpoint, smoke):
    compatible.cache_clear()
    ck.classes.cache_clear()
    t = time.perf_counter_ns()
    tables = catalog()
    union = tables["relation"].keys() | tables["left"].keys()
    require(union <= tables["both"].keys(), "subfamily")
    report.update(
        classes={k: len(v) for k, v in tables.items()},
        union_classes=len(union),
        pairings=len(BLOCKS),
        catalog_ns=time.perf_counter_ns() - t,
    )
    keys = smoke_keys() if smoke else sorted(tables["both"])
    masks = MASKS
    require(len(keys) == (4 if smoke else 37), "catalog size")
    for index, key in enumerate(keys):
        start = time.perf_counter_ns()
        pair = tables["both"][key]
        records = [case(pair, m, tables, replay=(m == DOMAIN[:5])) for m in masks]
        report["orbits"].append(
            {
                "index": index,
                "pair": pair,
                "components": sorted(len(code) // 2 for code in key),
                "in_union": key in union,
                "records": records,
                "summary": summarize(records),
                "elapsed_ns": time.perf_counter_ns() - start,
            }
        )
        if index % 5 == 0:
            checkpoint()
    groups = {"all": report["orbits"]}
    for name, flag in (("shared", True), ("extra", False)):
        groups[name] = [o for o in groups["all"] if o["in_union"] == flag]
    report["summary"] = {
        label: summarize([r for o in group for r in o["records"]])
        for label, group in groups.items()
    }
    require(report["summary"]["all"]["logs"] == len(keys) * len(masks), "coverage")
    require(report["summary"]["all"]["outcomes"]["both"]["wrong"] == 0, "false singleton")
    report["checks"] = {
        "prefix_replays": len(keys),
        "unrestricted_pairs": len(keys) * len(masks) * 36,
        "distinct_rows_cached": compatible.cache_info().currsize,
    }


def run():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--open", action="store_true")
    args = parser.parse_args()
    sources = [Path(m.__file__) for m in (models, ck, e0)] + [Path(__file__)]
    report = {
        "study": "as4-census",
        "mode": "smoke" if args.smoke else "open",
        "python": sys.version.split()[0],
        "pins": {p.name: e0.digest(p.read_bytes()) for p in sources},
        "limit_s": LIMIT,
        "memory_limit": MEMORY,
        "calls_per_log": 10,
        "complete": False,
        "outcome": "INCOMPLETE",
        "orbits": [],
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
