"""ORL-3 schedules. Recount consumes the identical ordered event stream."""

import gzip
import json
import math
import time
from hashlib import sha256
from statistics import median

import numpy as np

from . import orl3_data as d
from . import orl3_engines as eng
from .frozen_study import check
from .orl3_worker import family

QS = (64, 1024)
FIRST = eng.NATIVE + eng.DIRECT
LATER = eng.CPU + eng.GPU


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def calibration():
    timer = time.perf_counter_ns
    samples = []
    for _ in range(1000):
        first = timer()
        samples.append(timer() - first)
    tick = math.ceil(1e9 * time.get_clock_info("perf_counter").resolution)
    return {
        "tick_ns": tick,
        "pair_ns": max(samples),
        "floor": max(5000000, 1000 * tick, 100 * max(samples)),
    }


class Tape:
    """Append worker receipts before inspection. The reader never runs an engine."""

    def __init__(self, path, workers=None):
        self.workers = workers
        self.stream = gzip.open(path, "xt" if workers else "rt", compresslevel=1)  # noqa: SIM115 - Tape owns this stream
        self.active_ms = 0.0
        self.last = None
        self.authorized = {}

    def close(self):
        self.stream.close()

    def event(self, key, fn):
        self.last = key
        if self.workers:
            t = time.perf_counter()
            try:
                value = fn()
            except BaseException as exc:
                self.stream.write(
                    json.dumps([key, {"error": repr(exc)}, time.perf_counter() - t]) + "\n"
                )
                raise
            elapsed = time.perf_counter() - t
            self.stream.write(json.dumps([key, value, elapsed], allow_nan=False) + "\n")
        else:
            saved, value, elapsed = json.loads(next(self.stream))
            check(saved == key, "event binding")
        check(elapsed > 0, "event clock")
        return value, elapsed

    def call(self, op, s, b, c, q, i, *args):
        if op != "controls":
            record = args[0]
            binding = d.binding(record)
            check(self.authorized[binding] == record[72:], "unbound packet")
            args = (*args, (binding, {binding: self.authorized[binding]}))
        value, t = self.event([op, s, b, c, q, i], lambda: self.workers(s, b, op, *args))
        self.active_ms += value.get("event_ms") or 0
        return value, t


def key(s, q):
    return f"{s}/{q}"


def graded(row, expected, count, floor=1):
    check(row["count"] == count and row["ns"] >= floor and row["cpu_ns"] >= 0, "clock or count")
    check(row["result"] == expected, "incorrect job")
    return row["ns"] * 1e-9 / count


def warm(tape, settings, fixture, floor, measure):
    r, a = fixture[0, 0]
    costs = {}
    for s in settings:
        for q in QS:
            expected = d.oracle(r, a[:q])[0].tobytes().hex()
            for i in (-2, -1):
                row, _ = tape.call("time", s, 0, 0, q, i, r, a[:q], 1)
                graded(row, expected, 1)
            if not measure:
                continue
            count = max(1, math.ceil(3 * floor / row["ns"]))
            for j in range(6):
                row, wall = tape.call("time", s, 0, 0, q, j, r, a[:q], count)
                graded(row, expected, count)
                if row["ns"] >= floor:
                    break
                count *= 2
            check(row["ns"] >= floor, "smoke interval unresolved")
            costs[key(s, q)] = {"count": count, "wall": wall, "ns": row["ns"]}
    return costs


def probe(tape, settings, data):
    totals = dict.fromkeys(settings, 0.0)
    for (b, c), (r, a) in data.items():
        expected, path = d.oracle(r, a)
        for s in settings:
            got, spent = tape.call("probe", s, b, c, len(a), 0, r, a)
            check(
                got["result"] == expected.tobytes().hex() and got["trace"] == path.tobytes().hex(),
                "prefix",
            )
            totals[s] += spent
    return totals


def intervention_hashes(rs, tiles, perms, aliases):
    # Reconstruct each normal control output from public bytes alone.
    base = d.probes()
    tests = [np.concatenate((base, tile)) for tile in tiles]

    def expected(r, a):
        y, path = d.oracle(r, a)
        return sha256(y.tobytes() + path.tobytes()).hexdigest()

    result = []
    initial = [expected(r, a) for r, a in zip(rs, tests, strict=True)]
    for i, r in enumerate(rs):
        p, q = perms[i]
        result.extend((initial[i], expected(d.rename(r, p, q), d.remap(tiles[i], p, q))))
        result.extend(expected(label, base) for label in aliases[i])
    targets = d.rows(d.request(x, [a], rs[5][48 + 3 * x + a]) for x in range(8) for a in range(3))
    result.append(expected(rs[4], targets))
    for replacement in (rs[5], rs[4]):
        result.append(expected(replacement, targets))
        result.extend(
            expected(replacement, tests[i]) if i == 4 else h for i, h in enumerate(initial)
        )
    return result


def controls(tape, settings, data, perms, records, ambiguous):
    costs = dict.fromkeys(settings, 0.0)
    for b in sorted({b for b, c in data}):
        rs, tiles = zip(*(data[b, c] for c in range(6)), strict=True)
        tiles = [a[:64] for a in tiles]
        aliases = [[records[b, c, label] for label in d.LABELS[1:]] for c in range(6)]
        audit = intervention_hashes(rs, tiles, perms[b], aliases)
        for s in settings:
            got, t = tape.call("controls", s, b, -1, 64, 0, rs, tiles, perms[b], aliases, ambiguous)
            check(
                got["setting"] == s
                and got["audit"] == audit
                and got["archived"] == 12
                and got["distinguishing"] > 0
                and got["selector"] == s.startswith("native")
                and all(got[k] for k in ("refusals", "cell", "substitution"))
                and got["retained"] == 5
                and got["transport"] == 6
                and len(got["changes"]) == 2
                and len(got["banks"]) == 6,
                "controls",
            )
            for c, (r, a) in enumerate(zip(rs, tiles, strict=True)):
                out, path = d.oracle(r, np.concatenate((d.probes(), a)))
                check(
                    got["probe_bytes"][c] == out.tobytes().hex()
                    and got["traces"][c] == path.tobytes().hex(),
                    "probe trace",
                )
            costs[s] += t
            for c in range(6):
                r, a = data[b, c]
                x = a[(a[:, 1] == 8) & (a[:, 2] == 63)][:1]
                row, wall = tape.call("diagnostic", s, b, c, 1, 0, r, x)
                graded(row, d.oracle(r, x)[0].tobytes().hex(), 1)
                check("-cuda-" not in s or row["resident_ms"] > 0, "diagnostic")
                costs[s] += wall
    return costs


def rounds(tape, settings, data, order, counts, floor, dev):
    cells = {}
    costs = dict.fromkeys(settings, 0.0)
    sizes = dict.fromkeys(settings, 0)
    for (b, c), (r, a) in data.items():
        expected = d.oracle(r, a)[0]
        for q in QS:
            active = [s for s in settings if not (dev and q == 64 and s in eng.NATIVE[1::2])]
            for i in range(3 if dev else 7):
                rot = order[b, c][q][i] % len(active)
                seq = active[rot:] + active[:rot]
                if i % 2:
                    seq.reverse()
                for s in seq:
                    count = counts[key(s, q)]["count"]
                    row, wall = tape.call("time", s, b, c, q, i, r, a[:q], count)
                    seconds = graded(row, expected[:q].tobytes().hex(), count, floor)
                    check(("-cuda-" in s) == (row["event_ms"] is not None), "device clock")
                    costs[s] += wall
                    sizes[s] = max(
                        sizes[s],
                        row["runtime_bytes"]
                        + row["host_io"]
                        + row["host_answers"]
                        + row["device_io"]
                        + row["model_bytes"]
                        + row["graph_payload_bytes"]
                        + row["graph_key_bytes"]
                        + row["query_bytes"],
                    )
                    cells.setdefault((b, c, q, s), []).append(seconds)
            if dev and q == 64:
                for s, t in zip(eng.NATIVE[::2], eng.NATIVE[1::2], strict=True):
                    if s in settings:
                        cells[b, c, q, t] = cells[b, c, q, s]
    return cells, costs, sizes


def selection_input(settings, cells, sizes):
    return [
        [s, sizes[s], [[cells[b, c, q, s] for b in range(4) for c in range(6)] for q in QS]]
        for s in settings
    ]


def choose(entries):
    """Only receives the 24 development timings per Q and storage."""
    times = {s: [median(median(x) for x in rules) for rules in byq] for s, size, byq in entries}
    fastest = list(map(min, zip(*times.values(), strict=True)))

    def score(i):
        s, size, _ = entries[i]
        t = times[s]
        return max(a / b for a, b in zip(t, fastest, strict=True)), sum(t), size, i

    ix = min(range(len(entries)), key=score)
    return {
        "winner": entries[ix][0],
        "medians": times,
        "score": list(score(ix)),
        "inputs": digest(entries),
    }


def select(tape, settings, cells, sizes):
    inputs = selection_input(settings, cells, sizes)
    result, spent = tape.event(["select", digest(inputs)], lambda: choose(inputs))
    check(result == choose(inputs), "choice")
    return result, spent


def schedule(cells, native, fixed):
    flags = set()
    for (b, c, q, s), times in cells.items():
        if s not in eng.DIRECT:
            continue
        gaps = [
            2 * (fixed[native][b] + n) - (fixed[s][b] + t)
            for n, t in zip(cells[b, c, q, native], times, strict=True)
        ]
        if min(gaps) > 0 and median(gaps) > max(gaps) - min(gaps):
            flags.add(b)
    return sorted(flags)


def gate(series, fixed, export, loads):
    rows = []
    common = set(range(8))
    fast = set(range(8))
    archive = {}
    dominance = {}
    for j, (n, arms, cells) in enumerate(series):
        for s in (n, *arms):
            for q in QS:
                archive[f"{j}/{s}/{q}"] = (
                    export
                    + fixed[s][0]
                    + sum(loads[s][1:])
                    + sum(median(cells[b, c, q, s]) for b in range(8) for c in range(6))
                )
        for s in arms:
            diffs = []
            for b in range(8):
                for c in range(6):
                    for q in QS:
                        a = cells[b, c, q, n]
                        z = cells[b, c, q, s]
                        check(len(a) == len(z) == 7, "pairs")
                        dn, ds = median(a), median(z)
                        fn, fs = fixed[n][b], fixed[s][b]
                        cn, cs = fn + dn, fs + ds
                        diffs.append(cn - cs)
                        votes = sum(2 * (fn + x) <= fs + y for x, y in zip(a, z, strict=True))
                        speed = sum(2 * x <= y for x, y in zip(a, z, strict=True))
                        if 2 * cn > cs:
                            common.discard(b)
                        if 2 * dn > ds:
                            fast.discard(b)
                        rows.append(
                            {
                                "block": b,
                                "case": d.CASES[c],
                                "q": q,
                                "alternative": s,
                                "native": n,
                                "C": [cn, cs],
                                "D": [dn, ds],
                                "C_ratio": cs / cn,
                                "D_ratio": ds / dn,
                                "C_votes": votes,
                                "D_votes": speed,
                                "sensitive": (votes < 5 and 2 * cn <= cs)
                                or (speed < 5 and 2 * dn <= ds),
                                "gaps": [2 * (fn + x) - fs - y for x, y in zip(a, z, strict=True)],
                            }
                        )
            dominance[s] = min(diffs) >= 0 and max(diffs) > 0
    full = len(dominance) == 4
    for row in rows:
        row["C_pass"] = row["C_ratio"] >= 2
        row["D_pass"] = row["D_ratio"] >= 2
    return {
        "rows": rows,
        "common": sorted(common),
        "D_common": sorted(fast),
        "dominates": dominance,
        "archive_seconds": archive,
        "external_measured": full,
        "unmeasured": [] if full else list(LATER),
        "deployment_speed": full and len(common & fast) >= 7,
        "decision": "TRANSFER_ONLY"
        if len(common) < 7
        else "SCOPED_TRANSFER_ADVANTAGE"
        if full
        else "CONTINUE",
    }


def project(smoke, elapsed=0, native=None, deferred=True):
    costs = smoke["costs"]

    def jobs(s):
        return sum(costs[key(s, q)]["wall"] for q in QS)

    def worst(group):
        return max(map(jobs, group))

    native_set = [native] if native else eng.NATIVE
    dev = LATER if native and deferred else () if native else eng.GRID
    development = 72 * sum(jobs(s) for s in dev)
    continuation = 336 * (
        worst(native_set) * (2 if deferred else 1)
        + sum(map(jobs, eng.DIRECT))
        + worst(eng.CPU)
        + worst(eng.GPU)
    )
    probes = 24 * sum(smoke["probe"][s] for s in dev)
    ctl = smoke["controls"]
    controls = 8 * (
        max(ctl[s] for s in native_set)
        + sum(ctl[s] for s in eng.DIRECT)
        + ctl[eng.CPU[-1]]
        + ctl[eng.GPU[-1]]
    )
    components = {
        "development": development,
        "test": continuation,
        "verification": probes,
        "controls_and_diagnostics": controls,
        "loading_warmup": smoke["startup"]
        if not native
        else smoke["later_startup"]
        if deferred
        else 0,
        "tuning_io_recount": smoke["overhead"],
    }
    total = elapsed + 1.25 * sum(components.values())
    return {
        "seconds": total,
        "elapsed": elapsed,
        "components": components,
        "fits": total < 3600 and smoke["memory_ok"],
    }


def fixture(tape, records, root, development, exclude=None):
    def generate():
        data, _ = d.make_split(records, root, development, exclude)
        rows = []
        for (b, c), (r, a) in data.items():
            rng = d.rng(root, b, c, 6)
            order = [rng.integers(0, 2**32, size=7).tolist() for q in QS]
            rows.append(
                [
                    b,
                    c,
                    r.hex(),
                    a.tobytes().hex(),
                    sha256(a).hexdigest(),
                    [[x.tolist() for x in d.permutations(root, b, c, tag)] for tag in (1, 5)],
                    order,
                ]
            )
        return rows

    rows, _ = tape.event(["split", root], generate)
    tape.stream.flush()
    data, perms, order, ban = {}, {}, {}, set()
    for b, c, wire, raw, h, choices, rot in rows:
        rec = records[b, c, "base"]
        a = np.frombuffer(bytes.fromhex(raw), d.U).reshape(1024, 66)
        d.validate(a)
        check(sha256(a).hexdigest() == h and (b, c) not in data, "requests")
        (p, q), audit = [[np.asarray(x) for x in pair] for pair in choices]
        if development:
            rec = d.rename(rec, p, q)
            for batch in (a, d.remap(a, np.argsort(p), np.argsort(q))):
                ban.update(x[3 : 3 + int(x[2])].tobytes() for x in batch)
        else:
            check(not any(x[3 : 3 + int(x[2])].tobytes() in exclude for x in a), "split leakage")
        check(wire == rec.hex(), "record binding")
        data[b, c] = rec, a
        perms.setdefault(b, []).append(audit)
        order[b, c] = dict(zip(QS, rot, strict=True))
    check(
        list(data) == [(b, c) for b in range(4 if development else 8) for c in range(6)],
        "split size",
    )
    manifest = d.allow(r for r, a in data.values())
    for binding, value in manifest.items():
        check(tape.authorized.setdefault(binding, value) == value, "authorization conflict")
    return data, perms, order, ban, digest(rows)


def breakdown(data):
    result = []
    for (b, c), (r, a) in data.items():
        out, _ = d.oracle(r, a)
        for q in QS:
            for n in d.LENGTHS:
                for hit in (False, True):
                    mask = ((a[:q, 1] != 8) == hit) & (a[:q, 2] == n)
                    sub = out[:q][mask]
                    check(len(sub) == q // 8, "task mix")
                    result.append(
                        [
                            b,
                            d.CASES[c],
                            q,
                            n,
                            "HIT" if hit else "END",
                            len(sub),
                            int(sub[:, 2].sum()),
                            int((sub[:, 1] > 0).sum()),
                        ]
                    )
    return result


def develop(tape, settings, dev, order, meta):
    # No held data, diagnostics or sealed scores enter this function.
    verified = probe(tape, settings, dev)
    cells, spent, sizes = rounds(
        tape, settings, dev, order, meta["counts"], meta["clock"]["floor"], True
    )
    groups = (
        (eng.NATIVE, eng.DIRECT[:1], eng.DIRECT[1:]) if settings == FIRST else (eng.CPU, eng.GPU)
    )
    summary = {}
    for group in groups:
        if len(group) > 1:
            choice, cost = select(tape, group, cells, sizes)
            cost += sum(spent[s] for s in group)
        else:
            choice, cost = {"winner": group[0]}, 0.0
        s = choice["winner"]
        f = family(s)
        compile_cost = (
            0
            if f == "native"
            else sum(
                meta["build"][k]["seconds"]
                for k in (("cpu", "cuda") if "-cuda-" in s else ("cpu",))
            )
        )
        setup = {
            "start": meta["startup"][f],
            "build": compile_cost,
            "verification": sum(verified[k] for k in group),
            "selection": cost,
        }
        summary[s] = {"choice": choice, "setup": setup, "sizes": {k: sizes[k] for k in group}}
    return summary, cells


def prices(selected, status):
    fixed, loads = {}, {}
    for s, record in selected.items():
        cold = [0.0] * 8
        if s.startswith("native"):
            dev = s.split("-")[1]
            cold = [status["native"]["loads"][f"{dev}.{891601 + b}"] for b in range(8)]
        loads[s] = cold
        fixed[s] = [sum(record["setup"].values()) + x for x in cold]
    return fixed, loads
