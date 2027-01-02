"""Interleaved engineering screen, saved tape and independent decision recount."""

import gzip
import json
import time
from collections import defaultdict
from hashlib import sha256
from statistics import median

import torch

from . import g3_paths as paths
from . import g3_proxy as proxy
from . import g3_world as w
from .frozen_study import check

ROUNDS = 7
ORDER = (*paths.METHODS, "oracle")
HORIZON = 1024


def schedule(key):
    return [w.stream(key, 9, 0, r).permutation(ORDER).tolist() for r in range(ROUNDS)]


def cases(root, smoke):
    for block in range(1 if smoke else 4):
        for family in range(2):
            for n, k in w.SIZES:
                key = root, block, family, n, k
                obj = {}
                raw, t = w.generate(key, obj)
                obj.update(
                    key=key[1:],
                    public=json.loads(raw),
                    truth=t,
                    public_sha=sha256(raw).hexdigest(),
                    bound_steps=w.audit_world(raw, t, family),
                    schedule=schedule(key),
                    policy_seeds=[
                        int(w.stream(key, 7, a).bit_generator.random_raw()) for a in range(k - 1)
                    ],
                )
                yield obj


def audit_cases(worlds, smoke):
    expected = [
        (b, f, n, k) for b in range(1 if smoke else 4) for f in range(2) for n, k in w.SIZES
    ]
    check([tuple(z["key"]) for z in worlds] == expected, "coverage")
    check(len({z["public_sha"] for z in worlds}) == len(worlds), "reused fixture")
    for item in worlds:
        _, fam, n, k = item["key"]
        raw = w.wire(item["public"])
        check(
            sha256(raw).hexdigest() == item["public_sha"]
            and len(item["public"]["access"]) == n // 2
            and len(item["public"]["edges"]) == k - 1
            and w.audit_world(raw, item["truth"], fam) == item["bound_steps"],
            "manifest",
        )
        check(
            len(item["schedule"]) == ROUNDS
            and all(sorted(z) == sorted(ORDER) for z in item["schedule"]),
            "schedule",
        )
        check(len(item["policy_seeds"]) == k - 1 and item["menu_ns"] > 0, "timing")
    check(
        set(w.Packet.__slots__) == {"r", "inv", "m", "k", "rows", "menu", "index"}, "private field"
    )


def taint(worlds, model):
    # A hidden counterfactual changes a paid answer but cannot change the
    # initial graph, the untrained scoring pass, or any wire field.
    for obj in worlds:
        pub = w.wire(obj["public"])
        p = w.Packet(pub)
        t = obj["truth"]
        alt = paths.rival(list(map(set, p.rows[0])), t[0])
        check(alt is not None, "missing rival")
        second = [alt, *t[1:]]
        check(
            w.valid(p, second)
            and any(w.response(p, t, q) != w.response(p, second, q) for q in p.menu),
            "taint witness",
        )
        changed = {**obj, "truth": second}
        other = w.Packet(w.wire(changed["public"]))
        with torch.no_grad():
            a = model(proxy.graph(p))
            b = model(proxy.graph(other))
            check(
                all(torch.equal(x, y) for x, y in zip(a, b, strict=True)),
                "private target affected graph",
            )
    return {"public_only": True, "worlds": len(worlds)}


def paid(p, t):
    log = []

    def ask(a, x, y):
        check(len(log) < 3 * p.m * (p.k - 1), "budget")
        q = p.inv[x], 0, a + 1, y
        i = p.index[q]
        reply = w.response(p, t, q)
        log.append([i, reply])
        return reply

    return log, ask


def measure(raw, t, name, fn, model, seeds):
    cpu = time.process_time_ns()
    start = time.perf_counter_ns()
    p = w.Packet(raw)
    if name == "oracle":
        # Gold is deliberately injected only AFTER the untrained scoring call.
        with torch.no_grad():
            e, q = model(proxy.graph(p))
        payload = w.wire(t)
        decoded = json.loads(payload)
        check(w.valid(p, decoded), "oracle replay")
        end = time.perf_counter_ns()
        used = time.process_time_ns() - cpu
        check(torch.isfinite(e).all() and torch.isfinite(q).all(), "score finite")
        score = sha256(e.numpy().tobytes() + q.numpy().tobytes()).hexdigest()
        # Price the mandatory uniqueness test separately, never inside proxy time.
        stamp = time.perf_counter_ns()
        check(w.proof(p, decoded, []) is None, "zero-observation acceptance")
        audit = time.perf_counter_ns() - stamp
        return {
            "method": name,
            "wall": end - start,
            "cpu": used,
            "score": score,
            "proof_ns": audit,
            "serialized": len(payload),
            "log": [],
            "table": decoded,
            "accepted": False,
        }
    log, ask = paid(p, t)
    table, stats = paths.recover(p, name, ask, fn, seeds)
    stamp = time.perf_counter_ns()
    order = w.proof(p, table, log)
    check(order is not None, "uncertified")
    certificate = w.wire([table, order])
    candidate, orders = json.loads(certificate)
    w.verify(p, candidate, log, orders)
    end = time.perf_counter_ns()
    used = time.process_time_ns() - cpu
    check(candidate == t, "false certification")
    return {
        "method": name,
        "wall": end - start,
        "cpu": used,
        "proof_ns": end - stamp,
        "log": log,
        "serialized": len(certificate),
        "table": candidate,
        "order": orders,
        "stats": stats,
        "accepted": True,
    }


def write_tape(path, worlds, fn, model, guard, report):
    with gzip.open(path, "wt", compresslevel=1) as sink:
        for i, item in enumerate(worlds):
            raw = w.wire(item["public"])
            schedule = item["schedule"] if model is not None else [paths.METHODS]
            for r, methods in enumerate(schedule):
                for name in methods:
                    report["last"] = [i, r, name]
                    row = measure(raw, item["truth"], name, fn, model, item["policy_seeds"])
                    guard()
                    row.update(world=i, round=r, peak_bytes=report["peak_bytes"])
                    sink.write(w.wire(row).decode() + "\n")
    report["last"] = None


def dry_batch(worlds):
    # One example from each of the 12 cells, then a size-balanced rotation.
    batch = []
    for j in range(16):
        item = worlds[j % len(worlds)]
        p = w.Packet(w.wire(item["public"]))
        log, ask = paid(p, item["truth"])
        paths.recover(p, "direct", ask, None, item["policy_seeds"])
        batch.append((p, item["truth"], log))
    return batch


def independent(p, t, row):
    check(
        row["wall"] > 0
        and row["cpu"] > 0
        and row["proof_ns"] >= 0
        and row["peak_bytes"] <= 4 << 30,
        "clock or cap",
    )
    check(row["table"] == t and w.valid(p, t), "world")
    if row["method"] == "oracle":
        check(
            not row["accepted"]
            and not row["log"]
            and len(row["score"]) == 64
            and len(w.wire(t)) == row["serialized"]
            and paths.rival(list(map(set, p.rows[0])), t[0]) is not None,
            "oracle isolation",
        )
        return
    log = row["log"]
    check(
        row["accepted"]
        and len(log) <= 3 * p.m * (p.k - 1)
        and len({i for i, _ in log}) == len(log),
        "repeated test or budget",
    )
    # Rebuild surviving edges directly from the wire and the paid replies.
    dom = [[set(x) for x in g] for g in p.rows]
    for i, yes in log:
        check(type(i) is int and 0 <= i < len(p.menu) and type(yes) is bool, "invalid observation")
        s, _, a, y = p.menu[i]
        x = p.r[s]
        check(yes == (t[a - 1][x] == y), "false reply")
        d = dom[a - 1][x]
        if yes:
            d.intersection_update([y])
        else:
            d.discard(y)
    for graph, answer in zip(dom, t, strict=True):
        check(
            paths.matching(graph) == answer and paths.rival(graph, answer) is None, "passive exact"
        )
    check(row["serialized"] == len(w.wire([t, row["order"]])), "proof bytes")
    w.verify(p, t, log, row["order"])


def replay(path, worlds, interleaved):
    with gzip.open(path, "rt") as source:
        for i, item in enumerate(worlds):
            p = w.Packet(w.wire(item["public"]))
            records = defaultdict(list)
            order = item["schedule"] if interleaved else [paths.METHODS]
            for r, names in enumerate(order):
                for name in names:
                    row = json.loads(next(source))
                    check((row["world"], row["round"], row["method"]) == (i, r, name), "tape order")
                    independent(p, item["truth"], row)
                    records[name].append(row)
            yield records
        check(not source.read(1), "extra rows")


def summary(records, menu):
    result = {}
    for name, rows in records.items():
        check(
            len(rows) == ROUNDS and len({w.digest(row["log"]) for row in rows}) == 1,
            "nondeterministic policy",
        )
        z = rows[0]
        if name == "oracle":
            check(len({r["score"] for r in rows}) == 1, "proposer drift")
        times = [r["wall"] for r in rows]
        result[name] = {
            "median_ns": median(times),
            "cold_ns": median(times) + menu,
            "wall_ns": times,
            "cpu_ns": median(r["cpu"] for r in rows),
            "proof_ns": median(r["proof_ns"] for r in rows),
            "queries": len(z["log"]),
            "steps": 2 * len(z["log"]),
            "serialized": z["serialized"],
            "peak_bytes": max(r["peak_bytes"] for r in rows),
            "stats": z.get("stats"),
        }
    return result


def decide(rows, dry, smoke):
    check(
        dry["optimizer_steps"] == 0
        and dry["worlds"] == 16
        and dry["prefixes"] == 64
        and dry["batches"] == 1536
        and dry["batch_ns"] > 0
        and dry["gradient_norm"] > 0,
        "dry",
    )
    fit = dry["batch_ns"] * 1536
    cells = defaultdict(list)
    for z in rows:
        block, family, n, k = z["key"]
        best = min(paths.METHODS, key=lambda a: z["methods"][a]["cold_ns"])
        cost = z["methods"][best]["cold_ns"]
        optimistic = z["methods"]["oracle"]["median_ns"]
        gain = cost - 2 * optimistic
        item = {
            "block": block,
            "fastest": best,
            "baseline_ns": cost,
            "proxy_ns": optimistic,
            "fit_per_world_ns": fit / HORIZON,
            "proxy_miss": 2 * optimistic > cost,
            "training_miss": 2 * fit >= cost * HORIZON,
            "break_even": None if gain <= 0 else (2 * fit + gain - 1) // gain,
            "same_menu_proxy_miss": 2 * z["methods"]["oracle"]["cold_ns"] > cost,
        }
        cells[f"{n}/{k}/{family}"].append(item)
    check(len(cells) == 12, "size coverage")
    table = []
    for cell, items in cells.items():
        check([x["block"] for x in items] == list(range(1 if smoke else 4)), "blocks")
        counts = {key: sum(x[key] for x in items) for key in ("proxy_miss", "training_miss")}
        table.append(
            dict(
                cell=cell,
                blocks=items,
                **counts,
                stop=cell.startswith("64/") and max(counts.values()) > 1,
            )
        )
    outcome = "STOP" if any(row["stop"] for row in table) else "PROPOSE_ONLY"
    return {
        "decision": "SMOKE" if smoke else outcome,
        "table": table,
        "fit_ns": fit,
        "horizon": HORIZON,
    }


def recount(root, worlds, dry, smoke):
    audit_cases(worlds, smoke)
    for records in replay(root / "paths.gz", worlds, False):
        check(set(records) == set(paths.METHODS), "missing comparator")
    rows = []
    for world, record in zip(worlds, replay(root / "screen.gz", worlds, True), strict=True):
        methods = summary(record, world["menu_ns"])
        rows.append({"key": world["key"], "menu_ns": world["menu_ns"], "methods": methods})
    return dict(rows=rows, **decide(rows, dry, smoke))
