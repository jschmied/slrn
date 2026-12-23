"""One fixed screen, followed only on success by the original paired comparison."""

import gzip
import json
from time import monotonic

import numpy as np

from ..bench import require
from ..stage0 import save, sha
from ..stage2_batched_writer import experiment as bw
from ..stage2_batched_writer.inputs import PANELS, read_batch
from ..stage2_batched_writer.measure import pair
from ..stage2_composition.experiment import fingerprint
from ..stage2_joint_readout.seals import verify
from . import screen, strict


class Evidence:
    def __init__(self, out):
        self.out = out
        self.files = {"plan.json": sha(out / "plan.json")}

    def write(self, name, data):
        path = self.out / name
        if name.endswith(".npz"):
            with path.open("xb") as f:
                np.savez_compressed(f, **data)
        elif name.endswith(".gz"):
            with gzip.open(path, "xt", compresslevel=2) as f:
                json.dump(data, f, allow_nan=False)
        else:
            save(path, data)
        self.files[name] = sha(path)


def load(out, name):
    path = out / name
    if name.endswith(".npz"):
        with np.load(path, allow_pickle=False) as t:
            return dict(t)
    if name.endswith(".gz"):
        with gzip.open(path, "rt") as f:
            return json.load(f)
    return json.loads(path.read_text())


def screen_saved(out, batch, layout, layers):
    data = {s: load(out, "screen-" + s + ".npz") for s in screen.SIZES}
    logs = {s: load(out, "screen-" + s + ".json.gz") for s in screen.SIZES}
    return screen.evaluate(data, logs, batch, layout, layers)


def check_phase(w, batch, evidence, log, deadline, layers):
    screen.validate_case(batch, w.layout)
    for arm in screen.SIZES:
        require(deadline - monotonic() > 30, "screen deadline")
        d = {}
        try:
            log.measure("screen", screen.capture, w, batch, arm, d, arm=arm)
        finally:
            evidence.write("screen-" + arm + ".npz", d)
            evidence.write("screen-" + arm + ".json.gz", w.ledger.drain())
    result = screen_saved(evidence.out, batch, w.layout, layers)
    evidence.write("screen.json", result)
    log.event(
        "screen",
        "decision",
        passed=result["passed"],
        exact_ok=result["exact_ok"],
        widths=result["widths"],
    )
    return result


def extra(rows, layout, batch, first, prior, bulk, logs, layers):
    checks = strict.check_bits(rows, batch.groups, layout, first, prior, bulk)
    return {
        "exact": checks,
        "exact_ok": not any(c["mismatches"] for c in checks.values()),
        "workload": {
            k: strict.workload(layout, batch, first, layers, v, k == "controls")
            for k, v in logs.items()
        },
    }


def comparison(w, panels, evidence, log, deadline, layers):
    prior = {}
    bulk = load(evidence.out, "screen-bulk.npz")
    for panel in PANELS:
        slowest = 0
        for j in range(16):
            batch = read_batch(panels[panel], j, w.layout)
            if j == 0:
                require(deadline - monotonic() > 30, "warm-up budget")
                (_, _, warm), slowest = log.measure("warmup", pair, w, batch, 0, panel=panel)
                evidence.write(panel + "-warmup.json", warm)
                evidence.write(panel + "-warmup.json.gz", w.ledger.drain())
            remaining = deadline - monotonic()
            log.event(
                "budget",
                "check",
                panel=panel,
                batch=j,
                reserve_s=30 + slowest,
                remaining_s=remaining,
            )
            require(remaining > 30 + slowest, "pair budget")
            stem = f"{panel}-{j}"
            (banks, outputs, timing), elapsed = log.measure(
                "pair", pair, w, batch, j, panel=panel, batch=j
            )
            slowest = max(slowest, elapsed)
            evidence.write(stem + "-time.json", timing)
            logs = {"timed": w.ledger.drain()}
            try:
                rows = bw.capture(w, batch, banks, outputs, j == 0)
            finally:
                logs["controls"] = w.ledger.drain()
                evidence.write(stem + "-tiles.json.gz", logs)
            evidence.write(stem + ".npz", rows)
            stats, checks = bw.audit(rows, batch.archive)
            detail = extra(
                rows,
                w.layout,
                batch,
                j == 0,
                prior,
                bulk if stem == "iw1-2" else None,
                logs,
                layers,
            )
            evidence.write(
                stem + ".json",
                dict(
                    timing=timing,
                    checks=checks,
                    metrics={k: bw.describe(v) for k, v in stats.items()},
                    **detail,
                ),
            )
            log.event(
                "audit",
                "done",
                panel=panel,
                batch=j,
                remaining_s=deadline - monotonic(),
                reference_ok=checks["reference_ok"],
                candidate_ok=checks["candidate_ok"],
                exact_ok=detail["exact_ok"],
            )
            del banks, outputs, rows, logs


def include_screen(exact, screen_info):
    for pair_name, check in screen_info["bits"].items():
        name = "initial/" + pair_name
        exact["rows"][name] = check["rows"]
        exact["mismatches"][name] = len(check["failed"])
        if check["failed"]:
            exact["failures"].append(["screen", name, check["failed"][0]])


def decision(numerical, exact):
    if numerical == "inconclusive":
        return {"status": numerical, "parity": False, "gate3": numerical, "gate4": "inconclusive"}
    passed = numerical == "pass" and exact
    return {
        "status": "pass" if passed else "fail",
        "parity": passed,
        "gate3": numerical,
        "gate4": "pass" if exact else "fail",
    }


def recount(out, panels, layout, layers):
    fixed = read_batch(panels["iw1"], 2, layout)
    screen.validate_case(fixed, layout)
    result = screen_saved(out, fixed, layout, layers)
    require(result == load(out, "screen.json"), "screen recount drift")
    if not result["passed"]:
        require(
            not list(out.glob("*-time.json")) and not list(out.glob("*-warmup.json")),
            "comparison after failed screen",
        )
        return {
            "screen": result,
            "status": "fail",
            "parity": False,
            "entries": 0,
            "queries": 0,
            "gate3": "not_run",
            "gate4": "not_run",
        }
    original = bw.recount(out, panels, layout)
    bulk = load(out, "screen-bulk.npz")
    checked = {}
    costs = {}
    prior = {}
    for panel in PANELS:
        for j in range(16):
            stem = f"{panel}-{j}"
            batch = read_batch(panels[panel], j, layout)
            if j == 0:
                warm = load(out, panel + "-warmup.json.gz")
                strict.workload(layout, batch, True, layers, warm)
            logs = load(out, stem + "-tiles.json.gz")
            require(set(logs) == {"timed", "controls"}, "missing tile log")
            stored = load(out, stem + ".json")
            calls = strict.schedule(layout, batch, False, False)
            for name, group in zip(("candidate", "bank", "write", "replace"), calls, strict=True):
                expected = strict.shapes(layout, group)
                record = stored["timing"][name]
                require(
                    record["calls"] == list(expected.values())
                    and record["payload_bytes"] == record["entries"] * 512,
                    "latency layout or storage",
                )
            detail = extra(
                load(out, stem + ".npz"),
                layout,
                batch,
                j == 0,
                prior,
                bulk if stem == "iw1-2" else None,
                logs,
                layers,
            )
            require(all(stored[k] == v for k, v in detail.items()), "strict recount drift")
            checked[stem] = detail["exact"]
            costs[stem] = detail["workload"]
    exact = strict.summarize(checked)
    include_screen(exact, result)
    original.update(decision(original["status"], not exact["failures"]))
    return dict(**original, screen=result, exact=exact, workload=costs)


def run(w, panels, probes, out, log, deadline, staging, state, layers):
    evidence = Evidence(out)
    initial = fingerprint(w.model, {"head": w.head}, probes)
    evidence.write("initial.json", {"state_sha256": initial[1], "staging": staging})
    require(initial[1] == state, "initial state drift")
    batch = read_batch(panels["iw1"], 2, w.layout)
    result = check_phase(w, batch, evidence, log, deadline, layers)
    if result["passed"]:
        comparison(w, panels, evidence, log, deadline, layers)
    final = fingerprint(w.model, {"head": w.head}, probes)
    evidence.write("final.json", {"state_sha256": final[1], "unchanged": initial == final})
    require(initial == final, "frozen state drift")
    verify(out, evidence.files)
    report, _ = log.measure("recount", recount, out, panels, w.layout, layers)
    verify(out, evidence.files)
    return dict(
        **report,
        files=evidence.files,
        state_sha256=final[1],
        updates=0,
        teacher_calls=0,
        predictions=0,
        bw1_status="fail",
        decision="stop_for_review",
    )
