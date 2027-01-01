"""RD-J1B CPU-only runner. The formal draw is for learner randomness only."""

import argparse
import hashlib
import json
import os
import signal
import time
from pathlib import Path

if __name__ == "__main__":
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

from . import frozen_study as fs
from . import rdj1a as a
from . import rdj1b_compare as compare
from . import rdj1b_fit as fit
from . import rdj1b_net as net
from . import rdj1b_program as program
from . import rdj1b_score as score
from .frozen_study import check

FORMAL_SEED = 891847
SMOKE_SEED = 891823
LIMIT = 6 * 3600
MEMORY = 4 * 1024**3
BUDGETS = ("256", "1024")
A_PREFIX = "cf6325c932383a31"
SIDE_PREFIX = "f534d7e8bb1d414f"


def pins():
    return {
        "stage_a": a.pins(),
        "runner": fs.sha(__file__),
        "lock": fs.sha(a.ROOT / "docs/plan/rd-j1b.md"),
        "modules": {m.__name__: fs.sha(m.__file__) for m in (fit, program, net, score, compare)},
    }


def sibling(path):
    return Path(str(path) + ".sealed")


def stage_a(path, smoke):
    check(path is not None, "Stage A receipt required")
    r = json.loads(path.read_bytes())
    check(
        r["complete"] is True
        and r["study"] == "RD-J1A"
        and r["pins"] == a.pins()
        and r["ceilings_passed"]
        and r["fits"] == 192
        and r["refits"] == 48,
        "Stage A prerequisite",
    )
    if smoke:
        check(
            r["seed"] == SMOKE_SEED and r["mode"] == "smoke" and r["outcome"] == "SMOKE",
            "wrong smoke",
        )
    else:
        check(
            fs.sha(path).startswith(A_PREFIX)
            and r["sealed_sha256"].startswith(SIDE_PREFIX)
            and r["seed"] == a.FORMAL_SEED
            and r["mode"] == "formal"
            and r["outcome"] == "CONTINUE_REVIEW",
            "wrong formal receipt",
        )
    return r


def replay(seed, expected):
    cells = {
        f"{idx}/{law}": cell for idx in (0, 1) for law, cell in a.world.generate(seed, idx).items()
    }
    manifest = hashlib.sha256(
        json.dumps({k: c.audit for k, c in cells.items()}, sort_keys=True).encode()
    ).hexdigest()
    check(expected is None or manifest == expected, "Stage A split drift")
    return cells, manifest


def smoke_check(path, signature):
    check(path is not None, "smoke required")
    r = json.loads(path.read_bytes())
    check(
        r["study"] == "RD-J1B"
        and r["complete"] is True
        and r["outcome"] == "SMOKE"
        and r["mode"] == "smoke"
        and r["seed"] == SMOKE_SEED
        and r["pins"] == signature
        and r["fits"] == 1888
        and r["refits"] >= 8
        and r["peak_host_bytes"] <= MEMORY
        and max(r["cpu_s"], r["wall_s"]) < LIMIT
        and r["sealed_sha256"] == fs.sha(sibling(path)),
        "invalid smoke",
    )
    return fs.sha(path)


def packets(cell, budget, relabel):
    raw = cell.rows[: int(budget) // 4]
    rows = raw.astype(np.float32)
    if relabel:
        rows[:, :, 8:10] = rows[:, :, 8:10] @ a.world.LABEL
    return rows, a.score.scale(raw)


def count(rows):
    return sum(len(v) for d in rows.values() for v in d.values())


def screen(r, out, private, cells, smoke):
    side = sibling(out)

    def save():
        check(a.rss() <= MEMORY, "4 GiB cap")
        fs.save(side, private)
        r["sealed_sha256"] = fs.sha(side)
        fs.save(out, r)

    private["interface"] = score.interface()
    private["audit"] = {k: c.audit for k, c in cells.items()}
    private["span"] = a.world.controls.span_controls()
    save()
    # Gate every fixture before learning. No access to Stage A scores.
    for b in BUDGETS:
        data = private[b] = {"trials": {}, "refits": {}, "checks": {}, "scores": {}}
        for key, c in cells.items():
            raw = c.rows[: int(b) // 4]
            checks = data["checks"][key] = {}
            for kind in ("exact", "inverse", "random_frame"):
                oracle = a.world.ceiling(c, raw.reshape(-1, 18), kind)
                checks[kind] = a.score.evaluate(c, oracle, a.score.scale(raw))["pass"]
                check(checks[kind], "ceiling failed")
    save()
    for b in BUDGETS:
        data = private[b]
        for key, c in cells.items():
            rows, unit = packets(c, b, False)

            def validate(api, cell=c, scale=unit):
                return score.validation(cell, scale, api)

            data["trials"][key] = fit.grid(rows, r["seed"], smoke, validate)
            r["fits"] += count({key: data["trials"][key]})
            save()
        selected, requests = fit.choose(data["trials"])
        data.update(selected=selected, requests=requests)
        for key, c in cells.items():
            rows, _ = packets(c, b, True)
            data["refits"][key] = fit.grid(rows, r["seed"], smoke, None, requests)
            r["refits"] += count({key: data["refits"][key]})
            save()
        check(count(data["refits"]) == 4 * sum(map(len, requests.values())), "refit grid")
        if smoke:
            check({net.PRIMARY, net.REFERENCE, net.GENERIC} <= selected.keys(), "smoke selection")
            for table in ("trials", "refits"):
                for d in data[table].values():
                    check(
                        all(
                            row["status"] in ("ok", "ByteBudget")
                            for v in d.values()
                            for row in v.values()
                        ),
                        "smoke numerical or time failure",
                    )
    check(r["fits"] == 1888, "incomplete grid")
    r["frozen_sha256"] = fs.sha(side)
    fs.save(out, r)
    for b in BUDGETS:
        data = private[b]
        for key, c in cells.items():
            _, unit = packets(c, b, False)
            results = data["scores"][key] = {}
            for name, indices in data["requests"].items():
                for i in indices:
                    result = results[f"{name}/{i}"] = {}
                    for table in ("trials", "refits"):
                        row = data[table][key][name][str(i)]
                        if row["status"] == "ok":
                            result[table] = score.assess(c, unit, row, table == "refits")
                        else:
                            result[table] = {"pass": False, "status": row["status"]}
            save()


def new_output(path):
    check(
        path.parent.is_dir()
        and not any(p.exists() or p.is_symlink() for p in (path, sibling(path))),
        "new output pair required",
    )


def run(out, smoke=False, exposure_log=None, smoke_report=None, stage_a_report=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    signature = pins()
    sizes = net.plan()
    check(all(v["matched"] for v in sizes.values()), "unmatched parameter count")
    if smoke:
        check(
            exposure_log is None and smoke_report is None and stage_a_report is None,
            "smoke arguments",
        )
        source = preflight = None
    else:
        preflight = smoke_check(smoke_report, signature)
        source = stage_a(stage_a_report, False)
    new_output(out)
    start = time.monotonic()
    cpu = time.process_time()

    def timeout(*_):
        raise TimeoutError("Stage B cap")

    timers = ((signal.SIGALRM, signal.ITIMER_REAL), (signal.SIGPROF, signal.ITIMER_PROF))
    old = {sig: signal.signal(sig, timeout) for sig, _ in timers}
    r = None
    private = {"sizes": sizes}
    try:
        for _, timer in timers:
            signal.setitimer(timer, LIMIT)
        cells, manifest = replay(
            SMOKE_SEED if smoke else source["seed"], None if smoke else source["manifest_sha256"]
        )
        r = fs.start(
            out,
            smoke,
            exposure_log,
            study="RD-J1B",
            source=__file__,
            smoke_seed=SMOKE_SEED,
            formal_seed=FORMAL_SEED,
        )
        r.update(
            pins=signature,
            manifest_sha256=manifest,
            stage_a_sha256=None if smoke else fs.sha(stage_a_report),
            preflight_sha256=preflight,
            fits=0,
            refits=0,
            limit_s=LIMIT,
        )
        sibling(out).touch(mode=0o600, exist_ok=False)
        # Pay one-time optimizer imports as benchmark overhead before the grid.
        torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], foreach=True)
        screen(r, out, private, cells, smoke)
        check(a.rss() <= MEMORY, "host budget")
        r.update(complete=True, outcome="SMOKE" if smoke else "FROZEN")
    except BaseException as exc:
        if r is not None:
            r.update(complete=False, outcome="INCOMPLETE", error=repr(exc))
            fs.save(sibling(out), private)
            r["sealed_sha256"] = fs.sha(sibling(out))
        raise
    finally:
        for sig, timer in timers:
            signal.setitimer(timer, 0)
            signal.signal(sig, old[sig])
        if r is not None:
            r.update(
                wall_s=time.monotonic() - start,
                cpu_s=time.process_time() - cpu,
                peak_host_bytes=a.rss(),
            )
            fs.save(out, r)
    return r


def verified_stage_b(path, receipt):
    records = json.loads(sibling(path).read_bytes())
    scores = {b: records[b].pop("scores") for b in BUDGETS}
    for b in BUDGETS:
        records[b]["scores"] = {}
    preimage = json.dumps(records, allow_nan=False, sort_keys=True, indent=1) + "\n"
    check(
        hashlib.sha256(preimage.encode()).hexdigest() == receipt["frozen_sha256"],
        "pre-assessment freeze drift",
    )
    for b in BUDGETS:
        records[b]["scores"] = scores[b]
    return records


def close(out, stage_a_report, stage_b_report):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    new_output(out)
    b = json.loads(stage_b_report.read_bytes())
    smoke = b["mode"] == "smoke"
    check(
        b["study"] == "RD-J1B"
        and b["complete"] is True
        and b["pins"] == pins()
        and b["fits"] == 1888
        and b["seed"] == (SMOKE_SEED if smoke else FORMAL_SEED)
        and b["outcome"] == ("SMOKE" if smoke else "FROZEN")
        and b["frozen_sha256"]
        and (smoke or b["stage_a_sha256"] == fs.sha(stage_a_report))
        and b["sealed_sha256"] == fs.sha(sibling(stage_b_report)),
        "Stage B freeze required",
    )
    first = stage_a(stage_a_report, smoke)
    check(first["manifest_sha256"] == b["manifest_sha256"], "different splits")
    cells, _ = replay(first["seed"], b["manifest_sha256"])
    records = verified_stage_b(stage_b_report, b)
    check(first["sealed_sha256"] == fs.sha(sibling(stage_a_report)), "Stage A sidecar drift")
    out.touch(mode=0o600, exist_ok=False)
    report = {
        "complete": False,
        "mode": b["mode"],
        "stage_a": fs.sha(stage_a_report),
        "stage_b": fs.sha(stage_b_report),
    }
    fs.save(out, report)
    start = time.perf_counter()
    try:
        result = compare.compare(
            cells,
            json.loads(sibling(stage_a_report).read_bytes()),
            records,
        )
        check(a.rss() <= MEMORY, "4 GiB cap")
        report.update(result, complete=True)
        if smoke:
            report["outcome"] = "SMOKE_COMPARISON"
    finally:
        report.update(wall_s=time.perf_counter() - start, peak_host_bytes=a.rss())
        fs.save(out, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--exposure-log", type=Path)
    modes.add_argument("--close", type=Path, metavar="STAGE_B_RECEIPT")
    p.add_argument("--smoke-report", type=Path)
    p.add_argument("--stage-a-report", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = vars(p.parse_args())
    receipt = args.pop("close")
    if receipt is None:
        print(run(**args)["outcome"])
    else:
        check(
            args["stage_a_report"] is not None and args["smoke_report"] is None,
            "comparison arguments",
        )
        print(close(args["out"], args["stage_a_report"], receipt)["outcome"])
