"""ORL-3. Invoke with python -m slrn.orl3 in an exclusive GB10 allocation."""

import argparse
import json
import multiprocessing as mp
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

START = time.perf_counter()
ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_DYNAMIC": "FALSE",
    "OMP_WAIT_POLICY": "PASSIVE",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "NVIDIA_TF32_OVERRIDE": "0",
}
if __name__ == "__main__":
    os.environ.update(ENV)

import torch

from . import frozen_study as fs
from . import orl3_bench as bench
from . import orl3_data as d
from . import orl3_engines as eng
from .frozen_study import check
from .orl3_worker import Workers, fits_memory, peak, sample_memory


def elapsed():
    return time.perf_counter() - START


def folder(path):
    return path.parent / (path.name + ".d")


def json_file(path):
    return json.loads(path.read_text())


def source():
    return {
        f.name: fs.sha(f)
        for f in Path(__file__).parent.iterdir()
        if f.suffix == ".py" or f.name.startswith("orl3.") and f.is_file()
    }


def tools(meta):
    return {
        k: {name: item[name] for name in ("compiler", "version", "flags")}
        for k, item in meta["build"].items()
    }


def environment(cpus):
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version,power.limit", "--format=csv,noheader"],
        text=True,
    )
    return {
        "cpus": cpus,
        "gpu": info,
        "platform": platform.platform(),
        "python": sys.version,
        "torch": str(torch.__version__),
        "numpy": d.np.__version__,
        "cuda": torch.version.cuda,
        "env": ENV,
        "precision": "FP32 deterministic",
        "grid": list(eng.GRID),
    }


def packet(records, ambiguous):
    return {
        "records": [[b, c, l, r.hex()] for (b, c, l), r in sorted(records.items())],
        "ambiguous": ambiguous.hex(),
        "allowlist": {h.hex(): v.hex() for (h, g), v in d.allow(records.values()).items()},
    }


def restore(meta):
    records = {(b, c, l): bytes.fromhex(r) for b, c, l, r in meta["packet"]["records"]}
    amb = bytes.fromhex(meta["packet"]["ambiguous"])
    check(len(records) == 144 and packet(records, amb) == meta["packet"], "allowlist")
    return records, amb


def status(tape, label):
    return tape.event(["status", label], lambda: tape.workers.status())[0]


def forecast(tape, label, spec, **kwargs):
    seconds = tape.event(["elapsed", label], elapsed)[0]
    return bench.project(spec, seconds, **kwargs)


def smoke(tape, meta, records, ambiguous):
    data, perms, _, _, h = bench.fixture(tape, records, d.SMOKE, True)
    now = tape.event(["intake"], elapsed)[0]
    counts = bench.warm(tape, eng.GRID, data, meta["clock"]["floor"], True)
    warm = tape.event(["warmed"], elapsed)[0] - now
    probes = bench.probe(tape, eng.GRID, {(0, 0): data[0, 0]})
    controls = bench.controls(
        tape,
        bench.FIRST + (eng.CPU[-1], eng.GPU[-1]),
        {k: v for k, v in data.items() if k[0] == 0},
        perms,
        records,
        ambiguous,
    )
    resource = status(tape, "smoke")
    spec = {
        "costs": counts,
        "probe": probes,
        "controls": controls,
        "startup": now + warm,
        "later_startup": warm,
        "overhead": 100 + sum(probes.values()),
        "memory_ok": fits_memory(
            resource["system"]["peak_host"], resource["system"]["peak_device"]
        ),
    }
    return {"projection": bench.project(spec), "spec": spec, "fixture": h, "resource": resource}


def draw(args, root):
    name = "development" if root == d.DEV else "held"
    return fs.start(
        folder(args.out) / (name + ".json"),
        False,
        args.exposure_log,
        study="ORL-3 " + name,
        source=__file__,
        smoke_seed=d.SMOKE,
        formal_seed=root,
    )


def formal(tape, meta, records, ambiguous, args=None):
    spec = meta["spec"]
    info = {"counts": spec["costs"], **{k: meta[k] for k in ("build", "startup", "clock")}}
    floor = info["clock"]["floor"]
    fixture = bench.fixture(tape, records, d.SMOKE, True)[0]
    bench.warm(tape, bench.FIRST, fixture, floor, False)
    before = status(tape, "before development")
    check(bench.project(spec)["fits"], "smoke infeasible")
    pre = forecast(tape, "before development", {**spec, "startup": spec["later_startup"]})
    check(pre["fits"], "insufficient time before development")
    if args:
        draw(args, d.DEV)
    dev, _, order, ban, dev_h = bench.fixture(tape, records, d.DEV, True)
    winners, initial = bench.develop(tape, bench.FIRST, dev, order, info)
    native = next(iter(winners))
    fixed, loads = bench.prices(winners, before)
    flags = bench.schedule(initial, native, fixed)
    defer = len(flags) >= 2

    def external():
        bench.warm(tape, bench.LATER, fixture, floor, False)
        return bench.develop(tape, bench.LATER, dev, order, info)[0]

    if not defer:
        winners.update(external())
    mid = status(tape, "before held")
    projected = forecast(tape, "held", spec, native=native, deferred=defer)
    seal = {
        "dev": dev_h,
        "choice": dict(winners),
        "flags": flags,
        "defer": defer,
        "projection": projected,
        "policy": bench.digest(meta),
        "schedules": ["all", "direct", "direct then external"],
    }
    if args:
        fs.save(folder(args.out) / "freeze.json", seal)
    check(projected["fits"], "insufficient time before held")
    if args:
        from .orl1 import reservations

        check(
            reservations(args.exposure_log, [d.TEST])[str(d.TEST)]
            == meta["reservations"][str(d.TEST)],
            "held reservation changed",
        )
        check(
            source() == meta["source"]
            and all(
                fs.sha(folder(args.out) / (k + ".so")) == v["sha"] for k, v in meta["build"].items()
            ),
            "freeze changed",
        )
        draw(args, d.TEST)
    held, perms, orders, _, held_h = bench.fixture(tape, records, d.TEST, False, ban)

    def test(settings, second=False):
        bench.controls(tape, settings[1:] if second else settings, held, perms, records, ambiguous)
        status(tape, "controls")
        cells, _, _ = bench.rounds(tape, settings, held, orders, info["counts"], floor, False)
        return native, settings[1:], cells

    series = [test(tuple(winners))]
    fixed, loads = bench.prices(winners, before)
    gate = bench.gate(series, fixed, meta["export_seconds"], loads)
    if gate["decision"] == "CONTINUE":
        check(defer, "schedule")
        extra = external()
        if args:
            fs.save(
                folder(args.out) / "external.json",
                {"choice": extra, "binding": bench.digest(extra)},
            )
        winners.update(extra)
        series.append(test((native, *extra), True))
        fixed, loads = bench.prices(winners, before)
        gate = bench.gate(series, fixed, meta["export_seconds"], loads)
    return {
        "pre": pre,
        "freeze": seal,
        "held": held_h,
        "chosen": winners,
        "gate": gate,
        "fixed": fixed,
        "loads": loads,
        "by_task": bench.breakdown(held),
        "resources": [before, mid, status(tape, "finished")],
    }


def recount(out, raw=None):
    report = json_file(out)
    meta = report["meta"]
    check(
        meta["source"] == source() and fs.sha(d.DESIGN) == d.LOCK and meta["raw"] == d.RAW,
        "sources",
    )
    root = folder(out)
    check(
        json_file(root / "pins.json") == meta
        and {"pins.json", "events.jsonl.gz", "cpu.so", "cuda.so"} <= set(report["files"]),
        "metadata binding",
    )
    for kind in ("cpu", "cuda"):
        check(meta["build"][kind]["sha"] == report["files"][kind + ".so"], "binary binding")
    for name, h in report["files"].items():
        check(fs.sha(root / name) == h, "artifact " + name)
    records, amb = restore(meta)
    if raw:
        check(packet(*d.export(raw)) == meta["packet"], "input")
    if not report["smoke"]:
        for name, seed in (("development", d.DEV), ("held", d.TEST)):
            row = json_file(root / (name + ".json"))
            check(
                row["seed"] == seed
                and row["mode"] == "formal"
                and row["source_sha256"] == fs.sha(__file__),
                "exposure",
            )
    tape = bench.Tape(root / "events.jsonl.gz")
    try:
        result = (smoke if report["smoke"] else formal)(tape, meta, records, amb)
        check(not tape.stream.read(1) and result == report["result"], "recount")
        if not report["smoke"]:
            check(result["freeze"] == json_file(root / "freeze.json"), "freeze")
            if result["freeze"]["defer"] and result["gate"]["external_measured"]:
                extra = json_file(root / "external.json")
                check(
                    extra["binding"] == bench.digest(extra["choice"])
                    and all(result["chosen"][k] == v for k, v in extra["choice"].items()),
                    "external",
                )
        return result
    finally:
        tape.close()


def _checkpoint_probe(s1, s2, x1, supervisor):
    from . import ec4_run

    ec4_run._setup_determinism("cuda")
    pins = d.checkpoints(s1, s2, x1)
    gpu = torch.cuda.is_initialized()
    if gpu:
        torch.cuda.synchronize()
    stats = {
        "device_policy": "per EC4 cell plan",
        "rss": peak(),
        "reserved": torch.cuda.max_memory_reserved() if gpu else 0,
        "allocated": torch.cuda.max_memory_allocated() if gpu else 0,
    }
    host, device, info = sample_memory([supervisor, os.getpid()], stats["reserved"])
    stats.update(pss=host, peak_host=max(host, stats["rss"]), peak_device=device, gpu_mib=info)
    check(fits_memory(stats["peak_host"], device), "checkpoint probe cap")
    return pins, stats


def intake(args, meta, root):
    meta.update(source=source(), design=d.LOCK, raw=d.RAW, formal=d.FORMAL, stage1=d.S1)
    t = time.perf_counter()
    records, amb = d.export(args.raw)
    meta["packet"] = packet(records, amb)
    meta["export_seconds"] = time.perf_counter() - t
    meta["export_bytes"] = args.raw.stat().st_size
    meta["export_rss"] = peak()
    # Release the verifier's CUDA context before launching the timed services.
    with mp.get_context("spawn").Pool(1) as pool:
        pins, meta["checkpoint_probe"] = pool.apply(
            _checkpoint_probe, (args.stage1_root, args.core_root, args.x1_root, os.getpid())
        )
    meta["pins"] = {str(k): v for k, v in pins.items()}
    meta["parents"] = {
        f"{p.parent.name}/{p.name}": fs.sha(p)
        for directory, prefix in ((args.x1_root, "ec5-x1"), (args.core_root, "ec4-s2"))
        for seed in pins
        for name in ("plan.json", "report.json")
        for p in (directory / f"{prefix}-{seed}-B6b-A" / name,)
    }
    meta["clock"] = bench.calibration()
    meta["build"] = eng.build(root)
    if not args.smoke:
        from .orl1 import reservations

        meta["reservations"] = reservations(args.exposure_log, [d.DEV, d.TEST])
        saved = json_file(args.smoke_report)
        check(
            saved["complete"] and saved["smoke"] and saved["recounted"], "complete smoke required"
        )
        old = saved["meta"]
        check(
            all(old[k] == meta[k] for k in ("source", "environment", "parents", "pins", "packet"))
            and tools(old) == tools(meta),
            "smoke binding",
        )
        spec = recount(args.smoke_report)["spec"]
        check(
            bench.project(spec)["fits"]
            and all(z["ns"] >= meta["clock"]["floor"] for z in spec["costs"].values()),
            "smoke infeasible",
        )
        meta.update(spec=spec, smoke_sha=fs.sha(args.smoke_report))
    return records, amb, pins


def run(args):
    out = args.out
    root = folder(out)
    check(out.parent.is_dir() and not out.exists() and not root.exists(), "need fresh paths")
    root.mkdir(mode=0o700)
    out.touch(exist_ok=False)
    meta = {}
    report = {"complete": False, "smoke": args.smoke, "meta": meta, "stage": "intake"}
    fs.save(out, report)
    tape = None
    try:
        cpus = sorted(os.sched_getaffinity(0))
        check(len(cpus) == 4, "pin exactly four CPUs")
        meta["environment"] = environment(cpus)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        records, amb, pins = intake(args, meta, root)
        report["stage"] = "services"
        fs.save(out, report)
        os.environ.update(
            OMP_PROC_BIND="close", OMP_PLACES=",".join("{" + str(x) + "}" for x in cpus)
        )
        meta["binding"] = {k: os.environ[k] for k in ("OMP_PLACES", "OMP_PROC_BIND")}
        with Workers(root, args.core_root, pins) as workers:
            workers.peak_host = max(workers.peak_host, meta["checkpoint_probe"]["peak_host"])
            workers.peak_device = max(workers.peak_device, meta["checkpoint_probe"]["peak_device"])
            for s in eng.NATIVE[::2]:
                for b in range(8):
                    workers(s, b, "load")
            meta["startup"] = workers.startup
            meta["resources"] = workers.status()
            fs.save(root / "pins.json", meta)
            report["stage"] = "smoke" if args.smoke else "formal"
            fs.save(out, report)
            tape = bench.Tape(root / "events.jsonl.gz", workers)
            try:
                result = (
                    smoke(tape, meta, records, amb)
                    if args.smoke
                    else formal(tape, meta, records, amb, args)
                )
            finally:
                tape.close()
                report.update(
                    last=tape.last,
                    gpu_event_ms=tape.active_ms,
                    peak_host=workers.peak_host,
                    peak_device=workers.peak_device,
                )
        report.update(
            result=result,
            stage="audit",
            files={p.name: fs.sha(p) for p in root.iterdir() if p.is_file()},
        )
        fs.save(out, report)
        recount(out)
        report.update(recounted=True, stage="complete", complete=True)
        print(
            json.dumps(
                result["projection"]
                if args.smoke
                else {k: v for k, v in result["gate"].items() if k != "rows"},
                indent=2,
            )
        )
    except BaseException as exc:
        report.update(error=repr(exc), complete=False, decision="UNRESOLVED")
        if (
            tape
            and tape.last
            and len(tape.last) == 6
            and tape.last[1].startswith("native")
            and any(
                x in str(exc)
                for x in (
                    "incorrect job",
                    "retention",
                    "parity failure",
                    "invalid input accepted",
                    "answer or prefix",
                )
            )
        ):
            report["decision"] = "TRANSFER_FAILED"
        raise
    finally:
        report.update(wall=elapsed())
        fs.save(out, report)


def timeout(*args):
    raise TimeoutError("ORL-3 allocation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--smoke-report", type=Path)
    mode.add_argument("--recount", type=Path)
    for name in ("raw", "stage1-root", "core-root", "x1-root", "out", "exposure-log"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.recount:
        check(
            args.raw is not None and json_file(args.recount)["complete"],
            "recount needs --raw and completed report",
        )
        recount(args.recount, args.raw)
        print("ORL-3 recount passed")
        return
    check(
        all((args.out, args.stage1_root, args.core_root, args.x1_root, args.raw))
        and args.smoke == (args.exposure_log is None),
        "arguments",
    )
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, 3590 - elapsed()))
    run(args)


if __name__ == "__main__":
    main()
