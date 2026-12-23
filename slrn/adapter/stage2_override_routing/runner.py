"""Run one registered screen with a hard parent deadline, including staging and replay."""

import argparse
import faulthandler
import json
import multiprocessing
import platform
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..stage0 import PINS, Qwen2TokenizerFast, libraries, sha
from ..stage1 import Progress
from ..stage2_composition.experiment import fingerprint
from ..stage2_fresh.inputs import digest
from ..stage2_joint_readout.seals import atomic, verify
from ..stage2_task_search.protocol import ROOT, STATES, small_snapshot
from ..stage2_task_search.runner import stage
from ..stage2_trace.protocol import LIMIT
from . import override, routing
from .archive import Archive
from .inputs import audit_inputs, build

BASE = "b05e494c0e6fbb7ec1cd59119b68bd8b066aaa8b"
PLAN = "172b774bdd50e4e973d23e16496c781d781b052671c75b6eabf87ed40ad2e671"
VALUES = "b99f7ccef88dda49b3da980ba9483c8ef02ac717e7883a69e53e1a3c8af548b7"
DATA = {
    "A": "65466c183d4bd2a584cdaa6e2ae45937a9eba55654398fd534f90b0e41f15d7d",
    "B": "ab232571911bb64b2c2ffd439a51df6f44b11d04bda064a8d424ae9f67cf9f60",
}


def sources():
    paths = [*ROOT.rglob("*.py"), ROOT / "models.json", ROOT / "values.txt"]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def admit(pin):
    source = sources()
    require(
        sha(ROOT.parents[1] / "docs/adapter-stage2-override-routing.md") == PLAN
        and source["values.txt"] == VALUES
        and digest(source) == pin,
        "registration or source drift",
    )
    return source


def worker(args, deadline):
    out = args.out
    log = Progress(out)
    source = admit(args.source_sha256)
    libs = libraries()
    require(
        platform.python_version_tuple()[:2] == ("3", "12")
        and libs["torch"] == "2.15.0+cu132"
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == "NVIDIA GB10",
        "offline GB10 required",
    )
    screen = args.screen
    seed = 210 if screen == "A" else 220
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    with small_snapshot(args.snapshot) as folder:
        tok = Qwen2TokenizerFast.from_pretrained(folder, local_files_only=True)
        panel, _ = log.measure("inputs", build, tok, screen)
        require(digest(panel) == DATA[screen], "manifest drift")
        plan = {
            "base": BASE,
            "registration": "a721cfe94f4cd5668d925b5966fbd6e62309a6ae",
            "protocol_sha256": PLAN,
            "source": source,
            "source_sha256": args.source_sha256,
            "data_sha256": DATA[screen],
            "screen": screen,
            "model": PINS["1.5"],
            "split": "dev",
            "seed": seed,
            "descriptive_addition": "neutral instruction" if screen == "A" else "taps 18 and 22",
            "bootstrap_seed": 221 if screen == "B" else None,
            "draws": 200000 if screen == "B" else 0,
            "tail": 0.05 / 3 if screen == "B" else None,
            "expected_state": STATES["1.5"],
            "libraries": libs,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "device": torch.cuda.get_device_name(),
            "cuda": torch.version.cuda,
            "timeout_s": LIMIT,
        }
        files = {
            "plan.json": atomic(out / "plan.json", plan),
            "manifest.json": atomic(out / "manifest.json", panel),
        }
        audit_inputs(tok, json.loads((out / "manifest.json").read_text()))
        model, staging = stage(folder, "1.5", log)
        initial = fingerprint(model, {}, {})
        require(initial[1] == STATES["1.5"], "initial state drift")
        files["initial.json"] = atomic(
            out / "initial.json", {"staging": staging, "state_sha256": initial[1]}
        )
        verify(out, files)
        run = override.run if screen == "A" else routing.run
        result = run(model, panel, Archive(out, log, deadline, files))
        require(
            panel == build(tok, screen) == json.loads((out / "manifest.json").read_text()),
            "manifest replay",
        )
        final = fingerprint(model, {}, {})
        require(
            initial == final and source == admit(args.source_sha256), "frozen state or source drift"
        )
        torch.cuda.synchronize()
        verify(out, files)
        result.update(
            state_sha256=final[1],
            frozen=True,
            teacher_calls=0,
            updates=0,
            peak=peaks(model.device),
            plan_sha256=files.pop("plan.json"),
            files=files,
        )
    atomic(out / "result.json", result)


def guarded(args, deadline):
    with (args.out / "worker-stack.log").open("x") as f:
        faulthandler.dump_traceback_later(max(1, deadline - monotonic() - 60), file=f)
        try:
            worker(args, deadline)
        finally:
            faulthandler.cancel_dump_traceback_later()


def finish(out, start, rc):
    require(rc == 0, f"worker rc {rc}")
    result = json.loads((out / "result.json").read_text())
    verify(out, {**result["files"], "plan.json": result["plan_sha256"]})
    for key in ("worker-stack.log", "progress.jsonl", "result.json"):
        result["files"][key] = sha(out / key)
    result["worker_rc"] = rc
    completed = atomic(out / "completed.json", result)
    elapsed = monotonic() - start
    require(elapsed < LIMIT, "output deadline")
    pin = atomic(out / "report.json", dict(**result, completed_sha256=completed, total_s=elapsed))
    require(monotonic() - start < LIMIT, "report deadline")
    print(result["screen"], result["interpretation"], pin)


def execute(args):
    out = args.out
    require(
        all(
            not out.resolve().is_relative_to(root.resolve())
            for root in (args.snapshot, ROOT.parents[1])
        ),
        "output overlaps inputs",
    )
    start = monotonic()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    log = Progress(out)
    try:
        proc = multiprocessing.get_context("spawn").Process(
            target=guarded, args=(args, start + LIMIT)
        )
        log.event("worker", "start", limit_s=LIMIT)
        proc.start()
        try:
            proc.join(max(0, start + LIMIT - monotonic()))
            if proc.is_alive():
                raise TimeoutError("screen parent deadline")
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()
            log.event("worker", "exit", rc=proc.exitcode)
        finish(out, start, proc.exitcode)
    except BaseException as exc:
        atomic(out / "interrupted.json", {"error": repr(exc), "elapsed_s": monotonic() - start})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", choices=("A", "B"), required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    execute(parser.parse_args())
