"""One offline S1 run with a hard parent deadline across both phases."""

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
from .experiment import run
from .inputs import build
from .metrics import TAIL

BASE = "61e1b20f0d1f0ebd78990a42d3b16b14ac0faa88"
PLAN = "ae875e9d0831a269914fd84cb0613476e3cfb1c4ae314376d09f6254413ecdc7"
VALUES = "b99f7ccef88dda49b3da980ba9483c8ef02ac717e7883a69e53e1a3c8af548b7"
DATA = "30554141a2ccc272e0306c56f7620580ff9a18e5e400381295a2060da6a751cf"


def sources():
    paths = [*ROOT.rglob("*.py"), ROOT / "models.json", ROOT / "values.txt"]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def admit(pin):
    source = sources()
    require(
        sha(ROOT.parents[1] / "docs/adapter-stage2-slot-patch.md") == PLAN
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
        libs["torch"] == "2.15.0+cu132"
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == "NVIDIA GB10",
        "offline GB10 required",
    )
    torch.manual_seed(160)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    with small_snapshot(args.snapshot) as folder:
        tok = Qwen2TokenizerFast.from_pretrained(folder, local_files_only=True)
        panel, _ = log.measure("inputs", build, tok)
        require(digest(panel) == DATA, "manifest drift")
        plan = {
            "base": BASE,
            "registration": "dbd2849340252f2f527776b971612f35094d1560",
            "protocol_sha256": PLAN,
            "source": source,
            "source_sha256": args.source_sha256,
            "data_sha256": DATA,
            "model": PINS["1.5"],
            "split": "dev",
            "seed": 160,
            "bootstrap_seed": 164,
            "draws": 100000,
            "tail": TAIL,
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
        model, staging = stage(folder, "1.5", log)
        initial = fingerprint(model, {}, {})
        require(initial[1] == STATES["1.5"], "initial state drift")
        files["initial.json"] = atomic(
            out / "initial.json", {"staging": staging, "state_sha256": initial[1]}
        )
        verify(out, files)
        result = run(model, panel, out, log, deadline, files)
        require(
            panel == build(tok) == json.loads((out / "manifest.json").read_text()),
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
    print(result["interpretation"], result["gates"]["T"]["failed"], result["sites"], pin)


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
                raise TimeoutError("S1 parent deadline")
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
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    execute(parser.parse_args())
