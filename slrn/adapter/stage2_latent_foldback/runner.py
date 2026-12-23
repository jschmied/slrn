"""One offline GB10 Step 4a late-to-early foldback run with hard parent deadline and pinned Step 2 adapter."""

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
from .experiment import run
from .inputs import build
from .protocol import (
    BANK_SEED,
    BASE,
    BOOTSTRAP_SEED,
    DESC_TAPS,
    IN_DEPTH,
    LAMBDA_GRID,
    LIMIT,
    PLAN,
    PRIMARY_TAP,
    REGISTRATION,
    STEP2_REPORT_SHA,
    STEP2_RES_RECON_SHA,
    TAIL,
    TRAIN_FOLD_SEED,
    admit,
)


def worker(args, deadline):
    out = args.out
    log = Progress(out)
    source = admit(args.source_sha256)
    require(
        args.recon_weights.is_file() and sha(args.recon_weights) == STEP2_RES_RECON_SHA,
        "pinned Step 2 RES-RECON.safetensors required",
    )
    libs = libraries()
    require(
        platform.python_version_tuple()[:2] == ("3", "12")
        and libs["torch"] == "2.15.0+cu132"
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == "NVIDIA GB10",
        "offline GB10 required",
    )
    torch.manual_seed(BANK_SEED)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()

    with small_snapshot(args.snapshot) as folder:
        tok = Qwen2TokenizerFast.from_pretrained(folder, local_files_only=True)
        panel, _ = log.measure("inputs", build, tok)
        manifest_sha = digest(panel)
        plan = {
            "base": BASE,
            "registration": REGISTRATION,
            "protocol_sha256": PLAN,
            "source": source,
            "source_sha256": args.source_sha256,
            "step2_report_sha256": STEP2_REPORT_SHA,
            "recon_weights_sha256": STEP2_RES_RECON_SHA,
            "manifest_sha256": manifest_sha,
            "model": PINS["1.5"],
            "split": "dev",
            "in_depth": IN_DEPTH,
            "primary_tap": PRIMARY_TAP,
            "desc_taps": list(DESC_TAPS),
            "lambda_grid": list(LAMBDA_GRID),
            "bank_seed": BANK_SEED,
            "train_fold_seed": TRAIN_FOLD_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "draws": 200000,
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
        result = run(
            model,
            tok,
            panel,
            args.recon_weights,
            out,
            log,
            deadline,
            files,
            strict_pin=True,
        )
        require(
            panel == build(tok) == json.loads((out / "manifest.json").read_text()),
            "manifest replay",
        )
        final = fingerprint(model, {}, {})
        require(
            initial == final and source == admit(args.source_sha256),
            "frozen state or source drift",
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
    print(
        result["interpretation"],
        result["winner"],
        result["passing_arms"],
        result["ridge_overfit"],
        pin,
    )


def execute(args):
    out = args.out
    require(
        all(
            not out.resolve().is_relative_to(root.resolve())
            for root in (args.snapshot, args.recon_weights.parent, ROOT.parents[1])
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
                raise TimeoutError("latent foldback parent deadline")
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
    parser.add_argument("--recon-weights", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    execute(parser.parse_args())
