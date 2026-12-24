"""One offline GB10 Exit 2 trained foldback bridge run with 1,800 s hard whole-job parent deadline."""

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
from .inference import load_pinned_recon
from .inputs import build
from .protocol import (
    BANK_SEED,
    BASE,
    BOOTSTRAP_DRAWS_SHA,
    BOOTSTRAP_SEED,
    BRIDGE_RANK,
    EPOCHS,
    LIMIT,
    N_BANKS,
    PLAN,
    REGISTRATION,
    STEP2_REPORT_SHA,
    STEP2_RES_RECON_SHA,
    TAIL,
    TRAIN_OPT_SEED,
    TRAIN_WORDS_SHA,
    VAL_WORDS_SHA,
    admit,
)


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
    torch.manual_seed(TRAIN_OPT_SEED)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()

    recon_sha = sha(args.recon_weights)
    require(recon_sha == STEP2_RES_RECON_SHA, f"pinned RES-RECON drift: {recon_sha}")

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
            "manifest_sha256": manifest_sha,
            "model": PINS["1.5"],
            "split": "dev",
            "effective_n": N_BANKS,
            "train_words_sha256": TRAIN_WORDS_SHA,
            "val_words_sha256": VAL_WORDS_SHA,
            "bank_seed": BANK_SEED,
            "train_opt_seed": TRAIN_OPT_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_draws_sha256": BOOTSTRAP_DRAWS_SHA,
            "draws": 200000,
            "tail": TAIL,
            "bridge_rank": BRIDGE_RANK,
            "epochs": EPOCHS,
            "expected_state": STATES["1.5"],
            "step2_report_sha256": STEP2_REPORT_SHA,
            "step2_res_recon_sha256": STEP2_RES_RECON_SHA,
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
        recon, recon_meta = load_pinned_recon(args.recon_weights, model, strict_pin=True)
        files["initial.json"] = atomic(
            out / "initial.json",
            {"staging": staging, "state_sha256": initial[1], "recon": recon_meta},
        )
        verify(out, files)
        result = run(
            model,
            tok,
            panel,
            recon,
            out,
            log,
            deadline,
            files,
            initial_fp=initial,
            recon_path=args.recon_weights,
            expected_recon_sha=STEP2_RES_RECON_SHA,
        )
        require(
            panel == build(tok) == json.loads((out / "manifest.json").read_text()),
            "manifest replay",
        )
        final = fingerprint(model, {}, {})
        require(
            initial == final
            and sha(args.recon_weights) == STEP2_RES_RECON_SHA
            and source == admit(args.source_sha256),
            "frozen state, recon, or source drift",
        )
        torch.cuda.synchronize()
        verify(out, files)
        result.update(
            state_sha256=final[1],
            backbone_frozen=True,
            teacher_calls=0,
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
    print(result["interpretation"], result["eval_executed"], pin)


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
                raise TimeoutError("trained foldback parent deadline (1,800 s)")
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
