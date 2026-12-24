"""One offline GB10 Exit 2b run with 3,600 s hard whole-job parent deadline and verified tfb1-diag branch pin."""

import argparse
import faulthandler
import json
import multiprocessing
import platform
from functools import partial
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
from .inputs import build, load_diag_decision
from .protocol import (
    BANK_SEED,
    BASE,
    BOOTSTRAP_DRAWS_SHA,
    BOOTSTRAP_SEED,
    BRIDGE_DROPOUT,
    BRIDGE_RANK,
    DIAG_REPORT_SHA,
    DISTILL_TEMP,
    EPOCH_SHUF_SEED_BASE,
    EPOCHS,
    EXPECTED_P0_TRAIN_RECEIVERS,
    EXPECTED_P0_VAL_RECEIVERS,
    EXPECTED_P1_TRAIN_RECEIVERS,
    EXPECTED_P1_VAL_RECEIVERS,
    LIMIT,
    N_BANKS,
    OUT_TAPS,
    PLAN,
    REGISTRATION,
    RIDGE_LAMBDAS,
    SEM_LEN,
    STEP2_REPORT_SHA,
    STEP2_RES_RECON_SHA,
    TAIL,
    TRAIN_4000_SHA,
    TRAIN_OPT_SEED,
    VAL_WORDS_SHA,
    WORD_SPLIT_SEED,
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
    torch.cuda.manual_seed_all(TRAIN_OPT_SEED)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()

    recon_sha = sha(args.recon_weights)
    require(recon_sha == STEP2_RES_RECON_SHA, f"pinned RES-RECON drift: {recon_sha}")

    # Verify tfb1-diag report SHA256 against pinned #5048 hash BEFORE reading finite record-100 P!
    require(
        args.diag_report_sha256 == DIAG_REPORT_SHA,
        f"diag report sha arg drift: {args.diag_report_sha256} != {DIAG_REPORT_SHA}",
    )
    diag_decision = load_diag_decision(args.diag_report, DIAG_REPORT_SHA)
    p_branch = diag_decision["p_branch"]

    with small_snapshot(args.snapshot) as folder:
        tok = Qwen2TokenizerFast.from_pretrained(folder, local_files_only=True)
        panel, _ = log.measure(
            "inputs",
            partial(build, tok, p_branch=p_branch, strict_pins=True),
            p_branch=p_branch,
        )
        exp_tr_rec = EXPECTED_P1_TRAIN_RECEIVERS if p_branch == "P1" else EXPECTED_P0_TRAIN_RECEIVERS
        exp_va_rec = EXPECTED_P1_VAL_RECEIVERS if p_branch == "P1" else EXPECTED_P0_VAL_RECEIVERS
        require(
            diag_decision["p_branch"] == panel["p_branch"] == panel["audit"]["p_branch"] == p_branch
            and len(panel["train_h2_neutral"]) == panel["audit"]["n_train_h2_receivers"] == exp_tr_rec
            and len(panel["val_h2_neutral"]) == panel["audit"]["n_val_h2_receivers"] == exp_va_rec
            and len(panel["val_sem_neutral"]) == EXPECTED_P0_VAL_RECEIVERS,
            f"pre-staging p_branch or receiver count drift ({p_branch})",
        )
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
            "diagnostic": diag_decision,
            "p_branch": p_branch,
            "val_receiver_changed_from_tfb1": bool(p_branch == "P1"),
            "train_words_sha256": TRAIN_4000_SHA,
            "val_words_sha256": VAL_WORDS_SHA,
            "sem_len": SEM_LEN,
            "out_taps": list(OUT_TAPS),
            "word_split_seed": WORD_SPLIT_SEED,
            "bank_seed": BANK_SEED,
            "train_opt_seed": TRAIN_OPT_SEED,
            "epoch_shuf_seed_base": EPOCH_SHUF_SEED_BASE,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_draws_sha256": BOOTSTRAP_DRAWS_SHA,
            "draws": 200000,
            "tail": TAIL,
            "bridge_rank": BRIDGE_RANK,
            "bridge_dropout": BRIDGE_DROPOUT,
            "ridge_lambdas": list(RIDGE_LAMBDAS),
            "distill_temp": DISTILL_TEMP,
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
        # Pre-staging strict disk replay of manifest.json (#5092/#5093)!
        require(
            panel == build(tok, p_branch=p_branch, strict_pins=True) == json.loads((out / "manifest.json").read_text()),
            "pre-staging manifest replay",
        )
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
            diag_decision=diag_decision,
            initial_fp=initial,
            recon_path=args.recon_weights,
            expected_recon_sha=STEP2_RES_RECON_SHA,
        )
        require(
            panel == build(tok, p_branch=p_branch, strict_pins=True) == json.loads((out / "manifest.json").read_text()),
            "manifest replay",
        )
        final = fingerprint(model, {}, {})
        require(
            initial == final
            and sha(args.recon_weights) == STEP2_RES_RECON_SHA
            and sha(args.diag_report) == args.diag_report_sha256
            and source == admit(args.source_sha256),
            "frozen state, recon, diag, or source drift",
        )
        torch.cuda.synchronize()
        verify(out, files)
        result.update(
            state_sha256=final[1],
            backbone_frozen=True,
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
    print(result["interpretation"], result["p_branch"], result["category_supervision_mode"], result["eval_executed"], pin)


def execute(args):
    out = args.out
    require(
        all(
            not out.resolve().is_relative_to(root.resolve())
            for root in (args.snapshot, args.recon_weights.parent, args.diag_report.parent, ROOT.parents[1])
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
                raise TimeoutError("trained foldback v2 parent deadline (3,600 s)")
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
    parser.add_argument("--diag-report", type=Path, required=True)
    parser.add_argument("--diag-report-sha256", default=DIAG_REPORT_SHA)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    execute(parser.parse_args())
