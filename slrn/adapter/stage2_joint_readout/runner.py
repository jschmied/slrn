"""Joint readout with independent L recovery and optional descriptive coverage."""

import argparse
import faulthandler
import json
import multiprocessing
import shutil
import time
from pathlib import Path

import torch

from ..addressing.inputs import load_head, screen_receipt
from ..bench import require
from ..direct_panel.sites import PanelBridge
from ..h2_ridge.protocol import admit_site
from ..interference.inputs import admit, load
from ..lm_read.experiment import load_projection
from ..s1_model import tap
from ..stage0 import Qwen2TokenizerFast, libraries, load_model, save, sha, verify
from ..stage1 import Progress, stage_backbone
from ..stage2.runner import parent
from ..stage2_composition.protocol import REPLICATION
from ..stage2_decomposition.protocol import COMBINED
from ..stage2_forced_choice.protocol import MOMENTS
from ..stage2_fresh.inputs import EXTENDED, digest
from ..stage2_fresh.protocol import CAL, RATIO, SCALE
from ..stage2_h2.bridge import Relative
from ..stage2_readout_fit.protocol import DECOMPOSITION
from ..stage2_replication.protocol import PINS
from ..stage2_trace.protocol import LIMIT
from .experiment import run
from .inference import CELLS
from .inputs import build
from .metrics import DRAWS, TAIL
from .protocol import BASE, DATA, PARENT, PLAN, ROOT, admit_parents
from .seals import atomic, recover
from .seals import verify as verify_files


def worker(args, deadline):
    out = args.out
    log = Progress(out)
    require(shutil.disk_usage(out).free > 1024**3, "need 1 GiB free")
    require(
        sha(Path(__file__).resolve().parents[3] / "docs/adapter-stage2-joint-readout.md") == PLAN,
        "registration drift",
    )
    plan0, *inputs = admit_parents(args)
    prev = parent(args.p3_load)
    common = prev["common"]
    screen = screen_receipt(args.screen)
    files = admit(args.selection, screen)
    site = admit_site(args.site_scale, common)
    scale = site["fits"]["COMMON-H2"]["scale"]
    require(
        scale == prev["scales"]["COMMON"] == SCALE
        and libraries() == common["libraries"]
        and all(plan0[k] == common[k] for k in ("libraries", "device", "cuda"))
        and plan0["probes_sha256"] == files["probes.safetensors"]
        and plan0["common_sha256"]
        == common["heads"]["COMMON"]
        == screen["arms"]["COMMON"]["weights_sha256"],
        "COMMON drift",
    )
    require(
        screen["metadata"]["manifest"]["data"]["train"]["histories"] == EXTENDED,
        "stage 1 prefix drift",
    )
    verify(args.snapshot, "1.5", False)
    tok = Qwen2TokenizerFast.from_pretrained(args.snapshot, local_files_only=True)
    require(
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == common["device"]
        and torch.version.cuda == common["cuda"],
        "GB10 environment changed",
    )
    (panels, manifest), _ = log.measure("inputs", build, tok, *inputs)
    require(digest(manifest) == DATA, "input manifest drift")
    save(out / "manifest.json", manifest)
    torch.manual_seed(137)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    save(
        out / "plan.json",
        {
            "replication_sha256": REPLICATION,
            "decomposition_sha256": DECOMPOSITION,
            "primary_comparison": "L J/A-A/A and J/I-I/I overall plus late J/A-A/A",
            "readout_fit_sha256": PARENT,
            "margins_pp": [-3, -3, -5],
            "assignment_seed": 136,
            "forced_choice_sha256": COMBINED,
            "writer_moments_sha256": MOMENTS,
            "fit_seconds": 15,
            "fit_total_seconds": 135,
            "primary_fit_seconds": 45,
            "steps_per_fit": 64,
            "params_per_fit": 196608,
            "train_seed": 133,
            "fit_seed": 137,
            "padding": "zero right to batch max short width, positions from zero",
            "cells": CELLS,
            "protocol_sha256": PLAN,
            "common_sha256": common["heads"]["COMMON"],
            "probes_sha256": files["probes.safetensors"],
            "base": BASE,
            "source": {str(f.relative_to(ROOT)): sha(f) for f in sorted(ROOT.rglob("*.py"))},
            "readers": {k: PINS[k] for k in ("L", "H", "KV")},
            "primary": "L",
            "family": 3,
            "ratio": RATIO,
            "calibration_sha256": CAL,
            "scale": SCALE,
            "draws": DRAWS,
            "tail": TAIL,
            "dev_seed": 134,
            "shuffle_seed": 135,
            "bootstrap_seed": 138,
            "data_sha256": DATA,
            "model_sha256": digest(plan0["model"]),
            "device": common["device"],
            "cuda": common["cuda"],
            "libraries": common["libraries"],
            "model": plan0["model"],
            "timeout_s": LIMIT,
            "primary_updates": 192,
            "optional_updates": 384,
            "free": free,
            "total": total,
        },
    )
    log.measure("weights", verify, args.snapshot, "1.5", True)
    base, _ = log.measure("load", load_model, args.snapshot)
    model, staging = stage_backbone(base.eval().requires_grad_(False), log)
    require(
        model.dtype == torch.bfloat16
        and model.config._attn_implementation == "sdpa"
        and tap(model) == 14
        and len(model.model.layers) == 28
        and model.config.hidden_size == 1536
        and model.config.num_attention_heads == 12,
        "backbone drift",
    )
    head, _ = load_head(args.screen, model, "COMMON", screen["arms"]["COMMON"])
    probes, _ = load(args.selection, model.device)
    readers = {
        "L": load_projection(args.intermediate, "L", Relative(model, RATIO)),
        "H": load_projection(args.h2, "FC256", Relative(model, RATIO)),
        "KV": load_projection(args.site_scale, "COMMON-H2", PanelBridge(model, "linear")),
    }
    readers["KV"].scale = scale
    require(
        head.value.out_features == 128
        and all(
            x.weight.shape == (1536, 128) and x.weight.dtype == torch.float32
            for x in readers.values()
        ),
        "width drift",
    )
    require(digest(json.loads((out / "manifest.json").read_text())) == DATA, "saved manifest drift")
    result = run(model, head, probes, readers, panels, manifest, out, log, deadline, staging)
    torch.cuda.synchronize()
    save(out / "coverage.json", result)


def guarded(args, deadline):
    with (args.out / "worker-stack.log").open("x") as f:
        faulthandler.dump_traceback_later(LIMIT - 60, file=f)
        try:
            worker(args, deadline)
        finally:
            faulthandler.cancel_dump_traceback_later()


def interruption(out, deadline, rc, error):
    failure = {
        "error": repr(error),
        "worker_rc": rc,
        "elapsed_s": time.monotonic() - (deadline - LIMIT),
    }
    try:
        pin, primary = recover(out, deadline)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        failure.update(retention={"status": "inconclusive"}, seal_error=repr(exc))
    else:
        failure.update(L_seal_sha256=pin, retention=primary["retention"], coverage="interrupted")
        path = out / "fit-admission.json"
        if path.exists():
            try:
                failure["fit_admission"] = json.loads(path.read_text())
            except ValueError:
                failure["admission_error"] = "incomplete receipt"
    save(out / "interrupted.json", failure)
    return failure


def finish(out, deadline, rc):
    pin, primary = recover(out, deadline)
    path = out / "coverage.json"
    extra = json.loads(path.read_text())
    verify_files(out, extra["files"])
    require(
        rc == 0
        and extra["L_seal_sha256"] == pin
        and extra["coverage"] in ("complete", "descriptive_coverage_dropped"),
        "coverage drift",
    )
    require(
        extra["fit_admission"] == json.loads((out / "fit-admission.json").read_text()),
        "admission drift",
    )
    complete = extra["coverage"] == "complete"
    require(
        complete == all(x["admitted"] for x in extra["budgets"])
        and (
            extra["secondary"].get("predictions") == 65536 if complete else not extra["secondary"]
        ),
        "secondary report drift",
    )
    report = {
        "decision": "stop_for_review",
        "L_seal_sha256": pin,
        "L_report_sha256": sha(out / "L-report.json"),
        "retention": primary["retention"],
        "coverage": extra["coverage"],
        "fit_admission": extra["fit_admission"],
        "worker_rc": rc,
        "coverage_sha256": sha(path),
        "plan_sha256": sha(out / "plan.json"),
        "files": {
            **primary["files"],
            **extra["files"],
            "L-report.json": sha(out / "L-report.json"),
            "coverage.json": sha(path),
        },
        "predictions": primary["predictions"] + extra["secondary"].get("predictions", 0),
        "updates": primary["updates"] + 64 * len(extra["times"]["extra_fit"]),
        "teacher_calls": 0,
    }
    report["completed_sha256"] = atomic(out / "completed.json", report)
    report["total_s"] = time.monotonic() - (deadline - LIMIT)
    require(time.monotonic() <= deadline, "parent deadline")
    digest = atomic(out / "report.json", report)
    require(time.monotonic() <= deadline, "report deadline")
    print(report["decision"], digest)


def execute(args):
    out = args.out
    require(
        all(
            not out.resolve().is_relative_to(root.resolve())
            for k, root in vars(args).items()
            if k != "out"
        ),
        "output must be outside inputs",
    )
    start = time.monotonic()
    rc = None
    out.mkdir(parents=True, exist_ok=False)
    log = Progress(out)
    try:
        proc = multiprocessing.get_context("spawn").Process(
            target=guarded, args=(args, start + LIMIT)
        )
        log.event("worker", "start", limit_s=LIMIT)
        proc.start()
        try:
            proc.join(max(0, start + LIMIT - time.monotonic()))
            if proc.is_alive():
                raise TimeoutError("Stage 2 deadline exceeded")
            require(proc.exitcode == 0, f"worker rc {proc.exitcode}")
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()
            rc = proc.exitcode
            log.event("worker", "exit", rc=rc)
        finish(out, start + LIMIT, rc)
    except BaseException as exc:
        interruption(out, start + LIMIT, rc, exc)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "readout-fit",
        "snapshot",
        "screen",
        "selection",
        "site-scale",
        "p3-load",
        "single-fact",
        "value-position",
        "task-search",
        "pilot-3b",
        "compass",
        "writer-position",
        "independent-writer",
        "writer-moments",
        "forced-choice",
        "decomposition",
        "replication",
        "intermediate",
        "fresh",
        "h2",
        "out",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    execute(parser.parse_args())
