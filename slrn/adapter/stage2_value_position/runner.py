"""Frozen retrieved value by suffix position. One fresh output, no resume and a parent-enforced deadline."""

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
from ..interference.inputs import admit, load, sources
from ..lm_read.experiment import load_projection
from ..s1_model import tap
from ..stage0 import Qwen2TokenizerFast, libraries, load_model, save, sha, verify
from ..stage1 import Progress, stage_backbone
from ..stage2.runner import parent
from ..stage2_composition.protocol import REPLICATION
from ..stage2_fresh.inputs import EXTENDED, digest
from ..stage2_fresh.protocol import CAL, RATIO, SCALE
from ..stage2_h2.bridge import Relative
from ..stage2_replication.protocol import PINS
from ..stage2_trace.protocol import LIMIT
from .experiment import run
from .inference import CELLS
from .inputs import build
from .metrics import DRAWS, TAIL
from .protocol import BASE, DATA, PLAN, SINGLE, admit_single


def worker(args, deadline):
    out = args.out
    log = Progress(out)
    require(shutil.disk_usage(out).free > 1024**3, "need 1 GiB free")
    require(
        sha(Path(__file__).resolve().parents[3] / "docs/adapter-stage2-value-position.md") == PLAN,
        "registration drift",
    )
    plan0, fresh, inter = admit_single(args)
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
    (panels, manifest), _ = log.measure("inputs", build, tok, fresh, inter, plan0["data"])
    require(digest(manifest) == DATA, "input manifest drift")
    save(out / "manifest.json", manifest)
    torch.manual_seed(104)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    save(
        out / "plan.json",
        {
            "replication_sha256": REPLICATION,
            "single_fact_sha256": SINGLE,
            "cells": CELLS,
            "protocol_sha256": PLAN,
            "common_sha256": common["heads"]["COMMON"],
            "probes_sha256": files["probes.safetensors"],
            "base": BASE,
            "source": sources(
                "stage2_value_position",
                "stage2_single_fact",
                "stage2_composition",
                "stage2_conditional",
                "stage2_replication",
                "stage2_h2",
                "stage2_intermediate",
                "stage2_trace",
                "stage2",
                "p3_load",
                "p3_kv",
                "lm_read",
                "stable_address",
                "direct_panel",
                "selection",
                "addressing",
                "interference",
                "stage2_fresh",
                ".",
            ),
            "readers": {k: PINS[k] for k in ("L", "KV")},
            "primary": "L",
            "family": 12,
            "ratio": RATIO,
            "calibration_sha256": CAL,
            "scale": SCALE,
            "draws": DRAWS,
            "tail": TAIL,
            "dev_seed": 104,
            "shuffle_seed": 105,
            "bootstrap_seed": 106,
            "data_sha256": DATA,
            "model_sha256": digest(plan0["model"]),
            "device": common["device"],
            "cuda": common["cuda"],
            "libraries": common["libraries"],
            "model": plan0["model"],
            "timeout_s": LIMIT,
            "updates": 0,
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
        "KV": load_projection(args.site_scale, "COMMON-H2", PanelBridge(model, "linear")),
    }
    readers["KV"].scale = scale
    require(
        head.value.out_features == 128 and all(x.weight.nbytes == 786432 for x in readers.values()),
        "width drift",
    )
    result = run(model, head, probes, readers, panels, manifest, out, log, deadline)
    torch.cuda.synchronize()
    result.update(staging=staging, plan_sha256=sha(out / "plan.json"))
    save(out / "completed.json", result)


def guarded(args, deadline):
    with (args.out / "worker-stack.log").open("x") as f:
        faulthandler.dump_traceback_later(LIMIT - 60, file=f)
        try:
            worker(args, deadline)
        finally:
            faulthandler.cancel_dump_traceback_later()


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
            log.event("worker", "exit", rc=proc.exitcode)
        path = out / "completed.json"
        r = json.loads(path.read_text())
        r.update(completed_sha256=sha(path), total_s=time.monotonic() - start)
        require(r["total_s"] <= LIMIT, "value-position timeout")
        save(out / "report.json", r)
        digest_out = sha(out / "report.json")
        require(time.monotonic() - start <= LIMIT, "report timeout")
        print(r["decision"], digest_out)
    except BaseException as exc:
        save(out / "interrupted.json", {"error": repr(exc), "elapsed_s": time.monotonic() - start})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "snapshot",
        "screen",
        "selection",
        "site-scale",
        "p3-load",
        "single-fact",
        "replication",
        "intermediate",
        "fresh",
        "h2",
        "out",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    execute(parser.parse_args())
