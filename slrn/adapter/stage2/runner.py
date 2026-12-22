"""Offline GB10 screen. One fresh output, no resume and a parent-enforced deadline."""

import argparse
import faulthandler
import json
import multiprocessing
import shutil
import time
from pathlib import Path

import torch

from ..addressing.inputs import SCREEN, load_head, screen_receipt
from ..bench import require
from ..direct_panel.sites import PanelBridge
from ..h2_ridge.protocol import SITE, admit_site
from ..interference.inputs import SELECTION, admit, load, sources
from ..lm_read.experiment import load_projection
from ..s1_model import tap
from ..stage0 import Qwen2TokenizerFast, load_model, save, sha, verify
from ..stage1 import Progress, stage_backbone
from .experiment import run
from .inputs import DATA, plan
from .metrics import ARMS, CHECKS, CONTROLS, DRAWS, FAMILY

PARENT = "e33c48a63376d5f75a4480a264bd18028225e150525ef7f994321c5ab821d458"
LIMIT = 1200


def parent(root):
    require(
        not (root / "interrupted.json").exists() and sha(root / "report.json") == PARENT,
        "wrong load receipt",
    )
    r = json.loads((root / "report.json").read_text())
    require(
        r["frozen"]
        and not r["positive_loads"]
        and r["site_sha256"] == SITE
        and sha(root / "plan.json") == r["plan_sha256"]
        and sha(root / "completed.json") == r["completed_sha256"],
        "incomplete load study",
    )
    p = json.loads((root / "plan.json").read_text())
    require(
        p["source"] == sources("p3_load")
        and p["common"]["screen_sha256"] == SCREEN
        and p["common"]["selection_sha256"] == SELECTION,
        "parent drift",
    )
    return p


def worker(args, deadline):
    out = args.out
    log = Progress(out)
    require(shutil.disk_usage(out).free > 1024**3, "need 1 GiB free")
    prev = parent(args.p3_load)
    common = prev["common"]
    screen = screen_receipt(args.screen)
    admit(args.selection, screen)
    site = admit_site(args.site_scale, common)
    scale = site["fits"]["COMMON-H2"]["scale"]
    require(
        scale == prev["scales"]["COMMON"]
        and common["heads"]["COMMON"] == screen["arms"]["COMMON"]["weights_sha256"],
        "COMMON drift",
    )
    verify(args.snapshot, "1.5", False)
    tok = Qwen2TokenizerFast.from_pretrained(args.snapshot, local_files_only=True)
    (sets, ids, stats), _ = log.measure("inputs", plan, tok)
    require(ids == common["data"]["manifest"]["values"], "value IDs changed")
    require(
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == common["device"]
        and torch.version.cuda == common["cuda"],
        "GB10 environment changed",
    )
    torch.manual_seed(61)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    save(
        out / "plan.json",
        {
            "parent": PARENT,
            "screen": SCREEN,
            "selection": SELECTION,
            "site": SITE,
            "source": sources("stage2"),
            "libraries": common["libraries"],
            "device": common["device"],
            "cuda": common["cuda"],
            "data": stats,
            "data_sha256": DATA,
            "arms": ARMS,
            "steps": 64,
            "checks": CHECKS,
            "controls": CONTROLS,
            "fit_seed": 61,
            "dev_seed": 85,
            "pairs_seed": 86,
            "draws": DRAWS,
            "bootstrap_seed": 65,
            "family": FAMILY,
            "alpha": 0.05,
            "substitution_margin": 0.01,
            "timeout_s": LIMIT,
            "model": screen["metadata"]["model"],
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
    ref = load_projection(args.site_scale, "COMMON-H2", PanelBridge(model, "linear"))
    ref.scale = scale
    result = run(
        model, head, probes, sets, torch.tensor(ids, device=model.device), ref, out, log, deadline
    )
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
        require(r["total_s"] <= LIMIT, "screen timeout")
        save(out / "report.json", r)
        print(r["decision"], sha(out / "report.json"))
    except BaseException as exc:
        save(out / "interrupted.json", {"error": repr(exc), "elapsed_s": time.monotonic() - start})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "screen", "selection", "site-scale", "p3-load", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    execute(parser.parse_args())
