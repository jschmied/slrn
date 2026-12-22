"""Frozen GB10 evaluation on disjoint dev histories. One fresh output, no resume and a parent-enforced deadline."""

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
from ..stage0 import Qwen2TokenizerFast, load_model, save, sha, verify
from ..stage1 import Progress, stage_backbone
from ..stage2.runner import parent
from ..stage2_h2.bridge import Relative
from ..stage2_h2.protocol import SIDES
from ..stage2_trace.protocol import LIMIT
from .experiment import run
from .inputs import EXTENDED, build, digest
from .protocol import CAL, DRAWS, RATIO, SCALE, TAIL, WEIGHTS, admit_parents

MANIFEST = "c5dbc9935ddf8f7a526afcb82c076dbb6830e20c8cce1d26820e2800f24f0ad4"


def worker(args, deadline):
    out = args.out
    log = Progress(out)
    require(shutil.disk_usage(out).free > 1024**3, "need 1 GiB free")
    parents, plan0 = admit_parents(args)
    prev = parent(args.p3_load)
    common = prev["common"]
    screen = screen_receipt(args.screen)
    admit(args.selection, screen)
    site = admit_site(args.site_scale, common)
    scale = site["fits"]["COMMON-H2"]["scale"]
    require(
        scale == prev["scales"]["COMMON"] == SCALE
        and all(plan0[k] == common[k] for k in ("libraries", "device", "cuda"))
        and common["heads"]["COMMON"] == screen["arms"]["COMMON"]["weights_sha256"],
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
    (cases, writers, metadata, stats), _ = log.measure("inputs", build, tok)
    require(
        digest(stats) == MANIFEST
        and metadata["values"].tolist() == common["data"]["manifest"]["values"],
        "fresh input drift",
    )
    torch.manual_seed(87)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    save(
        out / "plan.json",
        {
            "parents": parents,
            "base": "05b91bc406c485fc7a73bd55390b1bf5fd64aa75",
            "source": sources("stage2_fresh"),
            "readers": WEIGHTS,
            "ratio": RATIO,
            "calibration_sha256": CAL,
            "sides": SIDES,
            "draws": DRAWS,
            "tail": TAIL,
            "dev_seed": 87,
            "shuffle_seed": 88,
            "bootstrap_seed": 89,
            "data_sha256": MANIFEST,
            "data": stats,
            "model_sha256": digest(plan0["model"]),
            "device": common["device"],
            "cuda": common["cuda"],
            "libraries": common["libraries"],
            "model": plan0["model"],
            "timeout_s": LIMIT,
            "updates": 0,
            "scale": scale,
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
        "FC256": load_projection(args.h2, "FC256", Relative(model, RATIO)),
        "NC256": load_projection(args.h2, "NC256", PanelBridge(model, "linear")),
        "KV": load_projection(args.site_scale, "COMMON-H2", PanelBridge(model, "linear")),
    }
    readers["NC256"].scale = readers["KV"].scale = scale
    result = run(model, head, probes, readers, cases, writers, metadata, out, log, deadline)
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
        require(r["total_s"] <= LIMIT, "confirmation timeout")
        save(out / "report.json", r)
        print(r["decision"], sha(out / "report.json"))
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
        "stage2",
        "trace",
        "swap",
        "h2",
        "out",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    execute(parser.parse_args())
