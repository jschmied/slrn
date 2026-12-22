"""Audit frozen P3 key/value attention."""

import argparse
import faulthandler
import json
import multiprocessing
import time
from pathlib import Path

import torch

from ..addressing.inputs import SCREEN, load_head, screen_receipt
from ..addressing.polarity import ARMS
from ..bench import require
from ..direct_fit.runner import admit as admit_ranks
from ..direct_panel.protocol import admit
from ..h2_assignment.protocol import PINS, RIDGE, admit_ridge, inputs
from ..h2_interference.protocol import ASSIGNMENT, admit_assignment
from ..h2_ridge.protocol import admit_site
from ..h2_sensitivity.protocol import INTERFERENCE, admit_interference
from ..interference.inputs import SELECTION, load, sources
from ..interference.inputs import admit as selection_receipt
from ..lm_ranks.runner import admit as admit_screen
from ..lm_read.inputs import STABLE, stable
from ..s1_data import SEEDS
from ..s1_model import tap
from ..site_scale.protocol import admit_panel
from ..stage0 import Qwen2TokenizerFast, load_model, save, sha, verify
from ..stage1 import Progress, stage_backbone
from .experiment import generate
from .protocol import SENSITIVITY, admit_sensitivity, specification

LIMIT = 900


def worker(args):
    out = args.out
    log = Progress(out)
    receipt, _ = log.measure("screen_input", screen_receipt, args.screen)
    files, _ = log.measure("selection", selection_receipt, args.selection, receipt)
    old, _ = log.measure("stable", stable, args.stable_address, files)
    verify(args.snapshot, "1.5", False)
    tok = Qwen2TokenizerFast.from_pretrained(args.snapshot, local_files_only=True)
    (screen, common), _ = log.measure("lm_input", admit_screen, args.lm_screen)
    log.measure("rank_input", admit_ranks, args.lm_ranks, common)
    previous, _ = log.measure("direct_input", admit, args.direct_fit, common, screen)
    log.measure("panel_input", admit_panel, args.direct_panel, common, previous)
    site, _ = log.measure("site_input", admit_site, args.site_scale, common)
    ridge, _ = log.measure("ridge_input", admit_ridge, args.h2_ridge, common, site)
    log.measure("assignment_input", admit_assignment, args.h2_assignment, common, ridge)
    log.measure("interference_input", admit_interference, args.h2_interference, common, ridge)
    log.measure("sensitivity_input", admit_sensitivity, args.h2_sensitivity, common, ridge)
    manifest = common["data"]["manifest"]
    (sets, writers, meta), _ = log.measure("plan", inputs, tok, common, old)
    require(
        common["baseline"] == receipt["metadata"]["source"]
        and common["libraries"] == receipt["metadata"]["libraries"]
        and common["screen_sha256"] == SCREEN
        and common["selection_sha256"] == SELECTION
        and common["stable_sha256"] == STABLE
        and common["heads"] == {a: receipt["arms"][a]["weights_sha256"] for a in ARMS}
        and common["device"] == receipt["device"]
        and common["cuda"] == receipt["cuda"],
        "parent drift",
    )
    require(
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == receipt["device"]
        and torch.version.cuda == receipt["cuda"],
        "device mismatch",
    )
    torch.manual_seed(SEEDS["train"])
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    save(
        out / "plan.json",
        {
            **specification(ridge, meta),
            "common": common,
            "source": sources("p3_kv"),
            "timeout_s": LIMIT,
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
    heads = {}
    for arm in ARMS:
        (heads[arm], _), _ = log.measure(
            "head", load_head, args.screen, model, arm, receipt["arms"][arm], arm=arm
        )
    (probes, _), _ = log.measure("probes", load, args.selection, model.device)
    values = torch.tensor(manifest["values"], device=model.device)
    result = generate(
        model,
        heads,
        probes,
        sets,
        writers,
        values,
        out,
        log,
        ridge,
        args.direct_panel,
        args.site_scale,
        args.h2_assignment,
        args.h2_interference,
        args.h2_sensitivity,
    )
    torch.cuda.synchronize()
    require(
        (result["questions"], result["changed"], result["calibration_questions"])
        == (4096, 4088, 512),
        "unexpected counts",
    )
    require(
        all(
            result["checks"][a]["state_bytes"]
            == {"kv": 16384, "T": 65536, "cap": 65536, "slots": 16}
            for a in ARMS
        ),
        "production state layout",
    )
    result.update(
        **PINS,
        ridge_sha256=RIDGE,
        assignment_sha256=ASSIGNMENT,
        interference_sha256=INTERFERENCE,
        sensitivity_sha256=SENSITIVITY,
        plan_sha256=sha(out / "plan.json"),
        staging=staging,
        free_before=free,
        total_memory=total,
    )
    save(out / "completed.json", result)


def guarded(args):
    with (args.out / "worker-stack.log").open("x") as f:
        faulthandler.dump_traceback_later(LIMIT - 60, file=f)
        try:
            worker(args)
        finally:
            faulthandler.cancel_dump_traceback_later()


def execute(args):
    out = args.out
    limit = LIMIT
    require(
        all(
            not out.resolve().is_relative_to(root.resolve())
            for k, root in vars(args).items()
            if k != "out" and isinstance(root, Path)
        ),
        "output must be outside inputs",
    )
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    log = Progress(out)
    try:
        proc = multiprocessing.get_context("spawn").Process(target=guarded, args=(args,))
        log.event("worker", "start", limit_s=limit)
        proc.start()
        try:
            proc.join(max(0, limit - (time.monotonic() - start)))
            if proc.is_alive():
                raise TimeoutError("P3 deadline exceeded")
            require(proc.exitcode == 0, f"worker rc {proc.exitcode}")
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()
            log.event("worker", "exit", rc=proc.exitcode)
        path = out / "completed.json"
        r = json.loads(path.read_text())
        r.update(completed_sha256=sha(path), total_s=time.monotonic() - start)
        require(r["total_s"] <= limit, "P3 deadline exceeded")
        save(out / "report.json", r)
        print(r["decision"], sha(out / "report.json"))
    except BaseException as exc:
        save(out / "interrupted.json", {"error": repr(exc), "elapsed_s": time.monotonic() - start})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "snapshot",
        "screen",
        "selection",
        "stable-address",
        "lm-screen",
        "lm-ranks",
        "direct-fit",
        "direct-panel",
        "site-scale",
        "h2-ridge",
        "h2-assignment",
        "h2-interference",
        "h2-sensitivity",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    execute(parser.parse_args())
