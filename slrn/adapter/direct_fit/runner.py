"""Fit diagnostic direct-value projections on the pinned training histories."""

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
from ..interference.inputs import SELECTION, load, sources
from ..interference.inputs import admit as selection_receipt
from ..lm_ranks.runner import LM
from ..lm_ranks.runner import admit as admit_screen
from ..lm_read.inputs import LIMITS, STABLE, datasets, stable
from ..lm_read.inputs import receipt as read_receipt
from ..s1_data import SEEDS
from ..s1_model import tap
from ..stage0 import Qwen2TokenizerFast, load_model, save, sha, verify
from ..stage1 import Progress, stage_backbone
from .experiment import generate

LIMIT = 1200
RANKS = "46e5d919ff7fc6764a1b474bb5eff873f06033caea8f0a2624814f4618940fa2"


def admit(root, common):
    r, p = read_receipt(root, RANKS)
    require(
        p["common"] == common
        and p["source"] == sources("lm_ranks")
        and p["lm_sha256"] == r["lm_sha256"] == LM
        and r["decision"] == "stop_for_review"
        and r["updates"] == 0
        and r["questions"] == 4096
        and r["changed"] == 4088
        and r["calibration_questions"] == 512
        and len(r["files"]) == 5
        and all(
            r[k]
            for k in (
                "diagnostic_only",
                "indexed_replay",
                "offsets_sealed",
                "gates_reproduced",
                "frozen",
            )
        ),
        "unexpected rank receipt",
    )


def worker(args):
    out = args.out
    log = Progress(out)
    receipt, _ = log.measure("screen_input", screen_receipt, args.screen)
    files, _ = log.measure("selection", selection_receipt, args.selection, receipt)
    old, _ = log.measure("stable", stable, args.stable_address, files)
    verify(args.snapshot, "1.5", False)
    tok = Qwen2TokenizerFast.from_pretrained(args.snapshot, local_files_only=True)
    (sets, writers, data), _ = log.measure("plan", datasets, tok, old)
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
    common = {
        "data": data,
        "source": sources("lm_read"),
        "baseline": receipt["metadata"]["source"],
        "libraries": receipt["metadata"]["libraries"],
        "screen_sha256": SCREEN,
        "selection_sha256": SELECTION,
        "stable_sha256": STABLE,
        "device": receipt["device"],
        "cuda": receipt["cuda"],
        "heads": {a: receipt["arms"][a]["weights_sha256"] for a in ARMS},
        "state_bytes": 65536,
        "parameters": 196608,
        "steps": 118,
        "seed": 61,
        "layer": 14,
        "ridge": 1 / 16,
        "resamples": 10000,
        "spaces": ["restricted", "full"],
        "limits": LIMITS,
    }
    (previous, expected), _ = log.measure("lm_input", admit_screen, args.lm_screen)
    require(common == expected, "LM common plan drift")
    log.measure("rank_input", admit, args.lm_ranks, common)
    save(
        out / "plan.json",
        {
            "common": common,
            "lm_sha256": LM,
            "ranks_sha256": RANKS,
            "source": sources("direct_fit"),
            "timeout_s": LIMIT,
            "updates": 354,
            "fit": "privileged_direct",
            "scale": "fixed from ridge screen",
            "order": list(ARMS),
            "dev_passes": 40,
            "checkpoints": [0, 59, 118],
            "diagnostic_only": True,
            "seed": 65,
            "draws": 10000,
        },
    )
    log.measure("weights", verify, args.snapshot, "1.5", True)
    base, _ = log.measure("load", load_model, args.snapshot)
    model, staging = stage_backbone(base.eval().requires_grad_(False), log)
    require(
        model.dtype == torch.bfloat16
        and model.config._attn_implementation == "sdpa"
        and tap(model) == 14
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
    values = torch.tensor(data["manifest"]["values"], device=model.device)
    result = generate(
        model,
        heads,
        probes,
        old,
        sets,
        writers,
        values,
        out,
        log,
        previous,
        args.lm_screen,
        args.lm_ranks,
    )
    torch.cuda.synchronize()
    require(
        result["updates"] == 354
        and all(a["steps"] == 118 for a in result["arms"].values())
        and result["dev_passes"] == 40
        and result["train_questions"] == 15104
        and result["calibration_questions"] == 512
        and result["changed"] == 4088
        and result["questions"] == 4096,
        "unexpected workload",
    )
    result.update(
        lm_sha256=LM,
        ranks_sha256=RANKS,
        plan_sha256=sha(out / "plan.json"),
        staging=staging,
        free_before=free,
        total_memory=total,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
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
            for root in (
                args.snapshot,
                args.screen,
                args.selection,
                args.stable_address,
                args.lm_screen,
                args.lm_ranks,
            )
            if root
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
                raise TimeoutError("direct fit deadline exceeded")
            require(proc.exitcode == 0, f"worker rc {proc.exitcode}")
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()
            log.event("worker", "exit", rc=proc.exitcode)
        path = out / "completed.json"
        r = json.loads(path.read_text())
        r.update(completed_sha256=sha(path), total_s=time.monotonic() - start)
        require(r["total_s"] <= limit, "direct fit deadline exceeded")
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
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    execute(parser.parse_args())
