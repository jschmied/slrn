"""Private GB10 preflight, language model screen and frozen word-order follow-up."""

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
from ..s1_data import SEEDS
from ..s1_model import tap
from ..stage0 import Qwen2TokenizerFast, load_model, save, sha, verify
from ..stage1 import Progress, stage_backbone
from .experiment import generate
from .inputs import LIMITS, STABLE, admit, datasets, stable, verify_pass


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
    previous = admit(args.mode, args.previous, args.receipt_sha256, common)
    if args.mode == "word-order":
        verify_pass(args.previous, previous, sets["dev"], data["manifest"]["values"])
    save(out / "plan.json", {"mode": args.mode, "previous": args.receipt_sha256, "common": common})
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
        args.mode,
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
        args.previous,
    )
    torch.cuda.synchronize()
    require(
        result["updates"] == (354 if args.mode == "screen" else 0)
        and result["changed"] == 4088
        and result["questions"] == 4096,
        "unexpected workload",
    )
    result.update(
        mode=args.mode,
        previous=args.receipt_sha256,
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
        faulthandler.dump_traceback_later(LIMITS[args.mode] - 60, file=f)
        try:
            worker(args)
        finally:
            faulthandler.cancel_dump_traceback_later()


def execute(args):
    out = args.out
    limit = LIMITS[args.mode]
    require(
        all(
            not out.resolve().is_relative_to(root.resolve())
            for root in (
                args.snapshot,
                args.screen,
                args.selection,
                args.stable_address,
                args.previous,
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
                raise TimeoutError("LM read deadline exceeded")
            require(proc.exitcode == 0, f"worker rc {proc.exitcode}")
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()
            log.event("worker", "exit", rc=proc.exitcode)
        path = out / "completed.json"
        r = json.loads(path.read_text())
        r.update(completed_sha256=sha(path), total_s=time.monotonic() - start)
        require(r["total_s"] <= limit, "LM read deadline exceeded")
        save(out / "report.json", r)
        print(r["decision"], sha(out / "report.json"))
    except BaseException as exc:
        save(out / "interrupted.json", {"error": repr(exc), "elapsed_s": time.monotonic() - start})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=LIMITS)
    for name in ("snapshot", "screen", "selection", "stable-address", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--receipt-sha256")
    args = parser.parse_args()
    if (args.previous is None) != (args.mode == "preflight") or (args.receipt_sha256 is None) != (
        args.mode == "preflight"
    ):
        parser.error("only screen and word-order require --previous and --receipt-sha256")
    execute(args)
