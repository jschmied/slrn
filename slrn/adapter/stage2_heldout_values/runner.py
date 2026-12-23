"""Offline GB10 runner for Stage 2 V1 held-out value-word check."""

import argparse
import faulthandler
import json
import multiprocessing
import shutil
import time
from pathlib import Path

import torch

from ..addressing.inputs import load_head
from ..bench import require
from ..interference.inputs import load as load_probes
from ..s1_model import tap
from ..stage0 import Qwen2TokenizerFast, libraries, load_model, save, sha, verify
from ..stage1 import Progress, stage_backbone
from ..stage2_fresh.inputs import digest
from ..stage2_joint_readout.seals import atomic
from .experiment import run
from .fit import FIT_SEED, STEPS
from .inputs import COUNTS, DEV_SEED, SHUFFLE_SEED, SPLIT_SEED, TRAIN_SEED, build
from .metrics import BOOTSTRAP_SEED, DRAWS, PRIMARY_TAIL
from .protocol import (
    ARMS,
    BASE,
    LIMIT,
    PLAN,
    PRIOR_LEDGER,
    RATIO,
    ROOT,
    SCREEN,
    SELECTION,
    SPLIT_SHA,
    UNION_SHA,
    WEIGHTED_READOUT,
    admit_parents,
)


def worker(args, deadline):
    out = args.out
    log = Progress(out)
    require(shutil.disk_usage(out).free > 1024**3, "need 1 GiB free")
    doc = Path(__file__).resolve().parents[3] / "docs/adapter-stage2-heldout-values.md"
    require(sha(doc) == PLAN, "registration drift")

    wr_plan, wr_manifest, screen, sel_files = admit_parents(args)
    require(libraries() == wr_plan["libraries"], "library drift")

    verify(args.snapshot, "1.5", False)
    tok = Qwen2TokenizerFast.from_pretrained(args.snapshot, local_files_only=True)
    require(
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == wr_plan["device"]
        and torch.version.cuda == wr_plan["cuda"],
        "GB10 environment changed",
    )

    (panels, manifest), _ = log.measure("inputs", build, tok, wr_manifest)
    data_sha = digest(manifest)
    save(out / "manifest.json", manifest)

    torch.manual_seed(FIT_SEED)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()

    plan_doc = {
        "base": BASE,
        "protocol_sha256": PLAN,
        "weighted_readout_sha256": WEIGHTED_READOUT,
        "screen_sha256": SCREEN,
        "selection_sha256": SELECTION,
        "common_sha256": screen["arms"]["COMMON"]["weights_sha256"],
        "probes_sha256": sel_files["probes.safetensors"],
        "prior_ledger_sha256": PRIOR_LEDGER,
        "split_sha256": SPLIT_SHA,
        "union_sha256": UNION_SHA,
        "data_sha256": data_sha,
        "counts": COUNTS,
        "arms": list(ARMS),
        "steps_per_fit": STEPS,
        "ratio": RATIO,
        "seeds": {
            "split": SPLIT_SEED,
            "train": TRAIN_SEED,
            "dev": DEV_SEED,
            "shuffle": SHUFFLE_SEED,
            "bootstrap": BOOTSTRAP_SEED,
            "fit": FIT_SEED,
        },
        "draws": DRAWS,
        "primary_tail": PRIMARY_TAIL,
        "source": {
            str(f.relative_to(ROOT)): sha(f)
            for f in sorted((ROOT / "stage2_heldout_values").rglob("*.py"))
        },
        "model": wr_plan["model"],
        "device": wr_plan["device"],
        "cuda": wr_plan["cuda"],
        "libraries": wr_plan["libraries"],
        "timeout_s": LIMIT,
        "free": free,
        "total": total,
    }
    save(out / "plan.json", plan_doc)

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
    probes, _ = load_probes(args.selection, model.device)
    require(head.value.out_features == 128, "width drift")

    result = run(model, head, probes, panels, manifest, out, log, deadline, staging)
    torch.cuda.synchronize()
    result["plan_sha256"] = sha(out / "plan.json")
    result["completed_sha256"] = atomic(out / "completed.json", result)
    log.event("worker", "completed", verdict=result["decision"]["verdict"])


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
        "verdict": "inconclusive",
    }
    save(out / "interrupted.json", failure)
    return failure


def finish(out, deadline, rc):
    comp_path = out / "completed.json"
    require(rc == 0 and comp_path.exists(), f"incomplete worker rc={rc}")
    report = json.loads(comp_path.read_text())
    report["completed_sha256"] = sha(comp_path)
    report["worker_rc"] = rc
    report["total_s"] = time.monotonic() - (deadline - LIMIT)
    require(time.monotonic() <= deadline, "parent deadline")
    digest_hex = atomic(out / "report.json", report)
    require(time.monotonic() <= deadline, "report deadline")
    print(report["decision"]["verdict"], digest_hex)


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
                raise TimeoutError("Stage 2 V1 deadline exceeded")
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
    for key in ("snapshot", "screen", "selection", "weighted-readout", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    execute(parser.parse_args())
