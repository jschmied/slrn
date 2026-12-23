"""Guard independent writer parity and cost measurement."""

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
from ..h2_ridge.protocol import admit_site
from ..interference.inputs import admit, load
from ..s1_model import tap
from ..stage0 import Qwen2TokenizerFast, libraries, load_model, save, sha, verify
from ..stage1 import Progress, stage_backbone
from ..stage2.runner import parent
from ..stage2_fresh.inputs import EXTENDED
from ..stage2_fresh.protocol import SCALE
from ..stage2_joint_readout.seals import atomic
from ..stage2_joint_readout.seals import verify as verify_files
from ..stage2_task_search.protocol import ROOT
from ..stage2_trace.protocol import LIMIT
from .audit import LIMITS
from .experiment import run
from .inputs import BASE, PANELS, PLAN, layout
from .inputs import admit as admit_inputs
from .writer import Writer


def worker(args, deadline):
    out = args.out
    log = Progress(out)
    require(shutil.disk_usage(out).free > 1024**3, "need 1 GiB free")
    require(
        sha(Path(__file__).resolve().parents[3] / "docs/adapter-stage2-batched-writer.md") == PLAN,
        "registration drift",
    )
    plan0, panels, pins = admit_inputs(args)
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

    torch.manual_seed(137)
    torch.set_float32_matmul_precision("highest")
    save(
        out / "plan.json",
        dict(
            base=BASE,
            protocol_sha256=PLAN,
            parents=pins,
            source={str(f.relative_to(ROOT)): sha(f) for f in sorted(ROOT.rglob("*.py"))},
            panels=list(PANELS),
            batch_size=16,
            batches=16,
            limits=LIMITS,
            reference_dot_atol=1e-5,
            order=["reference_first" if j % 2 == 0 else "candidate_first" for j in range(16)],
            warmups=1,
            timeout_s=LIMIT,
            reserve_s=30,
            updates=0,
            teacher_calls=0,
            **{
                k: plan0[k]
                for k in (
                    "model",
                    "model_sha256",
                    "device",
                    "cuda",
                    "libraries",
                    "common_sha256",
                    "probes_sha256",
                )
            },
        ),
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

    require(
        head.value.out_features == 128 and probes["COMMON"]["v_mean"].numel() == 128,
        "projection drift",
    )
    writer = Writer(model, head, probes, layout(tok))
    result = run(writer, panels, probes, out, log, deadline, staging)
    torch.cuda.synchronize()
    atomic(out / "result.json", result)


def guarded(args, deadline):
    with (args.out / "worker-stack.log").open("x") as f:
        faulthandler.dump_traceback_later(LIMIT - 60, file=f)
        try:
            worker(args, deadline)
        finally:
            faulthandler.cancel_dump_traceback_later()


def finish(out, deadline, rc):
    result = json.loads((out / "result.json").read_text())
    require(
        rc == 0
        and result["decision"] == "stop_for_review"
        and result["entries"] == 12288
        and result["queries"] == 6144,
        "completion",
    )
    verify_files(out, result["files"])
    result["files"]["result.json"] = sha(out / "result.json")
    report = dict(**result, worker_rc=rc, plan_sha256=sha(out / "plan.json"))
    report["completed_sha256"] = atomic(out / "completed.json", report)
    report["total_s"] = time.monotonic() - (deadline - LIMIT)
    require(time.monotonic() < deadline, "parent deadline")
    digest = atomic(out / "report.json", report)
    require(time.monotonic() < deadline, "report deadline")
    print(report["decision"], digest)


def interruption(out, deadline, rc, error):
    failed = []
    for f in sorted(out.glob("*-[0-9]*.json")):
        try:
            checks = json.loads(f.read_text()).get("checks")
            if checks and not (checks["candidate_ok"] and checks["reference_ok"]):
                failed.append(f.name)
        except (ValueError, OSError):
            continue
    info = {
        "decision": "stop_for_review",
        "status": "inconclusive",
        "parity": False,
        "error": repr(error),
        "worker_rc": rc,
        "failed_batches": failed,
        "elapsed_s": time.monotonic() - (deadline - LIMIT),
    }
    save(out / "interrupted.json", info)
    return info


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
