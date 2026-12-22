"""One frozen 3B text baseline screen with a parent-enforced deadline."""

import argparse
import faulthandler
import json
import multiprocessing
import shutil
import time
from pathlib import Path

import torch

from ..bench import require
from ..interference.inputs import sources
from ..stage0 import Qwen2TokenizerFast, libraries, load_model, save, sha
from ..stage1 import Progress, stage_backbone
from ..stage2_fresh.inputs import digest
from ..stage2_trace.protocol import LIMIT
from .experiment import run
from .inputs import START, build
from .protocol import BASE, COMPLETION, DATA, PLAN, admit_completion
from .snapshot import MODEL, snapshot


def worker(args, deadline):
    out = args.out
    log = Progress(out)
    require(shutil.disk_usage(out).free > 1024**3, "need 1 GiB free")
    last, fresh, inter, repl = admit_completion(args)
    require(libraries() == last["libraries"], "library drift")
    require(
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == last["device"]
        and torch.version.cuda == last["cuda"],
        "GB10 environment changed",
    )
    log.event("snapshot", "start")
    with snapshot(args.snapshot) as folder:
        log.event("snapshot", "verified")
        tok = Qwen2TokenizerFast.from_pretrained(folder, local_files_only=True)
        manifest, _ = log.measure("inputs", build, tok, fresh, inter, repl)
        require(digest(manifest) == DATA, "3B manifest drift")
        save(out / "manifest.json", manifest)
        torch.manual_seed(102)
        torch.set_float32_matmul_precision("highest")
        torch.cuda.reset_peak_memory_stats()
        free, total = torch.cuda.mem_get_info()
        save(
            out / "plan.json",
            {
                "completion_sha256": COMPLETION,
                "protocol_sha256": PLAN,
                "base": BASE,
                "source": sources("stage2_3b"),
                "split": "train",
                "screen_start": START,
                "validation_start": START + 128,
                "data_sha256": DATA,
                "model_sha256": digest(MODEL),
                "device": last["device"],
                "cuda": last["cuda"],
                "libraries": last["libraries"],
                "model": MODEL,
                "timeout_s": LIMIT,
                "updates": 0,
                "free": free,
                "total": total,
            },
        )
        base, _ = log.measure("load", load_model, folder)
    model, staging = stage_backbone(base.eval().requires_grad_(False), log)
    require(
        model.dtype == torch.bfloat16
        and model.config._attn_implementation == "sdpa"
        and model.config.num_key_value_heads == 2
        and len(model.model.layers) == 36
        and model.config.hidden_size == 2048
        and model.config.num_attention_heads == 16
        and model.config.vocab_size == 151936
        and sum(t.numel() for t in model.parameters()) == 3085938688,
        "backbone drift",
    )
    result = run(model, manifest, out, log, deadline)
    torch.cuda.synchronize()
    result["staging"] = staging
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
        require(r["total_s"] <= LIMIT, "3B screen timeout")
        save(out / "report.json", r)
        print(r["decision"], sha(out / "report.json"))
    except BaseException as exc:
        save(out / "interrupted.json", {"error": repr(exc), "elapsed_s": time.monotonic() - start})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "snapshot",
        "site-scale",
        "completion-run",
        "conditional-run",
        "format-run",
        "composition",
        "replication",
        "intermediate",
        "fresh",
        "h2",
        "out",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    execute(parser.parse_args())
