"""One offline text-only search with a single parent-enforced deadline."""

import argparse
import faulthandler
import gc
import json
import multiprocessing
import shutil
import time
from pathlib import Path

import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..stage0 import PINS, Qwen2TokenizerFast, libraries, load_model, save, sha
from ..stage1 import Progress, stage_backbone
from ..stage2_3b.snapshot import MODEL, snapshot
from ..stage2_composition.experiment import fingerprint
from ..stage2_fresh.inputs import digest
from ..stage2_trace.protocol import LIMIT
from .experiment import collect, screen, verify
from .inputs import build
from .metrics import recount
from .protocol import BASE, DATA, PILOT, PLAN, ROOT, STATES, VP, admit, small_snapshot


def stage(folder, size, log):
    base, _ = log.measure("load", load_model, folder, size=size)
    model, staging = stage_backbone(base.eval().requires_grad_(False), log)
    config = model.config
    shape = (len(model.model.layers), config.hidden_size, config.num_attention_heads)
    require(
        shape == ((28, 1536, 12) if size == "1.5" else (36, 2048, 16))
        and config.num_key_value_heads == 2
        and config.vocab_size == 151936
        and config._attn_implementation == "sdpa"
        and model.dtype == torch.bfloat16
        and model.model.embed_tokens.weight is model.lm_head.weight,
        "model drift",
    )
    return model, staging


def search(panels, load, out, log, deadline):
    files = {k: sha(out / k) for k in ("manifest.json", "plan.json")}
    results = []
    states = {}
    for size in ("1.5", "3"):
        require(time.monotonic() < deadline, "model change deadline")
        model, staging = load(size)
        initial = fingerprint(model, {}, {})
        require(initial[1] == STATES[size], "initial state drift")
        key = f"initial-{size}.json"
        save(out / key, {"state_sha256": initial[1], "staging": staging})
        files[key] = sha(out / key)
        for _ in range(2):
            p = len(results)
            panel = panels[p]
            require(
                time.monotonic() < deadline
                and panel["panel"] == p
                and panel["model"] == size
                and panel["task"] == ("compass" if p % 2 else "path"),
                "panel order or deadline",
            )
            verify(out, files)
            result = screen(model, panel, out, log, deadline, files)
            results.append(result)
            if result["passed"]:
                break
        require(fingerprint(model, {}, {}) == initial, "frozen state changed")
        states[size] = {"state_sha256": initial[1], "peak": peaks(model.device), "staging": staging}
        del model
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        if results[-1]["passed"]:
            break
    verify(out, files)
    for p, result in enumerate(results):
        seal = json.loads((out / f"selection-{p}.json").read_text())
        require(seal["result"] == result == recount(panels[p], collect(out, p)), "decision drift")
    passed = results[-1]["passed"]
    return {
        "decision": "stop_for_review",
        "interpretation": "nomination_only" if passed else "no_pass",
        "nominated": len(results) - 1 if passed else None,
        "skipped": list(range(len(results), 4)),
        "results": results,
        "states": states,
        "frozen": True,
        "teacher_calls": 0,
        "updates": 0,
        "plan_sha256": files.pop("plan.json"),
        "files": files,
    }


def worker(args, deadline):
    out = args.out
    log = Progress(out)
    require(shutil.disk_usage(out).free > 1024**3, "need 1 GiB free")
    prev, fresh, inter, repl = admit(args)
    require(
        libraries() == prev["libraries"]
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == prev["device"]
        and torch.version.cuda == prev["cuda"],
        "GB10 environment changed",
    )
    torch.manual_seed(107)
    torch.set_float32_matmul_precision("highest")
    with small_snapshot(args.snapshot) as folder:
        tok = Qwen2TokenizerFast.from_pretrained(folder, local_files_only=True)
        manifest, _ = log.measure("inputs", build, tok, fresh, inter, repl)
        require(digest(manifest) == DATA, "task manifest drift")
        save(out / "manifest.json", manifest)
        save(
            out / "plan.json",
            {
                "base": BASE,
                "protocol_sha256": PLAN,
                "data_sha256": DATA,
                "value_position_sha256": VP,
                "pilot_sha256": PILOT,
                "source": {str(f.relative_to(ROOT)): sha(f) for f in sorted(ROOT.rglob("*.py"))},
                "models": {"1.5": PINS["1.5"], "3": MODEL},
                "expected_states": STATES,
                "timeout_s": LIMIT,
                "split": "dev",
                "seed": 107,
                "device": prev["device"],
                "cuda": prev["cuda"],
                "libraries": prev["libraries"],
            },
        )

        def load(size):
            torch.cuda.reset_peak_memory_stats()
            if size == "1.5":
                return stage(folder, size, log)
            with snapshot(args.snapshot_3b) as large:
                return stage(large, size, log)

        result = search(manifest["panels"], load, out, log, deadline)
    torch.cuda.synchronize()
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
        require(r["total_s"] <= LIMIT, "task search timeout")
        save(out / "report.json", r)
        require(time.monotonic() - start <= LIMIT, "output deadline")
        print(r["decision"], sha(out / "report.json"))
    except BaseException as exc:
        save(out / "interrupted.json", {"error": repr(exc), "elapsed_s": time.monotonic() - start})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "snapshot",
        "site-scale",
        "snapshot-3b",
        "pilot-3b",
        "single-fact",
        "value-position",
        "replication",
        "intermediate",
        "fresh",
        "h2",
        "out",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    execute(parser.parse_args())
