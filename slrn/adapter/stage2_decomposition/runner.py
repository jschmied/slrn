"""Two matched component tasks under one parent deadline."""

import argparse
import faulthandler
import gc
import json
import multiprocessing
import shutil
import time
import weakref
from pathlib import Path

import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..stage0 import Qwen2TokenizerFast, libraries, save, sha
from ..stage1 import Progress
from ..stage2_3b.snapshot import snapshot
from ..stage2_composition.experiment import fingerprint
from ..stage2_fresh.inputs import digest
from ..stage2_task_search.experiment import verify
from ..stage2_task_search.protocol import ROOT, STATES, small_snapshot
from ..stage2_task_search.runner import stage
from ..stage2_trace.protocol import LIMIT
from .experiment import collect, screen
from .inputs import build
from .metrics import metadata, paired, recount, validate_grid
from .protocol import BASE, COMBINED, DATA, PLAN, admit


def run(panel, load, out, log, deadline):
    files = {k: sha(out / k) for k in ("manifest.json", "plan.json")}
    results = []
    states = {}
    for p, size in enumerate(("1.5", "3")):
        require(time.monotonic() < deadline, "model change deadline")
        model, staging = load(size)
        initial = fingerprint(model, {}, {})
        require(initial[1] == STATES[size], "initial state drift")
        key = f"initial-{size}.json"
        save(out / key, {"state_sha256": initial[1], "staging": staging})
        files[key] = sha(out / key)
        require(
            panel["models"][p] == size and time.monotonic() < deadline, "model order or deadline"
        )
        verify(out, files)
        results.append(screen(model, panel, out, log, deadline, files, p))
        require(fingerprint(model, {}, {}) == initial, "frozen state changed")
        states[size] = {"state_sha256": initial[1], "peak": peaks(model.device), "staging": staging}
        released = weakref.ref(model)
        del model
        gc.collect()
        require(released() is None, "model still live")
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    verify(out, files)
    for p, result in enumerate(results):
        seal = json.loads((out / f"selection-{p}.json").read_text())
        data = collect(out, p)
        require(
            recount(panel, data) == result == seal["result"]
            and seal["model"] == panel["models"][p]
            and len(seal["budgets"]) == len(seal["logits_sha256"]) == 48
            and all(b["admitted"] for b in seal["budgets"]),
            "recount drift",
        )
    return {
        "decision": "stop_for_review",
        "interpretation": "forced_choice_only",
        "paired": paired(results),
        "results": results,
        "states": states,
        "frozen": True,
        "updates": 0,
        "teacher_calls": 0,
        "plan_sha256": files.pop("plan.json"),
        "files": files,
    }


def worker(args, deadline):
    out = args.out
    log = Progress(out)
    require(shutil.disk_usage(out).free > 1024**3, "need 1 GiB free")
    prev, *inputs = admit(args)
    require(
        libraries() == prev["libraries"]
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == prev["device"]
        and torch.version.cuda == prev["cuda"],
        "GB10 environment changed",
    )
    torch.manual_seed(123)
    torch.set_float32_matmul_precision("highest")
    with small_snapshot(args.snapshot) as folder:
        tok = Qwen2TokenizerFast.from_pretrained(folder, local_files_only=True)
        manifest, _ = log.measure("inputs", build, tok, *inputs)
        require(digest(manifest) == DATA, "task manifest drift")
        validate_grid(manifest, metadata(manifest["cases"]))
        save(out / "manifest.json", manifest)
        save(
            out / "plan.json",
            {
                "base": BASE,
                "protocol_sha256": PLAN,
                "data_sha256": DATA,
                "forced_choice_sha256": COMBINED,
                "deck_seeds": [124, 125, 126],
                "bootstrap_seed": 127,
                "draws": 100000,
                "cell_threshold": 41,
                "source": {str(f.relative_to(ROOT)): sha(f) for f in sorted(ROOT.rglob("*.py"))},
                "models": prev["models"],
                "expected_states": STATES,
                "timeout_s": LIMIT,
                "split": "dev",
                "seed": 123,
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

        require(
            digest(json.loads((out / "manifest.json").read_text())) == DATA, "saved input drift"
        )
        result = run(manifest, load, out, log, deadline)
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
        require(r["total_s"] <= LIMIT, "decomposition timeout")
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
        "task-search",
        "compass",
        "writer-position",
        "independent-writer",
        "writer-moments",
        "forced-choice",
        "replication",
        "intermediate",
        "fresh",
        "h2",
        "out",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    execute(parser.parse_args())
