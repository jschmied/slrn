"""One bounded offline development diagnostic on the four frozen 2M heads."""

import argparse
import faulthandler
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import torch

from ..bench import require
from ..s1_data import BATCH, SEEDS, batches
from ..s1_model import CANDIDATES, tap
from ..stage0 import Qwen2TokenizerFast, load_model, save, sha, verify
from ..stage1 import Progress, stage_backbone
from .inputs import ROUTES, SCREEN, SIDES, development, load_head, screen_receipt
from .metrics import combine, margins, summarize
from .readout import measure

LIMIT = 480


def controls(data):
    identity = np.eye(16)[data["target"]]
    repeated = np.broadcast_to(identity.mean(1, keepdims=True), identity.shape)
    require(
        np.all(margins(identity, data)["top_share"] == 1)
        and np.all(margins(repeated, data)["center_stronger"] == 0),
        "slot controls",
    )


def evaluate(model, cases, lengths, heads, predictions, values, out, log):
    modules = [model, *heads.values()]
    require(set(heads) == set(CANDIDATES) and all(not m.training for m in modules), "invalid heads")

    def versions():
        return [p._version for m in modules for p in m.parameters()]

    initial = versions()
    ids = torch.tensor(values, device=model.device)
    chunks, hashes = [], {}
    for i, group in enumerate(batches(cases)):
        start = i * BATCH
        data, _ = log.measure(
            "measure",
            measure,
            model,
            group,
            lengths[start : start + BATCH],
            heads,
            predictions,
            ids,
            start,
            batch=i,
        )
        controls(data)
        path = out / f"batch-{i:02}.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
        hashes[path.name] = sha(path)
        log.event("archive", "done", batch=i, sha256=hashes[path.name])
        chunks.append(data)
    joined = combine(chunks)
    require([c.index for c in cases] == joined["index"].tolist(), "case order")
    arms = {}
    for arm in CANDIDATES:
        result, _ = log.measure("summary", summarize, joined, arm, values, arm=arm)
        save(out / f"{arm}.json", result)
        hashes[arm + ".json"] = sha(out / f"{arm}.json")
        arms[arm] = result
    require(
        versions() == initial
        and all(p.grad is None and not p.requires_grad for m in modules for p in m.parameters()),
        "unfrozen parameters",
    )
    return {
        "arms": arms,
        "files": hashes,
        "frozen": True,
        "controls": True,
        "changed": int((joined["y"] != joined["z"]).sum()),
        "questions": int(joined["y"].size),
        "batches": len(chunks),
    }


def worker(snapshot, screen, out):
    log = Progress(out)
    r, _ = log.measure("screen", screen_receipt, screen)
    manifest = r["metadata"]["manifest"]
    verify(snapshot, "1.5", False)
    tok = Qwen2TokenizerFast.from_pretrained(snapshot, local_files_only=True)
    (cases, lengths), _ = log.measure("dev", development, tok, manifest)
    require(
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == r["device"]
        and torch.version.cuda == r["cuda"],
        "screen device drift",
    )
    torch.manual_seed(SEEDS["train"])
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    meta = {
        "screen_sha256": SCREEN,
        "baseline": r["metadata"]["source"],
        "source": {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "libraries": r["metadata"]["libraries"],
        "device": r["device"],
        "cuda": r["cuda"],
        "dev": manifest["data"]["dev"],
        "routes": ROUTES,
        "histories": SIDES,
        "donor_order": manifest["donor_order"],
        "bootstrap_seed": SEEDS["bootstrap"],
        "resamples": 10000,
        "timeout_s": LIMIT,
        "heads": {
            arm: {
                "weights_sha256": a["weights_sha256"],
                "predictions_sha256": a["predictions_sha256"],
                "scale": a["init"]["scale"],
            }
            for arm, a in r["arms"].items()
        },
    }
    save(out / "plan.json", meta)
    log.measure("weights", verify, snapshot, "1.5", True)
    base, _ = log.measure("load", load_model, snapshot)
    model, staging = stage_backbone(base.eval().requires_grad_(False), log)
    require(
        model.dtype == torch.bfloat16
        and model.config._attn_implementation == "sdpa"
        and tap(model) == 14
        and model.config.hidden_size == 1536
        and model.config.num_attention_heads == 12,
        "unexpected backbone",
    )
    heads, pred = {}, {}
    for arm in CANDIDATES:
        (heads[arm], pred[arm]), _ = log.measure(
            "head", load_head, screen, model, arm, r["arms"][arm], arm=arm
        )
    result = evaluate(model, cases, lengths, heads, pred, manifest["values"], out, log)
    torch.cuda.synchronize()
    require(
        result["changed"] == 4088 and result["questions"] == 4096 and result["batches"] == 32,
        "incomplete run",
    )
    result.update(
        decision="stop_for_review",
        plan_sha256=sha(out / "plan.json"),
        screen_sha256=SCREEN,
        staging=staging,
        free_before=free,
        total_memory=total,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    save(out / "completed.json", result)


def guarded(snapshot, screen, out):
    with (out / "worker-stack.log").open("x") as f:
        faulthandler.dump_traceback_later(LIMIT - 60, file=f)
        try:
            worker(snapshot, screen, out)
        finally:
            faulthandler.cancel_dump_traceback_later()


def execute(snapshot, screen, out):
    start = time.monotonic()
    require(
        all(not out.resolve().is_relative_to(root.resolve()) for root in (screen, snapshot)),
        "output must be outside the snapshot and screen",
    )
    out.mkdir(parents=True, exist_ok=False)
    log = Progress(out)
    try:
        proc = multiprocessing.get_context("spawn").Process(
            target=guarded, args=(snapshot, screen, out)
        )
        log.event("worker", "start", limit_s=LIMIT)
        proc.start()
        try:
            proc.join(max(0, LIMIT - (time.monotonic() - start)))
            if proc.is_alive():
                raise TimeoutError("addressing deadline exceeded")
            require(proc.exitcode == 0, f"addressing worker rc {proc.exitcode}")
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()
            log.event("worker", "exit", rc=proc.exitcode)
        path = out / "completed.json"
        result = json.loads(path.read_text())
        result.update(completed_sha256=sha(path), total_s=time.monotonic() - start)
        require(result["total_s"] <= LIMIT, "addressing deadline exceeded")
        save(out / "report.json", result)
        print(result["decision"], sha(out / "report.json"))
    except BaseException as exc:
        save(out / "interrupted.json", {"error": repr(exc), "elapsed_s": time.monotonic() - start})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "screen", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    execute(args.snapshot, args.screen, args.out)
