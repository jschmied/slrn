"""One bounded frozen-backbone selection diagnostic on the Stage 1 development split."""

import argparse
import faulthandler
import json
import multiprocessing
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ..addressing.inputs import SCREEN, load_head, screen_receipt
from ..addressing.polarity import ARMS
from ..bench import require
from ..s1_data import BATCH, SEEDS
from ..s1_model import tap
from ..stage0 import Qwen2TokenizerFast, load_model, save, sha, verify
from ..stage1 import EXTENDED_SHA, MANIFEST_SHA, Progress, stage_backbone
from .data import SIDES, cache, datasets, extract
from .experiment import evaluate, fit
from .metrics import summarize
from .probes import EPOCHS, RIDGE

LIMIT = 480


def generate(model, heads, train, dev, out, log):
    modules = [model, *heads.values()]
    require(
        all(not m.training and all(not p.requires_grad for p in m.parameters()) for m in modules),
        "trainable backbone or head",
    )

    def versions():
        return [p._version for m in modules for p in m.parameters()]

    initial = versions()
    train_names = {name for c in train for name, _ in c.history.keys}
    require(train_names.isdisjoint(name for c in dev for name, _ in c.history.keys), "name leakage")
    training, _ = log.measure("train_cache", cache, model, train, ("original",), log)
    probes, _ = log.measure("fit", fit, training, heads, train, out, log)
    # First access to dev activations follows the serialized train-only fits.
    dev_features, _ = log.measure("dev_cache", cache, model, dev, SIDES, log)
    size = sum(x.nbytes for group in (training, dev_features) for x in group.values())
    del training
    group = dev[:BATCH]
    perm = [1, 0, *range(2, BATCH)]
    # Reorder predecessors and substitute edited prefixes. The isolated suffix
    # must reproduce its original features and all pre-value taps up to the
    # changed record must be causal.
    alternate = [replace(c, row=replace(c.row, original=c.row.edited)) for c in group]
    repeat = extract(model, [alternate[i] for i in perm], ("original",))
    require(
        torch.equal(repeat["query"], dev_features["query"][perm])
        and torch.equal(repeat["original"], dev_features["edited"][perm]),
        "suffix or lower predecessor drift",
    )
    edits = torch.tensor([c.history.queries[c.row.change] for c in dev], device=model.device)
    before = torch.arange(16, device=model.device)[None, :] <= edits[:, None]
    require(
        torch.equal(dev_features["original"][:, 0][before], dev_features["edited"][:, 0][before]),
        "pre-value tap saw future edit",
    )
    audit_positions = sum(len(c.row.edited) + sum(map(len, c.row.suffixes)) for c in group)
    data, _ = log.measure("evaluate", evaluate, dev_features, dev, heads, probes)
    require(np.array_equal(data["index"], [c.index for c in dev]), "dev order")
    with (out / "scores.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    result, _ = log.measure("summarize", summarize, data)
    require(
        versions() == initial and all(p.grad is None for m in modules for p in m.parameters()),
        "frozen parameters changed",
    )
    result.update(
        frozen=True,
        cache_bytes=size,
        controls_checked=True,
        label_invariant=True,
        audit_positions=audit_positions,
        updates=len((out / "steps.jsonl").read_text().splitlines()),
        questions=int(data["y"].size),
        changed=int((data["y"] != data["z"]).sum()),
        files={f: sha(out / f) for f in ("steps.jsonl", "scores.npz", "probes.safetensors")},
    )
    return result


def worker(snapshot, screen, out):
    log = Progress(out)
    receipt, _ = log.measure("screen", screen_receipt, screen)
    verify(snapshot, "1.5", False)
    tok = Qwen2TokenizerFast.from_pretrained(snapshot, local_files_only=True)
    (train, dev, m), _ = log.measure("plan", datasets, tok, receipt["metadata"]["manifest"])
    require(
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == receipt["device"]
        and torch.version.cuda == receipt["cuda"],
        "screen device drift",
    )
    torch.manual_seed(SEEDS["train"])
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    meta = {
        "screen_sha256": SCREEN,
        "train_manifest_sha256": MANIFEST_SHA,
        "screen_manifest_sha256": EXTENDED_SHA,
        "manifest": m,
        "baseline": receipt["metadata"]["source"],
        "libraries": receipt["metadata"]["libraries"],
        "source": {
            str(p.relative_to(Path(__file__).parents[1])): sha(p)
            for sub in ("selection", "addressing")
            for p in sorted((Path(__file__).parents[1] / sub).glob("*.py"))
        },
        "device": receipt["device"],
        "cuda": receipt["cuda"],
        "epochs": EPOCHS,
        "ridge": RIDGE,
        "timeout_s": LIMIT,
        "resamples": 10000,
        "heads": {a: receipt["arms"][a]["weights_sha256"] for a in ARMS},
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
    heads = {}
    for arm in ARMS:
        (heads[arm], _), _ = log.measure(
            "head", load_head, screen, model, arm, receipt["arms"][arm], arm=arm
        )
    result = generate(model, heads, train, dev, out, log)
    torch.cuda.synchronize()
    require(
        result["updates"] == 472
        and result["cache_bytes"] == 395575296
        and result["questions"] == 4096
        and result["changed"] == 4088,
        "unexpected workload",
    )
    result.update(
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
        "output must be outside input directories",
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
                raise TimeoutError("selection deadline exceeded")
            require(proc.exitcode == 0, f"selection worker rc {proc.exitcode}")
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()
            log.event("worker", "exit", rc=proc.exitcode)
        path = out / "completed.json"
        result = json.loads(path.read_text())
        result.update(completed_sha256=sha(path), total_s=time.monotonic() - start)
        require(result["total_s"] <= LIMIT, "selection deadline exceeded")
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
