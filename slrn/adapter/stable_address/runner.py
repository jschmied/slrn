"""One bounded frozen-backbone shared-address diagnostic on the Stage 1 development split."""

import argparse
import faulthandler
import json
import multiprocessing
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ..addressing.inputs import SCREEN, development, load_head, screen_receipt
from ..addressing.polarity import ARMS
from ..bench import require
from ..interference.inputs import SELECTION, admit, load, sources
from ..s1_data import BATCH, SEEDS
from ..s1_model import tap
from ..selection.data import SIDES, cache, extract
from ..stage0 import Qwen2TokenizerFast, load_model, save, sha, verify
from ..stage1 import EXTENDED_SHA, MANIFEST_SHA, Progress, stage_backbone
from ..write_order.inputs import PRIOR, admit_prior
from ..write_order.states import RIDGE
from .inputs import ORDER, addresses, admit_order, prepare
from .metrics import summarize
from .panel import panel

LIMIT = 480


def generate(model, heads, probes, previous, prior, order, writers, dev, out, log):
    modules = [model, *heads.values()]
    require(
        all(not m.training and all(not p.requires_grad for p in m.parameters()) for m in modules),
        "trainable backbone or head",
    )

    def versions():
        return [p._version for m in modules for p in m.parameters()]

    def tensors(node):
        for v in node.values():
            if isinstance(v, dict):
                yield from tensors(v)
            else:
                yield v

    params = list(tensors(probes))
    require(all(not p.requires_grad for p in params), "trainable probes")
    probe_versions = [p._version for p in params]
    initial = versions()
    dev_features, _ = log.measure("dev_cache", cache, model, dev, SIDES, log)
    size = sum(x.nbytes for x in dev_features.values())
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
    keys, _ = log.measure("addresses", addresses, model, probes["address"], writers)
    (data, drift, prior_drift, order_drift), _ = log.measure(
        "evaluate", panel, dev_features, dev, heads, probes, previous, prior, order, keys, log
    )
    require(np.array_equal(data["index"], [c.index for c in dev]), "dev order")
    with (out / "scores.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    # Make the saved receipt the source of truth for all reported limits.
    with np.load(out / "scores.npz", allow_pickle=False) as archive:
        saved = dict(archive)
    require(
        saved.keys() == data.keys() and all(np.array_equal(saved[k], v) for k, v in data.items()),
        "score archive drift",
    )
    result, _ = log.measure("summarize", summarize, saved)
    require(
        versions() == initial
        and [p._version for p in params] == probe_versions
        and all(p.grad is None for m in modules for p in m.parameters()),
        "frozen parameters changed",
    )
    result.update(
        frozen=True,
        cache_bytes=size,
        address_bytes=keys.nbytes,
        order_drift=order_drift,
        order_reproduced=True,
        address_invariant=True,
        controls_checked=True,
        label_invariant=True,
        audit_positions=audit_positions,
        updates=0,
        anchor_drift=drift,
        interference_drift=prior_drift,
        interference_reproduced=True,
        anchor_reproduced=True,
        questions=int(data["y"].size),
        changed=int((data["y"] != data["z"]).sum()),
        files={"scores.npz": sha(out / "scores.npz")},
    )
    return result


def worker(snapshot, screen, selection, interference, write_order, out):
    log = Progress(out)
    receipt, _ = log.measure("screen", screen_receipt, screen)
    artifacts, _ = log.measure("selection", admit, selection, receipt)
    (prior, prior_files), _ = log.measure(
        "interference_input", admit_prior, interference, artifacts
    )
    (order, order_files), _ = log.measure("order_input", admit_order, write_order, prior_files)
    verify(snapshot, "1.5", False)
    tok = Qwen2TokenizerFast.from_pretrained(snapshot, local_files_only=True)
    m = receipt["metadata"]["manifest"]
    (dev, _), _ = log.measure("plan", development, tok, m)
    (writers, writer_meta), _ = log.measure("writer_plan", prepare, tok, dev)
    require(
        writer_meta["sha256"] == "ea5e20d1c680ad2727370461148cf58df5d3ca926d398a65eae33f690adc20f3"
        and writer_meta["positions"] == 197202
        and writer_meta["padded"] == 206848
        and writer_meta["audit_positions"] == 6176,
        "unexpected address workload",
    )
    for c in dev:
        row = c.row
        for side, seq in (("original", row.original), ("wrong", c.wrong()), ("edited", row.edited)):
            require(
                len(seq) == len(row.original)
                and all(
                    seq[row.writes[q]] == m["values"][label]
                    for q, label in zip(c.history.queries, c.targets(side), strict=True)
                ),
                "label alignment",
            )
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
        "source": sources(
            "addressing", "selection", "interference", "write_order", "stable_address"
        ),
        "selection_sha256": SELECTION,
        "selection_files": artifacts,
        "interference_sha256": PRIOR,
        "interference_files": prior_files,
        "order_sha256": ORDER,
        "order_files": order_files,
        "writer": writer_meta,
        "ridge": RIDGE,
        "state_bytes": {
            "fixed": 65536,
            "delta": 65536,
            "quadratic": 4227072,
            "reverse": 65536,
            "ridge": 65536,
            "centered": 4227072,
            "shared_add": 65536,
            "shared_ridge": 65536,
        },
        "updates": 0,
        "gain_lower_min": 0.20,
        "device": receipt["device"],
        "cuda": receipt["cuda"],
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
    (probes, previous), _ = log.measure("probes", load, selection, model.device)
    result = generate(model, heads, probes, previous, prior, order, writers, dev, out, log)
    torch.cuda.synchronize()
    require(
        result["updates"] == 0
        and result["audit_positions"] == 7298
        and result["cache_bytes"] == 163577856
        and result["address_bytes"] == 4194304
        and result["questions"] == 4096
        and result["changed"] == 4088,
        "unexpected workload",
    )
    result.update(
        plan_sha256=sha(out / "plan.json"),
        screen_sha256=SCREEN,
        selection_sha256=SELECTION,
        interference_sha256=PRIOR,
        order_sha256=ORDER,
        writer=writer_meta,
        staging=staging,
        free_before=free,
        total_memory=total,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    save(out / "completed.json", result)


def guarded(snapshot, screen, selection, interference, write_order, out):
    with (out / "worker-stack.log").open("x") as f:
        faulthandler.dump_traceback_later(LIMIT - 60, file=f)
        try:
            worker(snapshot, screen, selection, interference, write_order, out)
        finally:
            faulthandler.cancel_dump_traceback_later()


def execute(snapshot, screen, selection, interference, write_order, out):
    start = time.monotonic()
    require(
        all(
            not out.resolve().is_relative_to(root.resolve())
            for root in (screen, snapshot, selection, interference, write_order)
        ),
        "output must be outside input directories",
    )
    out.mkdir(parents=True, exist_ok=False)
    log = Progress(out)
    try:
        proc = multiprocessing.get_context("spawn").Process(
            target=guarded, args=(snapshot, screen, selection, interference, write_order, out)
        )
        log.event("worker", "start", limit_s=LIMIT)
        proc.start()
        try:
            proc.join(max(0, LIMIT - (time.monotonic() - start)))
            if proc.is_alive():
                raise TimeoutError("stable-address deadline exceeded")
            require(proc.exitcode == 0, f"stable-address worker rc {proc.exitcode}")
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()
            log.event("worker", "exit", rc=proc.exitcode)
        path = out / "completed.json"
        result = json.loads(path.read_text())
        result.update(completed_sha256=sha(path), total_s=time.monotonic() - start)
        require(result["total_s"] <= LIMIT, "stable-address deadline exceeded")
        save(out / "report.json", result)
        print(result["decision"], sha(out / "report.json"))
    except BaseException as exc:
        save(out / "interrupted.json", {"error": repr(exc), "elapsed_s": time.monotonic() - start})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "screen", "selection", "interference", "write-order", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    execute(
        args.snapshot, args.screen, args.selection, args.interference, args.write_order, args.out
    )
