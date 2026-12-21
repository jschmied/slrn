"""Offline Stage 1. A bounded disposable preflight and a separately invoked seed-1 screen."""

import argparse
import faulthandler
import hashlib
import json
import math
import multiprocessing
import os
import platform
import time
from itertools import chain
from pathlib import Path

import numpy as np
import torch

from .bench import require
from .s1_check import check_arm, check_inputs
from .s1_data import CAP, EXTENDED_CAP, SEEDS, batches, plan
from .s1_fit import evaluate, labels, optimizer, screen, update
from .s1_model import CANDIDATES, DIAGNOSTICS, cache, calibrated, tap
from .stage0 import (
    DATA_SHA,
    PINS,
    Qwen2TokenizerFast,
    libraries,
    load_model,
    save,
    sha,
    source_hashes,
    verify,
)

MANIFEST_SHA = "463df316f3d355cf7ef65d5c23f6a3c539bc8d4907b0f1952a3d2677a588442a"
EXTENDED_SHA = "175233d5a1fd368fcef0de15aa5be19cf61086262ad42ebb2683f12e6b778bfd"
BUDGETS = {"500k": CAP, "2M": EXTENDED_CAP}
TIMEOUT = 300


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_manifest(manifest, cap):
    expected = {CAP: MANIFEST_SHA, EXTENDED_CAP: EXTENDED_SHA}
    require(
        cap in expected and manifest["cap"] == cap and digest(manifest) == expected[cap],
        "stage 1 manifest drift",
    )


def workload(data, cap=CAP):
    require(cap in (CAP, EXTENDED_CAP), "unregistered budget")
    # Four candidates each add a midpoint wrong-key and shuffled pass at 2M.
    passes = 33 if cap == EXTENDED_CAP else 25
    t, c, d = [data[k] for k in ("train", "calibration", "dev")]
    cache_size = sum(
        (x["histories"] * 32 * copies + x["padded_queries"]) * 3072
        + (x["padded_queries"] + x["labels"]) * 8
        for x, copies in ((t, 1), (c, 1), (d, 3))
    )

    def positions(p):
        return {
            "lower": sum(
                x[p + "writes"] * copies + x[p + "queries"]
                for x, copies in ((t, 1), (c, 1), (d, 3))
            ),
            "train": 6 * t[p + "queries"],
            "evaluate": passes * d[p + "queries"],
        }

    return {"cache_bytes": cache_size, "positions": positions(""), "padded": positions("padded_")}


class Progress:
    """Append start and completion separately so a killed worker leaves useful evidence."""

    def __init__(self, out):
        self.path = out / "progress.jsonl"

    def event(self, phase, event, **fields):
        row = {
            "phase": phase,
            "event": event,
            "monotonic_s": time.monotonic(),
            "unix_s": time.time(),
            "pid": os.getpid(),
            **fields,
        }
        with self.path.open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            os.fsync(f.fileno())

    def measure(self, phase, fn, *args, **fields):
        # Start is durable even if CUDA initialization or the first fence hangs.
        self.event(phase, "start", **fields)
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        start = time.monotonic()
        value = fn(*args)
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        seconds = time.monotonic() - start
        self.event(phase, "done", seconds=seconds, **fields)
        return value, seconds


def preflight(model, sets, manifest, values, out):
    log = Progress(out)
    calibration = []
    for i, group in enumerate(batches(sets["calibration"]), 1):
        f, _ = log.measure("calibration_cache", cache, model, group, batch=i)
        calibration.append(f)
    cases = sets["probe"]
    groups = list(batches(cases))
    features = []
    seconds = 0.0
    for i, group in enumerate(groups, 1):
        f, elapsed = log.measure("probe_cache", cache, model, group, batch=i)
        features.append(f)
        seconds += elapsed
    probe = manifest["data"]["probe"]
    lower_rate = (probe["writes"] + probe["queries"]) / seconds
    reference, _ = log.measure("check_inputs", check_inputs, model, groups[0], features[0], values)
    targets = [labels(b, values) for b in groups]
    receipts = {}
    for candidate in CANDIDATES:
        for diagnostic in (None, *DIAGNOSTICS):
            key = candidate + "-" + (diagnostic or "VALUE")
            (adapter, init), _ = log.measure(
                "calibrate", calibrated, model, calibration, candidate, diagnostic, arm=key
            )
            checks, _ = log.measure(
                "check_arm",
                check_arm,
                model,
                adapter,
                groups[0],
                features[0],
                values,
                reference,
                arm=key,
            )
            opt, _ = log.measure("optimizer", optimizer, adapter, arm=key)
            steps = []
            for i, (f, y) in enumerate(zip(features, targets, strict=True)):
                row, elapsed = log.measure(
                    "update",
                    update,
                    model,
                    adapter,
                    opt,
                    f,
                    y,
                    i,
                    manifest["updates"],
                    arm=key,
                    step=i + 1,
                    positions=sum(len(q) for c in groups[i] for q in c.row.suffixes),
                )
                steps.append({**row, "seconds": elapsed})
            train_s = sum(step["seconds"] for step in steps)
            _, eval_s = log.measure(
                "evaluate",
                evaluate,
                model,
                adapter,
                features,
                cases,
                values,
                ["original"],
                arm=key,
                positions=probe["queries"],
            )
            record = {
                "init": init,
                "checks": checks,
                "steps": steps,
                "train_s": train_s,
                "eval_s": eval_s,
                "train": probe["queries"] / train_s,
                "evaluate": probe["queries"] / eval_s,
            }
            save(out / f"{key}.json", record)
            receipts[key] = record
    rates = {"lower": lower_rate}
    for metric in ("train", "evaluate"):
        rates[metric] = min(r[metric] for r in receipts.values())
    cost = workload(manifest["data"], manifest["cap"])
    projection = {k: v / rates[k] for k, v in cost["positions"].items()}
    return {
        "arms": receipts,
        "rates": rates,
        "projected_seconds": projection,
        "projected_minutes": sum(projection.values()) / 60,
        "probe_cache_bytes": sum(f.nbytes() for f in features),
        "lower_s": seconds,
        "label_invariant": True,
        "single_write_equal": True,
        "decision": "stop_for_repricing",
    }


def admit(receipt, expected_sha, metadata):
    require(not (receipt.parent / "interrupted.json").exists(), "interrupted preflight")
    require(sha(receipt) == expected_sha, "receipt hash mismatch")
    r = json.loads(receipt.read_text())
    require(
        r["mode"] == "preflight"
        and r["decision"] == "stop_for_repricing"
        and r["metadata"] == metadata
        and r["frozen"]
        and r["label_invariant"]
        and r["single_write_equal"]
        and r["elapsed_s"] <= TIMEOUT,
        "missing or stale preflight",
    )
    keys = {k + "-" + d for k in CANDIDATES for d in ("VALUE", *DIAGNOSTICS)}
    require(
        set(r["arms"]) == keys
        and all(0 < r["rates"][k] < math.inf for k in ("lower", "train", "evaluate")),
        "incomplete preflight",
    )
    for key, record in r["arms"].items():
        checks = record["checks"]
        require(
            checks["serial_relative"] <= 1e-5
            and checks["gradient_relative"] <= 1e-4
            and math.isfinite(checks["reverse_relative"])
            and (key.startswith(("COMMON-", "GDELTA-")) or checks["reverse_relative"] <= 1e-5)
            and checks["gradients"]
            and all(0 < x < math.inf for x in checks["gradients"].values())
            and 1e-4 <= record["init"]["raw"] < math.inf,
            "invalid preflight measurements",
        )
        require(
            len(record["steps"]) == 2
            and all(0 < step["seconds"] < math.inf for step in record["steps"])
            and sum(step["seconds"] for step in record["steps"]) == record["train_s"]
            and all(
                record["checks"][flag + "_exact"]
                for flag in ("reset", "predecessor", "bypass", "zero", "cached")
            ),
            "failed preflight",
        )


def probe_worker(snapshot, out, sets, metadata):
    log = Progress(out)
    log.event("worker", "entered", threads=torch.get_num_threads())
    # Independent of the Python main thread and diagnostic only. Never extend the watchdog.
    with (out / "worker-stack.log").open("x") as stack:
        faulthandler.dump_traceback_later(240, file=stack)
        try:
            worker("preflight", snapshot, out, sets, metadata, None)
            log.event("worker", "finished")
        finally:
            faulthandler.cancel_dump_traceback_later()


@torch.no_grad()
def materialize_cpu(model):
    """Detach the frozen checkpoint from file mappings before any CUDA transfer."""
    require(
        not model.training and model.model.embed_tokens.weight is model.lm_head.weight,
        "expected frozen Qwen with tied embedding",
    )
    count = size = 0
    # parameters() and buffers() each deduplicate by identity. Rebind storage in
    # place so the tied embedding stays one Parameter. contiguous() can be a no-op.
    for tensor in chain(model.parameters(), model.buffers()):
        require(
            tensor.device.type == "cpu" and not tensor.requires_grad, "expected frozen CPU tensors"
        )
        tensor.set_(tensor.clone())
        count += 1
        size += tensor.nbytes
    return {"tensors": count, "bytes": size}


def stage_backbone(model, log):
    staged, cpu_s = log.measure("materialize_cpu", materialize_cpu, model)
    model, cuda_s = log.measure("to_cuda", model.to, "cuda", **staged)
    # A device conversion may replace Parameters. Only restore the tie verified above.
    if model.model.embed_tokens.weight is not model.lm_head.weight:
        model.tie_weights()
    require(
        model.model.embed_tokens.weight is model.lm_head.weight,
        "CUDA conversion broke embedding tie",
    )
    return model, {**staged, "materialize_cpu_s": cpu_s, "to_cuda_s": cuda_s}


def worker(mode, snapshot, out, sets, metadata, receipt_hash):
    start = time.monotonic()

    def setup():
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
        torch.manual_seed(SEEDS["probe" if mode == "preflight" else "train"])
        torch.set_float32_matmul_precision("highest")
        torch.cuda.reset_peak_memory_stats()
        return torch.cuda.mem_get_info()

    def load():
        return load_model(snapshot).eval().requires_grad_(False)

    log = Progress(out)
    if mode == "preflight":
        (free, total), _ = log.measure("cuda_init", setup)
        log.measure("verify_weights", verify, snapshot, "1.5", True)
        model, _ = log.measure("load_model", load)
    else:
        free, total = setup()
        verify(snapshot, "1.5", True)
        model = load()
    model, staging = stage_backbone(model, log)
    require(
        model.dtype == torch.bfloat16
        and model.config._attn_implementation == "sdpa"
        and tap(model) == 14
        and model.config.hidden_size == 1536
        and model.config.num_attention_heads == 12,
        "unexpected model configuration",
    )
    manifest = metadata["manifest"]
    values = torch.tensor(manifest["values"], device=model.device)
    versions = [p._version for p in model.parameters()]
    if mode == "preflight":
        report = preflight(model, sets, manifest, values, out)
    else:
        require(mode == "screen" and receipt_hash, "screen needs preflight")
        report = screen(model, sets, values, out, manifest["cap"])
        require(report["cache_bytes"] == metadata["workload"]["cache_bytes"], "feature accounting")
    torch.cuda.synchronize()
    require(
        all(p.grad is None and not p.requires_grad for p in model.parameters())
        and versions == [p._version for p in model.parameters()],
        "frozen backbone changed",
    )
    report.update(
        metadata=metadata,
        mode=mode,
        preflight_sha256=receipt_hash,
        frozen=True,
        staging=staging,
        device=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        free_before=free,
        total_memory=total,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        elapsed_s=time.monotonic() - start,
    )
    save(out / "completed.json", report)


def bounded(process, timeout):
    process.start()
    try:
        process.join(timeout)
        if process.is_alive():
            raise TimeoutError("preflight deadline exceeded")
        require(process.exitcode == 0, f"preflight rc {process.exitcode}")
    finally:
        if process.is_alive():
            process.kill()
            process.join()


def execute(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    try:
        start = time.monotonic()
        libs = libraries()
        verify(args.snapshot, "1.5", False)
        tok = Qwen2TokenizerFast.from_pretrained(args.snapshot, local_files_only=True)
        cap = BUDGETS[args.budget]
        sets, manifest = plan(tok, DATA_SHA, cap)
        check_manifest(manifest, cap)
        metadata = {
            "model": PINS["1.5"],
            "libraries": libs,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "torch_git": torch.version.git_version,
            "source": source_hashes(),
            "manifest": manifest,
            "workload": workload(manifest["data"], cap),
        }
        save(out / "plan.json", metadata)
        if args.mode == "plan":
            return
        if args.mode == "preflight":
            subset = {k: sets[k] for k in ("calibration", "probe")}
            proc = multiprocessing.get_context("spawn").Process(
                target=probe_worker, args=(args.snapshot, out, subset, metadata)
            )
            log = Progress(out)
            log.event("spawn", "start", timeout_s=TIMEOUT, plan_s=time.monotonic() - start)
            try:
                bounded(proc, TIMEOUT)
            finally:
                log.event("spawn", "exit", rc=proc.exitcode)
        else:
            admit(args.preflight, args.receipt_sha256, metadata)
            worker("screen", args.snapshot, out, sets, metadata, args.receipt_sha256)
        # Only the parent publishes the completion marker, after clean worker exit.
        result = json.loads((out / "completed.json").read_text())
        result["total_s"] = time.monotonic() - start
        save(out / "report.json", result)
        print(result["decision"], sha(out / "report.json"))
    except BaseException as exc:
        save(out / "interrupted.json", {"error": repr(exc), "mode": args.mode})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "preflight", "screen"))
    parser.add_argument("--budget", choices=BUDGETS, default="500k")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--receipt-sha256")
    args = parser.parse_args()
    if args.mode == "screen":
        if not (args.preflight and args.receipt_sha256 and args.preflight.name == "report.json"):
            parser.error("screen requires --preflight PATH/report.json and --receipt-sha256 HASH")
    elif args.preflight or args.receipt_sha256:
        parser.error("receipts are only used by screen")
    execute(args)


if __name__ == "__main__":
    main()
