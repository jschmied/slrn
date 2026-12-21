"""Offline Stage 1. A bounded disposable preflight and a separately invoked seed-1 screen."""

import argparse
import hashlib
import json
import math
import multiprocessing
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .bench import require
from .s1_check import check_arm, check_inputs
from .s1_data import SEEDS, batches, plan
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
TIMEOUT = 300


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def workload(data):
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
            "evaluate": 25 * d[p + "queries"],
        }

    return {"cache_bytes": cache_size, "positions": positions(""), "padded": positions("padded_")}


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.monotonic()
    value = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return value, time.monotonic() - start


def preflight(model, sets, manifest, values, out):
    calibration = [cache(model, b) for b in batches(sets["calibration"])]
    cases = sets["probe"]
    groups = list(batches(cases))
    features, seconds = timed(lambda: [cache(model, b) for b in groups])
    probe = manifest["data"]["probe"]
    lower_rate = (probe["writes"] + probe["queries"]) / seconds
    reference = check_inputs(model, groups[0], features[0], values)
    targets = [labels(b, values) for b in groups]
    receipts = {}
    for candidate in CANDIDATES:
        for diagnostic in (None, *DIAGNOSTICS):
            key = candidate + "-" + (diagnostic or "VALUE")
            adapter, init = calibrated(model, calibration, candidate, diagnostic)
            checks = check_arm(model, adapter, groups[0], features[0], values, reference)
            opt = optimizer(adapter)

            def disposable(adapter=adapter, opt=opt):
                return [
                    update(model, adapter, opt, f, y, i, manifest["updates"])
                    for i, (f, y) in enumerate(zip(features, targets, strict=True))
                ]

            steps, train_s = timed(disposable)
            _, eval_s = timed(
                lambda adapter=adapter: evaluate(
                    model, adapter, features, cases, values, ["original"]
                )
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
    cost = workload(manifest["data"])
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
            and all(
                record["checks"][flag + "_exact"]
                for flag in ("reset", "predecessor", "bypass", "zero", "cached")
            ),
            "failed preflight",
        )


def worker(mode, snapshot, out, sets, metadata, receipt_hash):
    start = time.monotonic()
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
    verify(snapshot, "1.5", True)
    torch.manual_seed(SEEDS["probe" if mode == "preflight" else "train"])
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    model = load_model(snapshot).eval().requires_grad_(False).to("cuda")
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
        report = screen(model, sets, values, out)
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
        sets, manifest = plan(tok, DATA_SHA)
        require(digest(manifest) == MANIFEST_SHA, "stage 1 manifest drift")
        metadata = {
            "model": PINS["1.5"],
            "libraries": libs,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "torch_git": torch.version.git_version,
            "source": source_hashes(),
            "manifest": manifest,
            "workload": workload(manifest["data"]),
        }
        save(out / "plan.json", metadata)
        if args.mode == "plan":
            return
        if args.mode == "preflight":
            subset = {k: sets[k] for k in ("calibration", "probe")}
            proc = multiprocessing.get_context("spawn").Process(
                target=worker, args=("preflight", args.snapshot, out, subset, metadata, None)
            )
            bounded(proc, TIMEOUT)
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
