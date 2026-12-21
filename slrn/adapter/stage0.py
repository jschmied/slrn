"""Offline dev gate. One candidate per invocation. No optimization or training."""

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2TokenizerFast

from .bench import CELLS, COUNT, R5_PAIRS_SHA, prepare, require
from .evaluate import aggregate, full_context, score
from .hook import probe

ROOT = Path(__file__).parent
PINS = json.loads((ROOT / "models.json").read_text())
LIBS = {
    "torch": "2.15.0",
    "transformers": "4.57.3",
    "tokenizers": "0.22.1",
    "huggingface-hub": "0.36.0",
    "safetensors": "0.7.0",
    "jinja2": "3.1.6",
}
DATA_SHA = "c5e7691ff4e83500d204b7154fb019685ce34548ff4ba9e43a4fadc0bafb8cc0"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(folder, size, weights):
    for name, pin in PINS[size]["files"].items():
        if (name == "model.safetensors") != weights:
            continue
        path = folder / name
        require(
            path.stat().st_size == pin["bytes"] and sha(path) == pin["sha256"],
            f"pin mismatch {name}",
        )


def source_hashes():
    return {p.name: sha(p) for p in sorted(ROOT.glob("*.py"))}


def verify_fallback(primary, cells, values):
    require(primary is not None, "1.5B requires primary results")
    report = json.loads((primary / "report.json").read_text())
    require(
        report["model"] == PINS["0.5"]
        and report["data_sha256"] == DATA_SHA
        and report["decision"] == "try_1.5"
        and report["libraries"] == libraries()
        and report["source"] == source_hashes()
        and report["value_ids"] == values,
        "fallback requires completed primary miss",
    )
    failed = False
    for n in CELLS:
        cell = report["cells"][str(n)]
        path = primary / f"dev-{n}.jsonl"
        require(sha(path) == cell["sha256"], "primary evidence changed")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        require([r["index"] for r in rows] == list(range(COUNT)), "incomplete primary")
        summary = aggregate(cells[n], rows, values)
        require(summary == cell["scores"], "primary gate mismatch")
        failed |= not summary["pass"]
    require(failed, "primary passed")


def libraries():
    actual = {k: version(k) for k in LIBS}
    require(all(actual[k].split("+")[0] == v for k, v in LIBS.items()), "library pin mismatch")
    require(platform.python_version_tuple()[:2] == ("3", "12"), "requires Python 3.12")
    return actual


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def load_model(folder):
    config = Qwen2Config.from_json_file(str(folder / "config.json"))
    model, loading = Qwen2ForCausalLM.from_pretrained(
        str(folder),
        config=config,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    require(not any(loading.values()), f"checkpoint load mismatch {loading}")
    return model


def execute(args):
    size = args.size
    libs = libraries()
    if size == "1.5":
        require(args.primary is not None, "missing primary report")
    else:
        require(args.primary is None, "primary results only for fallback")
    verify(args.snapshot, size, False)
    tok = Qwen2TokenizerFast.from_pretrained(args.snapshot, local_files_only=True)
    cells, values, digest = prepare(tok)
    require(digest == DATA_SHA, "dev history or tokenizer drift")
    if size == "1.5":
        verify_fallback(args.primary, cells, values)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "model": PINS[size],
        "renderer": "r6-exact-stem",
        "r5_pairs_sha256": R5_PAIRS_SHA,
        "libraries": libs,
        "python": platform.python_version(),
        "torch_git": torch.version.git_version,
        "data_sha256": digest,
        "value_ids": values,
        "source": source_hashes(),
        "cells": {
            str(n): {"histories": len(rows), "positions": sum(r.positions() for r in rows)}
            for n, rows in cells.items()
        },
    }
    if args.primary:
        report["primary_sha256"] = sha(args.primary / "report.json")
    save(out / "plan.json", report)
    if args.plan:
        return
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
    verify(args.snapshot, size, True)
    model = load_model(args.snapshot)
    require(
        model.dtype == torch.bfloat16 and model.config._attn_implementation == "sdpa",
        "unexpected model dtype/backend",
    )
    model.eval().requires_grad_(False).to("cuda")
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    report.update(
        device=torch.cuda.get_device_name(), cuda=torch.version.cuda, dtype=str(model.dtype)
    )
    choices = torch.tensor(values, device=model.device)
    for n, rows in cells.items():
        cell = report["cells"][str(n)]
        records = []
        path = out / f"dev-{n}.jsonl"
        torch.cuda.synchronize()
        start = time.monotonic()
        with path.open("x") as f:
            for i, row in enumerate(rows):
                record = dict(index=i, **score(full_context(model, row), row, choices))
                records.append(record)
                print(json.dumps(record, allow_nan=False), file=f, flush=True)
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        cell.update(
            seconds=seconds,
            positions_per_second=cell["positions"] / seconds,
            scores=aggregate(rows, records, values),
            sha256=sha(path),
        )
        save(out / f"cell-{n}.json", cell)
    passed = all(c["scores"]["pass"] for c in report["cells"].values())
    if passed:
        report["wiring"] = probe(model, cells[16][0], values)
        report["decision"] = "keep_" + size
    else:
        report["decision"] = "try_1.5" if size == "0.5" else "stop_simplify"
    report.update(
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    save(out / "report.json", report)
    print(report["decision"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=PINS, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--primary", type=Path)
    parser.add_argument("--plan", action="store_true", help="CPU render only, no weights")
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
