"""I-029 development projection, paired training and read-only decision replay."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from .c3_fit import learning_rate, optimizer
from .e1_run import digest, dump
from .eb import ARMS, FAMILIES, GRID, SEEDS, fit, initialize, temperature, update
from .eb_eval import assess, endpoints, verdict
from .routing_eval import sync
from .routing_fit import BATCH, LONG, batches
from .routing_run import pins

DEV = 892100
FILES = {"plan.json", "init.pt", "final.pt", "trace.jsonl", "decisions.npz"}


def sources():
    base = Path(__file__).resolve().parents[1]
    names = [
        "docs/exp-eb.md",
        "slrn/eb.py",
        "slrn/eb_eval.py",
        "slrn/eb_run.py",
        "slrn/routing_long_grid.py",
        "slrn/routing_long_confirm.py",
    ]
    return {**pins(), **{k: digest(base / k) for k in names}}


def plan_for(index, device, smoke):
    seed, family, arm = GRID[index]
    if smoke:
        seed = DEV + 1 + SEEDS.index(seed)
    return {
        "name": f"eb-D4-{seed}-{family}-{arm}",
        "index": index,
        "seed": seed,
        "law": "D4",
        "family": family,
        "regime": "A",
        "arm": arm,
        "smoke": smoke,
        "supervision": "answer-only",
        "device": device,
        "size": 8 if smoke else BATCH,
        "steps": 6 if smoke else LONG,
        "schedule": "mixed",
        "single": None,
        "training_store": "slot",
        "K": None if smoke else 12,
        "source": sources(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }


def run(out, p):
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "plan.json", p)
    device = p["device"]
    model, original = initialize(p["seed"], p["family"], p["arm"])
    model.to(device)
    torch.save(model.state_dict(), out / "init.pt")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    start = perf_counter()
    with (out / "trace.jsonl").open("x") as f:

        def progress(data):
            print(json.dumps(data, allow_nan=False), file=f, flush=True)

        stream = fit(model, p, progress)
    sync(device)
    train_s = perf_counter() - start
    torch.save(model.state_dict(), out / "final.pt")
    start = perf_counter()
    results = assess(p, out / "decisions.npz", model)
    sync(device)
    if sources() != p["source"]:
        raise ValueError("source drift")
    dump(
        out / "report.json",
        {
            "files": {f: digest(out / f) for f in FILES},
            "stream": stream,
            "results": results,
            "train_s": train_s,
            "eval_s": perf_counter() - start,
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "peak_cuda_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
            "parameters": sum(x.numel() for x in model.parameters()),
            "original": original,
            "probes": endpoints(out, p["family"]),
        },
    )


def verify(out, p):
    if json.loads((out / "plan.json").read_text()) != p:
        raise ValueError(f"plan drift {out.name}")
    report = json.loads((out / "report.json").read_text())
    if set(report["files"]) != FILES or any(digest(out / f) != report["files"][f] for f in FILES):
        raise ValueError(f"receipt drift {out.name}")
    model, original = initialize(p["seed"], p["family"], p["arm"])
    if (
        original != report["original"]
        or endpoints(out, p["family"], model.state_dict()) != report["probes"]
    ):
        raise ValueError(f"probe mismatch {out.name}")
    history = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    steps = list(range(1, p["steps"] + 1, 50))
    if steps[-1] != p["steps"]:
        steps.append(p["steps"])
    if [r["step"] for r in history] != steps:
        raise ValueError("training progress mismatch")
    for row in history:
        i = row["step"] - 1
        if (
            row["temperature"] != temperature(p["arm"], i, p["steps"])
            or (row["balance"] is not None) != (p["arm"] in ("balance", "combo"))
            or row["lr"] != learning_rate(i, p["steps"])
        ):
            raise ValueError("schedule mismatch")
    if assess(p, out / "decisions.npz") != report["results"]:
        raise ValueError("decision recount failed")
    return report


def emit(data):
    print(json.dumps(data, sort_keys=True, allow_nan=False), flush=True)


def drive(args):
    plans = [plan_for(i, args.device, args.smoke) for i in range(len(GRID))]
    root = args.root
    if root.exists():
        expected = {p["name"]: p for p in plans}
        for path in root.iterdir():
            if (
                path.is_symlink()
                or path.name == "plan.json"
                or (path.is_dir() and path.name not in expected)
            ):
                raise ValueError(f"use separate root, found {path}")
            if (
                path.is_dir()
                and json.loads((path / "plan.json").read_text()) != expected[path.name]
            ):
                raise ValueError(f"incompatible plan {path}")
    scores, starts, streams, panels = {}, {}, {}, {}
    for p in plans:
        i = p["index"]
        if args.index is not None and i != args.index:
            continue
        if args.list:
            print(i, p["name"])
            continue
        out = root / p["name"]
        if args.mode == "full" and not (args.resume and (out / "report.json").is_file()):
            run(out, p)
        r = verify(out, p)
        case, family, arm = GRID[i]
        key = (case, family)
        if starts.setdefault(key, r["original"]) != r["original"]:
            raise ValueError("unmodified initialization mismatch")
        init = r["files"]["init.pt"]
        group = (*key, arm in ("positive", "combo"))
        if starts.setdefault(group, init) != init:
            raise ValueError("paired initialization mismatch")
        if streams.setdefault(case, r["stream"]) != r["stream"]:
            raise ValueError("training mismatch")
        if panels.setdefault(case, r["results"]["inputs"]) != r["results"]["inputs"]:
            raise ValueError("evaluation mismatch")
        scores[GRID[i]] = {
            **r["results"]["scores"]["slot"]["novel"],
            "u": r["probes"]["final"]["u"],
        }
        emit(
            {
                "name": out.name,
                "report": digest(out / "report.json"),
                "train_s": r["train_s"],
                "eval_s": r["eval_s"],
                "parameters": r["parameters"],
                "probes": r["probes"],
                "scores": r["results"]["scores"],
            }
        )
    if args.index is None and not args.list:
        emit({"smoke": args.smoke, "decision": None if args.smoke else verdict(scores)})


def bench(model, opt, stream, arm, offset, device):
    for i in range(24):
        if i == 4:
            sync(device)
            start = perf_counter()
        update(model, opt, next(stream), arm, offset + i, LONG, device)
    sync(device)
    return (perf_counter() - start) / 20


def project(device):
    total = 0.0
    for family in FAMILIES:
        for arm in ARMS:
            model, _ = initialize(DEV, family, arm)
            model.to(device)
            opt = optimizer(model)
            stream = batches(DEV, "D4", LONG, BATCH, "mixed")
            first = bench(model, opt, stream, arm, 0, device)
            last = bench(model, opt, stream, arm, LONG // 2, device)
            p = {"family": family, "seed": DEV, "law": "D4", "device": device, "smoke": False}
            with TemporaryDirectory() as tmp:
                f = Path(tmp) / "probe.npz"
                start = perf_counter()
                results = assess(p, f, model)
                if assess(p, f) != results:
                    raise ValueError("projection recount mismatch")
                evaluation = perf_counter() - start
            hours = len(SEEDS) * (LONG * (first + last) / 2 + evaluation) / 3600
            total += hours
            emit(
                {
                    "family": family,
                    "arm": arm,
                    "dev_seed": DEV,
                    "first_step_s": first,
                    "last_step_s": last,
                    "eval_verify_s": evaluation,
                    "projected_hours": hours,
                }
            )
    emit(
        {
            "device": device,
            "fits": len(GRID),
            "projected_hours": total,
            "estimate": "Excludes startup, checkpoint IO and endpoint probes",
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("project", "full", "verify"))
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--index", type=int, choices=range(len(GRID)))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.mode == "project":
        if args.root or args.smoke or args.resume or args.list or args.index is not None:
            parser.error("project takes only --device")
    elif not args.root or (args.smoke and args.device != "cpu"):
        parser.error("provide a dedicated root, smoke on CPU only")
    if args.resume and args.mode != "full":
        parser.error("--resume is for full only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.mode == "project":
        project(args.device)
    else:
        drive(args)


if __name__ == "__main__":
    main()
