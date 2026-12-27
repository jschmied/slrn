"""I-027 development projection, paired training and read-only decision replay."""

import argparse
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from .c3_fit import learning_rate, optimizer
from .e1_run import digest, dump
from .ea import FAMILIES, TIER_COUNTS, TIERS, Executor
from .ea_eval import CASES, CELLS, assess, tier_verdict
from .routing_eval import sync
from .routing_fit import BATCH, LONG, batches, digest_batch, fit, train_step
from .routing_run import pins

DEV = 892000
FILES = {"plan.json", "init.pt", "final.pt", "trace.jsonl", "decisions.npz"}

# I-023 reference order and multiset SHA-256 per law and training seed.
STREAMS = {
    ("D4", 891103): {
        "multiset": "e475a770a2479fa7fef07021092b3f73194bcc008eb451ce81b1163e6a67791a",
        "order": "b9d1d7dc35a3d03595badab5eab265b933ab255c6560fe537f44a5912bc21d0f",
    },
    ("D4", 891104): {
        "multiset": "433caa00ea53f8d42dd2b8437f1db2ebb76e740748b53ce5f10a025c55015718",
        "order": "8deb48a7c958e57542236e20f1f353dcf7d55df65a83fd799f9d8d9fea2d20b3",
    },
    ("D4", 891105): {
        "multiset": "6dd92de7b991cdf26f939f4742936e968bd70d99d7ffa19536a67f6fe2f7c2a9",
        "order": "f9bc76dee0836b5d185875c7277d03473b5bec762b2710121c1cd25eb84f7a4f",
    },
    ("D4", 891106): {
        "multiset": "b4be54d54a49d6ada82251de72618477f56fdd7851f1e75ae1c9919aae1530e8",
        "order": "c7772c2d48b7a975710160ad869cc43da38d37bf9ea5f7fafc3f6e423ecc2970",
    },
    ("S3", 891104): {
        "multiset": "230e3268c8c537e1921f7ca83b45936c13e4f6e2aace508b333262dc87bda3d5",
        "order": "15b622156e6d9c227f2bdf64c68917d59460dea18cbaa90c8b161962e72d570e",
    },
}


def sources():
    base = Path(__file__).resolve().parents[1]
    names = [
        "docs/exp-ea.md",
        "slrn/ea.py",
        "slrn/ea_eval.py",
        "slrn/ea_run.py",
        "slrn/routing_long_grid.py",
        "slrn/routing_long_confirm.py",
    ]
    return {**pins(), **{k: digest(base / k) for k in names}}


def plan_for(index, device, smoke):
    tier, (case, (family, regime)) = CELLS[index]
    law, seed = case
    if smoke:
        seed = DEV + 1 + CASES.index(case)
    prefix = "ea" if tier == "scalar" else f"ea-{tier}"
    return {
        "tier": tier,
        "name": f"{prefix}-{law}-{seed}-{family}-{regime}",
        "index": index,
        "seed": seed,
        "law": law,
        "family": family,
        "regime": regime,
        "smoke": smoke,
        "supervision": "privileged" if regime == "B" else "answer-only",
        "device": device,
        "size": 8 if smoke else BATCH,
        "steps": 6 if smoke else LONG,
        "schedule": "mixed",
        "single": None,
        "training_store": "slot",
        "K": None if smoke else 12,
        "parameters": TIER_COUNTS[tier][law][FAMILIES.index(family)],
        "source": sources(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }


def ledger(model, p):
    w = model.width
    n = model.classes
    if model.family in ("gru", "lstm"):
        core = (3 if model.family == "gru" else 4) * w * (w + n)
    else:
        d = model.core.layers[0].ff[0].out_features
        # Per refinement, two tokens, QKV and O, two FF projections, QK and AV.
        core = w * n + (4 if model.family == "ut" else 2) * (8 * w * w + 4 * w * d + 8 * w)
        if model.family == "ut":
            core += 4 * 2 * w
    return {
        "model_bytes": sum(
            x.numel() * x.element_size() for x in [*model.parameters(), *model.buffers()]
        ),
        "recurrent_bytes_per_item_with_query": 4 * (48 + w * (2 if model.family == "lstm" else 1)),
        "core_macs_per_dense_hop": core,
        "readout_macs_per_dense_hop": w * n + 2 * w + 1,
        "train_dense_hops": p["steps"] * p["size"] * 14
        if not p["smoke"]
        else sum((10, 14, 18)) * 2 * p["size"],
        "slot_bytes_by_k": {str(k): 4 * k * 153 for k in (8, 12, 16)},
        "m8b_bytes_with_audit_keys_by_k": {str(k): 4 * (48 * 105 + k * 48) for k in (8, 12, 16)},
    }


def run(out, p):
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "plan.json", p)
    device = p["device"]
    torch.manual_seed(p["seed"])
    model = Executor(p["law"], p["family"], p["tier"]).to(device)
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
    if not p["smoke"] and stream != STREAMS[p["law"], p["seed"]]:
        raise ValueError("training stream differs from I-023")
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
            "ledger": ledger(model, p),
        },
    )


def verify(out, p):
    if json.loads((out / "plan.json").read_text()) != p:
        raise ValueError(f"plan drift {out.name}")
    report = json.loads((out / "report.json").read_text())
    if set(report["files"]) != FILES or any(digest(out / f) != report["files"][f] for f in FILES):
        raise ValueError(f"receipt drift {out.name}")
    if not p["smoke"] and report["stream"] != STREAMS[p["law"], p["seed"]]:
        raise ValueError("wrong training stream")
    history = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    steps = list(range(1, p["steps"] + 1, 50))
    if steps[-1] != p["steps"]:
        steps.append(p["steps"])
    if [r["step"] for r in history] != steps or any(r["teacher"] for r in history):
        raise ValueError("training progress mismatch")
    if assess(p, out / "decisions.npz") != report["results"]:
        raise ValueError("decision recount failed")
    return report


def emit(data):
    print(json.dumps(data, sort_keys=True, allow_nan=False), flush=True)


def drive(args):
    plans = [plan_for(i, args.device, args.smoke) for i in range(len(CELLS))]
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
            print(i, p["name"], p["parameters"])
            continue
        out = root / p["name"]
        if args.mode == "full" and not (args.resume and (out / "report.json").is_file()):
            run(out, p)
        r = verify(out, p)
        tier, (case, arm) = CELLS[i]
        init = r["files"]["init.pt"]
        if starts.setdefault((tier, case, arm[0]), init) != init:
            raise ValueError(f"A/B initialization mismatch {out.name}")
        if streams.setdefault(case, r["stream"]) != r["stream"]:
            raise ValueError("training mismatch")
        if panels.setdefault(case, r["results"]["inputs"]) != r["results"]["inputs"]:
            raise ValueError("evaluation mismatch")
        scores[CELLS[i]] = r["results"]["scores"]
        emit(
            {
                "name": out.name,
                "tier": tier,
                "report": digest(out / "report.json"),
                "train_s": r["train_s"],
                "eval_s": r["eval_s"],
                "parameters": p["parameters"],
                "scores": scores[CELLS[i]],
            }
        )
    if args.index is None and not args.list:
        emit({"smoke": args.smoke, "decision": None if args.smoke else tier_verdict(scores)})


def project(device):
    # Benchmark both phases of B. Project D4 timings onto the single S3 case too.
    hours_by_tier = {tier: 0.0 for tier in TIERS}
    for tier, family in product(TIERS, FAMILIES):
        torch.manual_seed(DEV)
        model = Executor("D4", family, tier).to(device)
        opt = optimizer(model)
        stream = batches(DEV, "D4", LONG, BATCH, "mixed")

        def bench(regime, step, model=model, opt=opt, stream=stream):
            for i in range(24):
                if i == 4:
                    sync(device)
                    start = perf_counter()
                b = next(stream)
                digest_batch(b)
                opt.zero_grad(set_to_none=True)
                opt.param_groups[0]["lr"] = learning_rate(step + i, LONG)
                loss, _ = train_step(model, b, "D4", regime, None, step + i, LONG, device, DEV)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
                )
                opt.step()
            sync(device)
            return (perf_counter() - start) / 20

        a = bench("A", 0)
        warm = bench("B", 0)
        joint = bench("B", LONG // 5)
        p = {"family": family, "seed": DEV, "law": "D4", "device": device, "smoke": False}
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "probe.npz"
            start = perf_counter()
            results = assess(p, f, model)
            if assess(p, f) != results:
                raise ValueError("projection recount mismatch")
            evaluation = perf_counter() - start
        hours = len(CASES) * (LONG * (a + 0.2 * warm + 0.8 * joint) + 2 * evaluation) / 3600
        hours_by_tier[tier] += hours
        emit(
            {
                "family": family,
                "tier": tier,
                "dev_seed": DEV,
                "A_step_s": a,
                "B_warm_step_s": warm,
                "B_joint_step_s": joint,
                "eval_verify_s": evaluation,
                "projected_hours": hours,
            }
        )
    emit(
        {
            "fits": len(CELLS),
            "projected_hours": sum(hours_by_tier.values()),
            "hours_by_tier": hours_by_tier,
            "estimate": "D4 timing for both laws, excludes startup and checkpoint IO",
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("project", "full", "verify"))
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--index", type=int, choices=range(len(CELLS)))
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
