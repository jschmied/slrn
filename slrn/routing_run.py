"""Paired CPU smoke and one-device routing experiments. No remote operations."""

import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .e1_run import digest, dump, source
from .routing import FAMILIES, HEADS, Controller
from .routing_eval import evaluate, panels, sync
from .routing_fit import BATCH, LONG, PILOT, SEEDS, fit, word_control


def pins():
    root = Path(__file__).resolve().parents[1]
    files = (
        "routing",
        "routing_eval",
        "routing_fit",
        "routing_run",
        "m8b",
        "c3",
        "c3_fit",
        "lanes",
        "lanes_run",
    )
    return {
        **source(),
        **{
            f: digest(root / f)
            for f in ["data/c3.py", "data/e1_floor.py", *(f"slrn/{name}.py" for name in files)]
        },
    }


def cell(stage, seed, family, regime, law="D4", single=None, schedule="mixed", pretrain=None):
    if regime not in ("A", "B", "C") or family not in FAMILIES:
        raise ValueError("controller")
    if single and (single not in HEADS or regime != "B"):
        raise ValueError("single supervised head")
    name = "-".join(
        (stage, law, str(seed), family, regime, single or "all", schedule, pretrain or "cold")
    )
    return {
        "name": name,
        "stage": stage,
        "seed": seed,
        "family": family,
        "law": law,
        "regime": regime,
        "single": single,
        "schedule": schedule,
        "pretrain": pretrain,
        "supervision": "privileged" if single or regime != "A" or pretrain else "answer-only",
    }


def pilots():
    return [cell("pilot", s, f, r) for s, f, r in itertools.product(SEEDS, FAMILIES, "ABC")]


def controls():
    return [
        cell("isolated", s, f, "B", single=h)
        for s, f, h in itertools.product(SEEDS, FAMILIES, HEADS)
    ]


def schedules():
    # Fixed family and recipe before viewing results. No promotion via auxiliary controls.
    for seed, order in itertools.product(SEEDS, ("ordered", "permuted")):
        yield cell("order", seed, "mlp", "A", schedule=order)
        yield cell("transfer", seed, "mlp", "A", pretrain=order)


def plan_for(spec, device, smoke):
    return {
        **spec,
        "smoke": smoke,
        "steps": 6 if smoke else LONG if spec["stage"] == "long" else PILOT,
        "size": 8 if smoke else BATCH,
        "device": device,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "source": pins(),
        "training_store": "slot",
        "parameters": {
            "optimizer": "AdamW",
            "lr": [0.020, 0.001],
            "clip": 1.0,
            "warm_fraction": 0.2,
            "teacher_end": 0.8,
            "local_weights": [1.0, 1.0, 1.0],
        },
    }


def verify(out, plan):
    report = json.loads((out / "report.json").read_text())
    if json.loads((out / "plan.json").read_text()) != plan:
        raise ValueError(f"plan drift {out.name}")
    expected = {"plan.json", "init.pt", "final.pt", "trace.jsonl"}
    names = {k for k, _, _ in panels(plan["seed"], plan["law"], plan["stage"], plan["smoke"])}
    if set(report["results"]) != names:
        raise ValueError("missing panels")
    expected.update(f"{p}.npz" for p in names)
    if set(report["files"]) != expected:
        raise ValueError("incomplete receipt")
    for name, value in report["files"].items():
        if digest(out / name) != value:
            raise ValueError(f"file drift {name}")
    return report


def run(root, plan):
    out = root / plan["name"]
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "plan.json", plan)
    device = plan["device"]
    torch.manual_seed(plan["seed"])
    model = Controller(plan["law"], plan["family"]).to(device)
    pre = None
    started = perf_counter()
    if plan["pretrain"]:
        pre = word_control(
            model, plan["law"], plan["seed"], device, plan["pretrain"], plan["smoke"]
        )
    sync(device)
    before = perf_counter()
    torch.save(model.state_dict(), out / "init.pt")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with (out / "trace.jsonl").open("x") as f:

        def progress(row):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)

        stream = fit(model, plan, progress)
    sync(device)
    after = perf_counter()
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    torch.save(model.state_dict(), out / "final.pt")
    results = evaluate(model, plan, out)
    if pins() != plan["source"]:
        raise ValueError("source drift")
    ledger = {
        str(k): {
            "slot_bytes": k * 153 * 4,
            "slot_search_flops": 96 * k,
            "m8b_matrix_bytes": 48 * 105 * 4,
            "m8b_read_flops": 2 * 48 * 105,
            "audit_keys_bytes": k * 48 * 4,
            "h_query_bytes": (12 + 48) * 4,
        }
        for k in (8, 12, 16)
    }
    report = {
        "stream": stream,
        "word_control": pre,
        "train_s": after - before,
        "pretrain_s": before - started,
        "eval_s": perf_counter() - after,
        "train_peak_bytes": peak,
        "results": results,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "parameters": sum(x.numel() for x in model.parameters()),
        "module_bytes": sum(
            x.numel() * x.element_size() for x in [*model.parameters(), *model.buffers()]
        ),
        "dense_head_macs": sum(
            x.in_features * x.out_features
            for x in model.modules()
            if isinstance(x, torch.nn.Linear)
        ),
        "table_select_flops": 2 * model.classes * 48,
        "state_update_flops": 96,
        "storage": ledger,
        "files": {f.name: digest(f) for f in out.iterdir()},
    }
    dump(out / "report.json", report)
    return report


def strict(report, validation):
    rows = [
        p["stores"]["slot"]["base"]
        for name, p in report["results"].items()
        if (
            name.startswith("val-")
            if validation
            else name.startswith("id-") and name.endswith("-twin3")
        )
    ]
    if not rows:
        raise ValueError("no selection evidence")
    return [sum(r[key] for r in rows) for key in ("both", "pairs")]


def choose(scores):
    ranked = []
    promoted = []
    for f, r in itertools.product(FAMILIES, "ABC"):
        pair = [scores[(f, r, s)] for s in SEEDS]
        if all(100 * c["test"][0] >= 95 * c["test"][1] for c in pair):
            promoted.append([f, r])
        ranked.append((-sum(c["validation"][0] for c in pair), f, r))
    return {
        "promoted": promoted,
        "long": [
            list(min(z for z in ranked if (z[2] == "A") == answer)[1:]) for answer in (True, False)
        ],
    }


def selection(root, device, smoke):
    scores = {}
    streams = {}
    init = {}
    receipts = {}
    for spec in pilots():
        out = root / spec["name"]
        report = verify(out, plan_for(spec, device, smoke))
        key = spec["family"], spec["regime"], spec["seed"]
        seed = spec["seed"]
        start = report["files"]["init.pt"]
        if init.setdefault((spec["family"], seed), start) != start:
            raise ValueError("initialization mismatch")
        if streams.setdefault(seed, report["stream"]) != report["stream"]:
            raise ValueError("graph mismatch")
        scores[key] = {"test": strict(report, False), "validation": strict(report, True)}
        receipts[out.name] = {"sha256": digest(out / "report.json"), **scores[key]}
    decision = choose(scores)
    if smoke:
        decision["promoted"] = []
    return {**decision, "pilot": receipts, "smoke": smoke}


def stage_cells(stage, root, device, smoke):
    if stage == "pilot":
        return pilots()
    if stage == "isolated":
        return controls()
    if stage == "schedule":
        return list(schedules())
    receipt = selection(root, device, smoke)
    print(json.dumps(receipt), flush=True)
    if stage == "select":
        return []
    if stage == "long":
        return [cell("long", SEEDS[0], f, r) for f, r in receipt["long"]]
    return [
        cell("confirm", s, f, r, law)
        for f, r in receipt["promoted"]
        for law, s in (("D4", 891103), ("S3", 891104), ("S3", 891105))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["pilot", "isolated", "schedule", "select", "long", "confirm"]
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--index", type=int)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.device != "cpu":
        parser.error("smoke on CPU")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    cells = stage_cells(args.stage, args.root, args.device, args.smoke)
    if args.index is not None and not 0 <= args.index < len(cells):
        parser.error("bad cell index")
    for j, spec in enumerate(cells):
        if args.index is not None and args.index != j:
            continue
        if args.list:
            print(j, spec["name"])
            continue
        plan = plan_for(spec, args.device, args.smoke)
        out = args.root / spec["name"]
        if not (args.resume and (out / "report.json").exists()):
            run(args.root, plan)
        report = verify(out, plan)
        print(
            json.dumps(
                {
                    "index": j,
                    "name": out.name,
                    "report": digest(out / "report.json"),
                    "strict_middle3": strict(report, False),
                    "train_s": report["train_s"],
                    "eval_s": report["eval_s"],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
