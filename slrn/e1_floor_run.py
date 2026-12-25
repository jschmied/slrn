"""E1a-3 one-fit runner. Floor and privileged exact-read runs are separate."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.dihedral import ORDERS
from data.e1 import WIDTH
from data.e1_floor import graphs, legacy, training, twins

from .e1 import ARMS, build
from .e1_eval import costs, timed
from .e1_floor import (
    CHECK,
    GATE_K,
    LIMIT,
    RIDGE,
    THRESHOLD,
    VARIANT_ARMS,
    FloorCore,
    Gate,
    check,
    exact_cost,
    exact_step,
    final_panel,
    load_overhead,
    promotion,
)
from .e1_ladder import KS, LONG, ladder, update_hash
from .e1_run import BATCH, SEEDS, digest, dump, learn, source

MODES = ("floor", "exact", "mastery", "fixed")


def pins():
    root = Path(__file__).resolve().parents[1]
    files = ("data/e1_floor.py", "slrn/e1_floor.py", "slrn/e1_floor_run.py")
    return {**source(), **{f: digest(root / f) for f in files}}


def evaluation_panels(seed, law):
    # The leading 52 use the unchanged E1a-2 inputs and indices.
    for spec in ladder():
        yield spec, legacy(seed, law, spec)
    for novel in (False, True):
        for k in KS:
            for depth in range(1, min(8, (k + 1) // 2) + 1):
                yield (
                    (k, depth, "matched", novel),
                    graphs([seed, 32, k, depth], law, k, np.full(96, depth), novel),
                )
            for depth, kind in ((2, "fork2"), (3, "middle3")):
                yield (k, depth, kind, novel), twins([seed, 33, k, depth], law, k, depth, novel)


def floor_monitor(model, law, seed, device, exact):
    rows = {}
    for d in (1, 2):
        b = graphs([seed, 34, d], law, 16, np.full(96, d))
        rows[f"d{d}"] = check(model, b, law, device, exact)
    rows["fork2"] = check(model, twins([seed, 34, 3], law, 16, 2), law, device, exact, True)
    return rows


def run(
    out,
    mode,
    arm,
    law,
    seed,
    device,
    smoke=False,
    *,
    whitened=False,
    clean_encode=False,
    ablation=None,
):
    variant = whitened or clean_encode
    if ablation and (variant or mode != "floor" or arm != "SO4x3"):
        raise ValueError("isolated SO4x3 load only")
    if variant and (mode != "floor" or arm not in VARIANT_ARMS):
        raise ValueError("bank variants require SO4x3 or DeltaProduct floor")
    if mode not in MODES or (mode == "exact" and arm == "Transformer"):
        raise ValueError("exact requires a recurrent arm")
    if smoke and mode not in ("floor", "exact"):
        raise ValueError("smoke supports floor or exact only")
    if seed not in ((841103,) if smoke else SEEDS):
        raise ValueError("unexpected seed")
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    exact = mode == "exact"
    later = mode in ("mastery", "fixed")
    updates = 3 if smoke else LIMIT if later else LONG
    batch_size = 8 if smoke else BATCH
    plan = {
        "source": pins(),
        "mode": mode,
        "exact_diagnostic": exact,
        "smoke": smoke,
        "whitened": whitened,
        "clean_encode": clean_encode,
        "exploratory": True,
        "ridge": RIDGE if whitened else None,
        "arm": arm,
        "law": law,
        "seed": seed,
        "updates": updates,
        "batch": batch_size,
        "ks": [GATE_K] if later else KS,
        "check_every": CHECK,
        "gate_threshold": THRESHOLD if later else None,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "device": device,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }
    if ablation:
        plan["writer"] = ablation.config()
    dump(out / "plan.json", plan)
    if exact:
        shape = {str(k): exact_cost(arm, law, k) for k in KS}
    else:
        census = costs(law)
        if not all(row["within_budget"] for row in census.values()):
            raise ValueError("review compute mismatch")
        shape = census[arm]["shapes"]
    if whitened:
        for records, row in shape.items():
            extra = load_overhead(int(records))
            for metric in ("train", "forward"):
                if metric in row:
                    row[metric] += extra
            row["estimated_load_extra"] = extra
    dump(out / ("baseline_costs.json" if ablation else "costs.json"), shape)
    classes = 2 * ORDERS[law]
    model = (
        ablation.build(classes)
        if ablation
        else (FloorCore(arm, classes, whitened, clean_encode) if variant else build(arm, classes))
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, foreach=False)
    torch.save(model.state_dict(), out / "start.pt")
    progress = out / "progress.jsonl"

    def event(**row):
        with progress.open("a") as stream:
            print(json.dumps(row, sort_keys=True, allow_nan=False), file=stream)

    gate = Gate()
    advances = []
    data = hashlib.sha256()
    training_s = 0.0
    check_s = 0.0
    flops = 0
    first = None
    for i in range(updates):
        k = GATE_K if later else KS[i % len(KS)]
        stage = (gate.depth if mode == "mastery" else 0) if later else None

        def step(i=i, k=k, stage=stage):
            batch = training(seed, law, i, k, batch_size, stage)
            update_hash(data, batch)
            train = exact_step if exact else learn
            return train(model, opt, batch, device)

        stats, seconds = timed(device, step)
        training_s += seconds
        flops += batch_size * shape[str(k)]["train"]
        done = i + 1
        event(phase="fit", update=done, k=k, stage=stage, seconds=seconds, **stats)
        if done % CHECK and done != updates:
            continue
        position = {
            "update": done,
            "examples": done * batch_size,
            "baseline_train_flops" if ablation else "train_flops": flops,
        }
        if later:
            row, seconds = timed(
                device, lambda done=done: promotion(model, law, seed, done, gate, device)
            )
            if row["advanced"]:
                advances.append({**position, "depth": row["mastered"]})
            event(phase="promotion", seconds=seconds, **position, **row)
        else:
            row, seconds = timed(device, lambda: floor_monitor(model, law, seed, device, exact))
            key = "indexed" if exact else "auto"
            if (
                first is None
                and min(row["d1"][key], row["d2"][key], row["fork2"][key + "_both"]) >= THRESHOLD
            ):
                first = position
            event(phase="monitor", seconds=seconds, **position, readings=row)
        check_s += seconds

    torch.save(model.state_dict(), out / "final.pt")
    results = {}
    for index, (spec, batch) in enumerate(evaluation_panels(seed, law)):
        k, depth, kind, novel = spec
        paired = kind in ("fork", "fork2", "middle3")
        row, arrays = final_panel(model, arm, batch, law, device, paired, exact)
        if ablation:
            arrays.update(ablation.observe(model, batch, device))
        np.savez(out / f"panel-{index}.npz", **arrays)
        results[index] = {
            **row,
            "k": k,
            "depth": depth,
            "kind": kind,
            "novel": novel,
            "legacy": index < 52,
        }
        event(phase="test", index=index, **results[index])
    if ablation and ablation.config() != plan["writer"]:
        raise ValueError("writer changed")
    if pins() != plan["source"]:
        raise ValueError("source changed")
    result = {
        "train_examples": batch_size * updates,
        "training_data": data.hexdigest(),
        "baseline_train_flops" if ablation else "train_flops": flops,
        "train_s": training_s,
        "check_s": check_s,
        "masked_encoder_weights": 2 * WIDTH * model.encode[0].out_features if clean_encode else 0,
        "whitened": whitened,
        "clean_encode": clean_encode,
        "params": sum(p.numel() for p in model.parameters()),
        "first_floor90": first,
        "promotions": advances,
        "mastered": gate.mastered if later else None,
        "unmastered_at_cap": list(range(gate.mastered + 1, 9)) if later else None,
        "exact_diagnostic": exact,
        "panels": results,
        "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "wall_s": perf_counter() - start,
        "files": {f.name: digest(f) for f in out.iterdir()},
    }
    dump(out / "report.json", result)
    return {
        "arm": arm,
        "mode": mode,
        "law": law,
        "seed": seed,
        "smoke": smoke,
        "whitened": whitened,
        "clean_encode": clean_encode,
        "report": digest(out / "report.json"),
        "wall_s": result["wall_s"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--law", choices=ORDERS, default="D4")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--whitened", action="store_true")
    parser.add_argument("--clean-encode", action="store_true")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--seed", type=int, choices=SEEDS)
    choice.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.out,
                args.mode,
                args.arm,
                args.law,
                args.seed or 841103,
                args.device,
                args.smoke,
                whitened=args.whitened,
                clean_encode=args.clean_encode,
            )
        )
    )


if __name__ == "__main__":
    main()
