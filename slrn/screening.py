"""Sequential G2a driver. Use the same root to resume or extend an interrupted run."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from eval.decision import TARGET, validation_passes
from eval.frozen import GROUPS, expected
from eval.screen import evaluate

from .model import ToyModel, configurations
from .train import BUDGETS, prepare, run


def workload(task, variant):
    """Primary forwards and replays. A-T spacing and A-K sequence load have their own manifests."""
    groups = {k: v["histories"] for k, v in expected(task, 11, 1000).items()}
    far = 3000 if task == "A-K" else 4000
    repeats = 0 if variant == "T0" else 1 if variant == "T1" else 2
    return groups, far * repeats


def probe(task, variant, permutation, device, batch_size):
    """Use only validation histories. This estimates cost and never selects a model."""
    prepare(11, device)
    model = ToyModel(variant, task, permutation).to(device).eval()
    groups, replays = workload(task, variant)
    with TemporaryDirectory() as tmp:

        def sample(count):
            return evaluate(
                model, Path(tmp), seed=11, count=count, smoke=True, batch_size=batch_size
            )

        sample(2)
        start = perf_counter()
        data = sample(16)
        elapsed = perf_counter() - start
    rate = data["manifests"]["validation"]["histories"] / elapsed
    return {
        "task": task,
        "variant": variant,
        "permutation": permutation,
        "histories": groups,
        "replay_sequences": replays,
        "sequences_per_s": rate,
        "estimated_eval_minutes": (sum(groups.values()) + replays) / rate / 60,
    }


def summarize(paths, destination):
    """Refresh after each result so an interrupted matrix still has usable reports."""
    temp = destination.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "run_id",
                "updates",
                "phase",
                "final_loss",
                "positions_per_s",
                "train_s",
                "eval_s",
                "histories",
                "replays",
                "validation_nll",
                "validation_near",
                "validation_far_or_seen",
                "report",
            ]
        )
        for path in paths:
            data = json.loads(path.read_text())
            ev = data["evaluation"]
            split, n = TARGET[data["task"]]
            accuracy = {
                c["split"]: c["accuracy"]
                for c in ev["cells"]
                if c["name"] == "validation" and c["n"] == n
            }
            writer.writerow(
                [
                    data["run_id"],
                    data["optimizer_updates"],
                    data["evaluation_phase"],
                    data["final_loss"],
                    data["positions_per_s"],
                    data["train_wall_s"],
                    data["evaluation_wall_s"],
                    sum(m["histories"] for m in ev["manifests"].values()),
                    ev["replay_sequences"],
                    data["validation_query_nll"],
                    accuracy["near"],
                    accuracy[split],
                    path,
                ]
            )
    temp.replace(destination)


def matrix(root, tasks, mode, device, batch_size):
    """In auto mode only matched control validation can change an arm's budget."""
    root.mkdir(exist_ok=True, parents=True)
    results = []
    summary = root / f"{'-'.join(tasks)}-{mode}.csv"
    for task in tasks:

        def launch(variant, permutation, updates, validation_only=False, *, task=task):
            return run(
                root,
                task,
                variant,
                permutation,
                updates=updates,
                device=device,
                batch_size=batch_size,
                validation_only=validation_only,
            )

        if mode == "auto":
            for updates in (BUDGETS["screening"], BUDGETS["escalation"]):
                controls = {v: launch(v, "P1", updates, True) for v in ("T0", "T1")}
                if all(
                    validation_passes(task, v, json.loads(path.read_text())["evaluation"])
                    for v, path in controls.items()
                ):
                    break
                print(f"{task} controls missed validation at {updates}", flush=True)
            else:
                print(f"{task} stopped at the escalation limit", flush=True)
                results.extend(controls.values())
                summarize(results, summary)
                continue
        else:
            updates = BUDGETS[mode]
        for variant, permutation in configurations(task):
            path = launch(variant, permutation, updates)
            results.append(path)
            summarize(results, summary)
            print(f"Complete {path}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--task", choices=GROUPS, help="default runs A-K then A-T")
    parser.add_argument("--budget", choices=("auto", *BUDGETS), default="auto")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--probe", action="store_true", help="estimate evaluation cost only")
    args = parser.parse_args()
    if args.eval_batch < 1:
        parser.error("--eval-batch must be positive")
    tasks = [args.task] if args.task else list(GROUPS)
    if args.probe:
        for task in tasks:
            for variant, permutation in configurations(task):
                row = probe(task, variant, permutation, args.device, args.eval_batch)
                print(json.dumps(row, allow_nan=False), flush=True)
        return
    matrix(args.root, tasks, args.budget, args.device, args.eval_batch)


if __name__ == "__main__":
    main()
