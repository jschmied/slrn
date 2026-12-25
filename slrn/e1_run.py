"""Private exploratory runs. One law and arm per invocation, no device auto-selection."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.dihedral import ORDERS
from data.e1 import generate, panels

from .e1 import ARMS, build, decision, objective
from .e1_eval import correct, costs, evaluate, tensors, timed

KS = (8, 12, 16)
SEEDS = (841301, 841302)
BATCH = 96
UPDATES = 600
INTERVAL = 60
SOURCES = ("data/e1.py", "data/dihedral.py", "slrn/e1.py", "slrn/e1_eval.py", "slrn/e1_run.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source():
    root = Path(__file__).resolve().parents[1]
    return {f: digest(root / f) for f in SOURCES}


def dump(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def learn(model, optimizer, batch, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    trace = model(*tensors(batch, device))
    loss = objective(trace, torch.as_tensor(batch.answer, device=device))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return {"loss": loss.item(), "grad": norm.item()}


@torch.no_grad()
def monitor(model, law, seed, size, device):
    model.eval()
    total = 0
    for k in KS:
        batch = generate([seed, 1, k], law, size, k)
        logits = decision(model(*tensors(batch, device)))[0]
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite monitor")
        total += correct(logits, torch.as_tensor(batch.answer, device=device)).sum().item()
    return total / (size * len(KS))


def monitor_trend(progress):
    """Descriptive only. Also accepts the original runner's progress.jsonl."""
    rows = (json.loads(line) for line in progress.read_text().splitlines())
    tail = [row for row in rows if row["phase"] == "monitor"][-3:]
    result = {"plateau": None, "id_slope_pp_per_check": None, "id_span_pp": None}
    if len(tail) < 3:
        return result
    x = [row["examples"] for row in tail]
    if x[1] <= x[0] or x[1] - x[0] != x[2] - x[1]:
        raise ValueError("expected equally spaced monitor checks")
    y = [row["accuracy"] for row in tail]
    if not all(0 <= acc <= 1 for acc in y):
        raise ValueError("invalid monitor accuracy")
    # OLS on three equally spaced observations gives zero weight to the
    # midpoint. Check the full range too so reversals cannot hide a swing.
    slope = 50 * (y[2] - y[0])
    span = 100 * (max(y) - min(y))
    return {
        "plateau": abs(slope) <= 1 and span <= 3,
        "id_slope_pp_per_check": slope,
        "id_span_pp": span,
    }


def run(out, mode, arm, law, seed, device):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    smoke, probe = mode == "smoke", mode == "probe"
    size = 4 if smoke else BATCH
    updates = 3 if smoke else 9 if probe else UPDATES
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    config = {
        "mode": mode,
        "arm": arm,
        "law": law,
        "seed": seed,
        "device": device,
        "source": source(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "size": size,
        "updates": updates,
        "exploratory": True,
    }
    dump(out / "plan.json", config)
    budget = costs(law)
    dump(out / "costs.json", budget)
    if not all(r["within_budget"] for r in budget.values()):
        raise ValueError("review compute mismatch")
    model = build(arm, 2 * ORDERS[law]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, foreach=False)
    torch.save(model.state_dict(), out / "start.pt")
    progress = out / "progress.jsonl"

    def event(**row):
        with progress.open("a") as stream:
            print(json.dumps(row, sort_keys=True, allow_nan=False), file=stream)

    steps = []
    monitor_times = []
    first = None
    data = hashlib.sha256()
    shape = budget[arm]["shapes"]
    train_flops = 0
    for i in range(updates + 1):
        if i % INTERVAL == 0 or i == updates:
            acc, sec = timed(device, lambda: monitor(model, law, seed, size, device))
            monitor_times.append(sec)
            event(phase="monitor", examples=i * size, accuracy=acc, seconds=sec)
            if first is None and acc >= 0.9:
                first = i * size
        if i == updates:
            break
        k = KS[i % 3]

        def update(i=i, k=k):
            batch = generate([seed, 0, i], law, size, k)
            for x in vars(batch).values():
                data.update(x.tobytes())
            return learn(model, optimizer, batch, device)

        stats, sec = timed(device, update)
        steps.append(sec)
        train_flops += size * shape[str(k)]["train"]
        event(phase="fit", k=k, examples=(i + 1) * size, seconds=sec, **stats)
    torch.save(model.state_dict(), out / "final.pt")
    results = {}
    panel_times = {}
    for j, (k, depth, kind, novel) in enumerate(panels()):
        if probe and (novel or kind != "ordinary" or depth != k):
            continue

        def test(j=j, k=k, depth=depth, kind=kind, novel=novel):
            # Novel and familiar keys share exactly the graph, answer and query index.
            batch = generate(
                [seed, 2, k, depth, ("ordinary", "cycle", "pattern", "fork").index(kind)],
                law,
                size,
                k,
                depth,
                kind,
                novel,
            )
            row, arrays = evaluate(arm, model, batch, device, paired=kind == "fork")
            np.savez(out / f"panel-{j}.npz", **arrays)
            return row

        row, sec = timed(device, test)
        panel_times[k] = sec
        results[j] = dict(
            row,
            k=k,
            depth=depth,
            kind=kind,
            novel=novel,
            seconds=sec,
            flops_per_example=shape[str(k)]["forward"],
        )
        event(phase="test", index=j, **results[j])
    estimate = None
    if probe:
        # One warm cycle across K, then two measured cycles.
        estimate = (
            sum(steps[3:]) / 6 * UPDATES
            + monitor_times[-1] * (1 + UPDATES // INTERVAL)
            + sum(panel_times[k] for k, *_ in panels())
        )
    if source() != config["source"]:
        raise ValueError("source changed")
    summary = {
        **monitor_trend(progress),
        "first_id90_examples": first,
        "train_examples": size * updates,
        "train_flops": train_flops,
        "training_data": data.hexdigest(),
        "train_s": sum(steps),
        "probe_seconds_per_fit": estimate,
        "panels": results,
        "wall_s": perf_counter() - start,
        "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "files": {p.name: digest(p) for p in out.iterdir()},
    }
    dump(out / "report.json", summary)
    return {
        "mode": mode,
        "arm": arm,
        "law": law,
        "seed": seed,
        "report": digest(out / "report.json"),
        "probe_seconds_per_fit": estimate,
        "wall_s": summary["wall_s"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "probe", "explore"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--law", choices=ORDERS, default="D4")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if (args.mode == "explore") != (args.seed is not None):
        parser.error("--seed applies to explore and is required there")
    seed = args.seed or (841101 if args.mode == "smoke" else 841201)
    print(
        json.dumps(run(args.out, args.mode, args.arm, args.law, seed, args.device), sort_keys=True)
    )


if __name__ == "__main__":
    main()
