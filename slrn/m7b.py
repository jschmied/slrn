"""M7b CPU check. An unchanged fit, a continuation, and post-fit lane readouts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.c3 import LENGTHS
from slrn.c3_fit import learning_rate, optimizer, update
from slrn.iterations_run import ROOT, configure
from slrn.m7 import Tracker
from slrn.m7_eval import relations
from slrn.m7_run import data, protocol
from slrn.track_b_run import fingerprint, load, sha, state, write


def dataset(rep):
    if rep not in (1, 2, 3, 4, 5):
        raise ValueError("rep")
    p = protocol("gen", min(2, rep), "cpu")
    p.update(rep=rep, seed=871000 + 100 * rep)
    b, t, panels, sig = data(p)
    excluded = {n: {v.tobytes() for v in x} for n, (x, _) in panels.items()}
    rng = np.random.default_rng(p["seed"] + 41)
    extension = []
    for n in LENGTHS * 150:
        while True:
            x, y = b.train(rng, n, p["batch"])
            if str(n) not in excluded or all(row.tobytes() not in excluded[str(n)] for row in x):
                break
        extension.append((x, y))
    tail = fingerprint(
        {str(i) + k: v for i, xy in enumerate(extension) for k, v in zip("xy", xy, strict=True)}
    )
    return b, t + extension, panels, {"plan": p, "original": sig, "continuation": tail}


def correct(z, y):
    return (z.argmax(1) == y) & ((z == z.max(1, keepdims=True)).sum(1) == 1)


def normalize(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def calibrate(h, y, start, widths):
    """Leave the query out of its own class sum. Other prototypes are unchanged."""
    if not np.all(np.bincount(y, minlength=120) == 8):
        raise ValueError("unbalanced calibration")
    centers = []
    scores = []
    for x, s in zip(
        np.split(h, np.cumsum(widths)[:-1], axis=1),
        np.split(start, np.cumsum(widths)[:-1]),
        strict=True,
    ):
        sums = np.zeros((120, x.shape[1]), dtype=float)
        np.add.at(sums, y, x)
        center = normalize(sums)
        logits = x @ center.T
        logits[np.arange(len(y)), y] = (x * normalize(sums[y] - x)).sum(1)
        concentration = float(
            np.linalg.norm(sums / 8, axis=1).mean() / np.linalg.norm(s.astype(float))
        )
        scores.append((int(correct(logits, y).sum()), concentration))
        centers.append(center.astype(np.float32))
    chosen = max(range(len(scores)), key=scores.__getitem__)
    return chosen, centers, scores


def metric(z, y):
    if not np.isfinite(z).all():
        raise ValueError("nonfinite")
    hit = correct(z, y)
    strict = hit.reshape(-1, 2).all(1)
    return {
        "hits": int(hit.sum()),
        "pairs": int(strict.sum()),
        "accuracy": float(hit.mean()),
        "strict": float(strict.mean()),
    }


@torch.no_grad()
def diagnose(net, train, panels, book):
    tables = net.tables()
    widths = [t.size(2) for t in tables for _ in range(t.size(1))]
    start = perf_counter()
    h, y = zip(
        *[(net.run(torch.from_numpy(x), tables).numpy(), y) for x, y in train[-4:]], strict=True
    )
    choice, centers, loo = calibrate(
        np.concatenate(h), np.concatenate(y), net.start.numpy(), widths
    )
    calibration = perf_counter() - start
    rows = {}
    start = perf_counter()
    for n, (x, y) in panels.items():
        h = torch.cat([net.run(t, tables) for t in torch.from_numpy(x).split(240)])
        row = {"shared": metric(net.head(h).numpy(), y)}
        for i, (lane, w) in enumerate(zip(h.split(widths, 1), centers, strict=True)):
            row[f"lane{i + 1}"] = metric(lane.numpy() @ w.T, y)
        row["selected"] = row[f"lane{choice + 1}"]
        rows[n] = row
    elapsed = perf_counter() - start
    passed = {
        k: all(
            min(row[k]["accuracy"], row[k]["strict"]) >= 0.99
            for n, row in rows.items()
            if int(n) <= 256
        )
        for k in ("selected", "shared")
    }
    return {
        "choice": choice + 1,
        "loo": loo,
        "calibration_s": calibration,
        "evaluation_s": elapsed,
        "passed": passed,
        "relations": relations(book, tables),
        "panels": rows,
    }


def costs(net, train):
    tokens = sum(x.size for x, _ in train)
    count = sum(len(x) for x, _ in train)
    step = 96 if net.arm == "HH4" else 108
    return {
        "parameters": sum(v.numel() for v in net.parameters()),
        "tokens": tokens,
        "examples": count,
        "dense_train_flops": 3 * (tokens * step + count * 2 * 12 * 120) - step * count,
        "calibration_replay_flops": sum(x.size for x, _ in train[-4:]) * step,
        "calibration_class_dot_flops": 2 * 960 * 120 * 12,
        "apply_flops": step,
        "shared_head_flops": 2 * 12 * 120,
        "state_bytes": 48,
        "cached_operator_bytes": 5 * step * 2,
        "shared_head_bytes": 120 * 12 * 4,
    }


def execute(out, verify_sha=None):
    configure("cpu")
    if verify_sha is not None:
        if sha(out / "report.json") != verify_sha:
            raise ValueError("report")
        report = json.loads((out / "report.json").read_text())
    else:
        if out.resolve().is_relative_to(ROOT):
            raise ValueError("external output")
        out.mkdir(parents=True, exist_ok=False)
        report = {
            "files": {},
            "data": {},
            "rows": {},
            "source": sha(Path(__file__)),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        }
    if sha(Path(__file__)) != report["source"]:
        raise ValueError("source")
    for rep in (1, 2, 3, 4, 5):
        book, train, panels, meta = dataset(rep)
        if verify_sha is None:
            report["data"][str(rep)] = meta
        if report["data"][str(rep)] != meta:
            raise ValueError("data")
        for arm in ("HH4", "O5"):
            net = Tracker(arm, book, meta["plan"]["seed"] + 2)
            opt = optimizer(net)
            trace = []
            total = 0.0
            for lo, hi in ((0, 1250), (1250, 2000)):
                key = f"{rep}-{arm}-{hi}"
                f = out / (key + ".npz")
                if verify_sha is not None:
                    if sha(f) != report["files"][f.name]:
                        raise ValueError(f.name)
                    z = load(f)
                    if z["trace"].shape != (hi, 2) or not np.isfinite(z["trace"]).all():
                        raise ValueError("trace")
                    net.load_state_dict({k: torch.from_numpy(z[k]) for k in net.state_dict()})
                else:
                    start = perf_counter()
                    for i in range(lo, hi):
                        opt.param_groups[0]["lr"] = learning_rate(i, 1250) if i < 1250 else 0.001
                        x, y = train[i]
                        trace.append(update(net, opt, torch.from_numpy(x), torch.from_numpy(y)))
                    total += perf_counter() - start
                    history = torch.stack(trace).numpy()
                    if not np.isfinite(history).all():
                        raise ValueError("nonfinite fit")
                    np.savez(f, trace=history, **state(net))
                    report["files"][f.name] = sha(f)
                row = diagnose(net, train[:hi], panels, book)
                price = costs(net, train[:hi])
                width = net.d if row["choice"] <= net.lanes else 2
                price.update(selected_head_flops=width * 240, selected_head_bytes=width * 480)
                row.update(training_s=total, costs=price)
                if verify_sha is None:
                    report["rows"][key] = row
                    print(key, row["choice"], row["passed"], flush=True)
                else:
                    for part in ("choice", "costs", "passed", "panels"):
                        if row[part] != report["rows"][key][part]:
                            raise ValueError((key, part))
    if verify_sha is None:
        write(out / "report.json", report)
        print(sha(out / "report.json"))
    else:
        print("verified all 20 checkpoints")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify")
    a = parser.parse_args()
    execute(a.out, a.verify)
