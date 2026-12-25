"""Frozen shared-head replacement on M7b generator checkpoints."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from slrn.iterations_run import ROOT, configure
from slrn.m7 import Tracker
from slrn.m7_run import data, protocol
from slrn.priority_a import fit_continuous, unit
from slrn.priority_a_run import discovery_cost
from slrn.track_b_run import load, sha, write

REPORT = "465234b1ee908ef43cdae178ff28c972558e40f3637e2662f06df63e1f22ae09"


def observe(net, seed):
    original = net.tables()
    n = len(original[0])
    x = np.random.default_rng(seed).integers(n, size=(16, 64))
    h = net.start.expand(64, -1)
    pairs = []
    for col in x:
        y = net.run(torch.from_numpy(col[:, None]), original, h)
        pairs.append(torch.stack([h, y], 1))
        h = y
    obs = torch.cat(pairs).numpy().astype(float)
    obs = np.stack([obs[x.ravel() == i][:64] for i in range(1, n)])
    if obs.shape != (n - 1, 64, 2, 12):
        raise ValueError("trace coverage")
    return obs


def replace(obs, shapes, kind, seed):
    cost = cubic = j = 0
    tables = []
    for lanes, d in shapes:
        blocks = []
        for _ in range(lanes):
            z = unit(obs[..., j : j + d])
            t, calls = fit_continuous(z[:, :, 0], z[:, :, 1], kind, seed + j)
            work, fact = discovery_cost("vector", kind, z.shape[1], len(z), d, 0, calls)
            cost += work
            cubic += fact
            j += d
            blocks.append(t)
        tables.append(torch.from_numpy(np.stack(blocks, 1)).float())
    if j != obs.shape[-1]:
        raise ValueError("wrong lane widths")
    return tables, cost, cubic


def predict(net, t, x):
    return torch.cat(
        [net.head(net.run(v, t)).argmax(1) for v in torch.as_tensor(x).split(240)]
    ).numpy()


def run(src, out):
    if out.resolve().is_relative_to(ROOT) or sha(src / "report.json") != REPORT:
        raise ValueError("external directory and original M7b report required")
    old = json.loads((src / "report.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    configure("cpu")
    rows = {}
    for i in (3, 4, 5):
        p = protocol("gen", 2, "cpu")
        p.update(rep=i, seed=871000 + i * 100)
        book, _, tests, sig = data(p)
        if sig != old["data"][str(i)]["original"]:
            raise ValueError("M7 data mismatch")
        for arm in ("HH4", "O5"):
            key = f"{i}-{arm}-1250"
            f = src / (key + ".npz")
            if sha(f) != old["files"][f.name]:
                raise ValueError("checkpoint")
            net = Tracker(arm, book, p["seed"] + 2).eval().requires_grad_(False)
            weights = load(f)
            net.load_state_dict({k: torch.from_numpy(weights[k]) for k in net.state_dict()})
            orig = net.tables()
            shapes = [(v.size(1), v.size(2)) for v in orig]
            ref = old["rows"][key]
            begin = perf_counter()
            obs = observe(net, p["seed"] + 4000)
            capture = perf_counter() - begin
            base = {}
            for kind in ("original", "polar", "CC"):
                begin = perf_counter()
                t, cost, cubic = (
                    (orig, 0, 0)
                    if kind == "original"
                    else replace(obs, shapes, kind, p["seed"] + 4001)
                )
                elapsed = perf_counter() - begin
                delta = max(float((v - u).abs().max()) for v, u in zip(orig, t, strict=True))
                metrics = {}
                begin = perf_counter()
                for n, (x, y) in tests.items():
                    pred = predict(net, t, x)
                    if kind == "original":
                        base[n] = pred
                    ok = pred == y
                    count = int(ok.reshape(-1, 2).all(1).sum())
                    metrics[n] = {
                        "n": len(y),
                        "hits": int(ok.sum()),
                        "strict": count,
                        "changed": int((base[n] != pred).sum()),
                        "original_report_pairs": ref["panels"][n]["shared"]["pairs"],
                    }
                tag = key + "-" + kind
                rows[tag] = {
                    "data": sig,
                    "checkpoint": sha(f),
                    "max_delta": delta,
                    "discovery_dense_est": cost,
                    "factor_cubic_units": cubic,
                    "discovery_s": elapsed,
                    "eval_s": perf_counter() - begin,
                    "panels": metrics,
                    "base_costs": ref["costs"],
                    "base_train_s": ref["training_s"],
                    "capture_s": capture if kind != "original" else 0,
                    "capture_tokens": 1024 if kind != "original" else 0,
                }
                print(
                    tag,
                    delta,
                    sum(m["changed"] for m in metrics.values()),
                    sum(m["strict"] for m in metrics.values()) / 15360,
                    flush=True,
                )
            write(out / "trace.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.src, args.out)
