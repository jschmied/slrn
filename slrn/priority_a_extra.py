"""Descriptive controls added after the initial Priority A screen."""

import argparse
from itertools import combinations
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np

from data.dihedral import alphabet
from data.priority_a import LAWS, panels, triples
from slrn import lanes, lanes_run
from slrn.c3_fit import batch, learning_rate, optimizer, update
from slrn.iterations_run import ROOT, configure
from slrn.priority_a import advance, polar, readout
from slrn.priority_a_run import plan, score, streams
from slrn.track_b_run import sha, write


def consensus(x, y, seed):
    """RANSAC for exact orthogonal inliers, conservative nullspace completion."""
    rng = np.random.default_rng(seed)
    a, m, d = x.shape
    counts = []
    result = [np.eye(d)]
    trials = min(128, comb(m, d))
    for src, dst in zip(x, y, strict=True):
        subsets = (
            combinations(range(m), d)
            if comb(m, d) <= 128
            else (rng.choice(m, d, replace=False) for _ in range(trials))
        )
        best = np.zeros(m, dtype=bool)
        for subset in subsets:
            ix = list(subset)
            t = polar(dst[ix].T @ src[ix])
            keep = np.linalg.norm(src @ t.T - dst, axis=1) < 1e-7
            if keep.sum() > best.sum():
                best = keep
        counts.append(int(best.sum()))
        result.append(polar(dst[best].T @ src[best]))
    return np.stack(result), {
        "inliers": counts,
        "trials": trials,
        "discovery_dense_est": 2 * d * d * (a * trials * (d + m) + sum(counts)),
        "factor_cubic_units": a * (trials + 1) * d**3,
    }


def full(p, w):
    law = p["law"]
    cfg = lanes_run.protocol("screen", law, min(p["rep"], 2))
    cfg.update(rep=p["rep"], seed=p["seed"], device="cpu", lengths=[])
    book, train, _, _ = lanes_run.streams(cfg)
    # Translate only after training. The A filler is a public identity bypass.
    letters = alphabet(w.orbit.shape[1])[0]
    idx = np.array([book["tokens"][np.flatnonzero(letters == op)[0]] for op in w.action[1:, 0]])
    token_map = np.r_[book["tokens"][np.flatnonzero(letters == 0)[0]] if law == "S3" else 6, idx]
    seen = {r.tobytes() for b in train if b["x"].shape[1] == 32 for r in b["x"]}
    for _, x, _, _ in panels(w, p["seed"] + 2):
        if x.shape[1] == 32 and any(r.tobytes() in seen for r in token_map[x].astype(np.uint8)):
            raise ValueError("overlap")
    net = lanes.build("SO4x3", cfg)
    opt = optimizer(net)
    begin = perf_counter()
    for i, b in enumerate(train):
        opt.param_groups[0]["lr"] = learning_rate(i, len(train))
        update(net, opt, *batch(b, "group", "cpu"))
    elapsed = perf_counter() - begin
    table = net.transitions().detach().double().numpy()
    t = np.concatenate([np.eye(4)[None, None].repeat(3, 1), table[idx]])
    tokens = sum(b["x"].size for b in train)
    examples = sum(len(b["x"]) for b in train)
    return (
        t,
        net.start.flatten().double().numpy(),
        {
            "steps": len(train),
            "params": sum(v.numel() for v in net.parameters()),
            "training_s": elapsed,
            "train_tokens": tokens,
            "train_dense_flops": (3 * tokens - examples) * 96 + 6 * examples * 12 * len(w.labels),
        },
    )


def run(out):
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("external directory required")
    out.mkdir(parents=True, exist_ok=False)
    configure("cpu")
    report = {}
    for i in (1, 2, 3):
        for law in LAWS:
            p = plan(law, i, False)
            w, _, cal, tests, sig = streams(p)
            (x, y), _ = triples(w, p["seed"] + 6, "corrupt")
            begin = perf_counter()
            t, meta = consensus(x, y, p["seed"] + 8)
            meta.update(discovery_s=perf_counter() - begin, params=0, train_tokens=0)
            arms = {"robust": (t, w.orbit[0], meta)}
            if law != "S5":
                arms["full"] = full(p, w)
            for name, (t, h, meta) in arms.items():
                key = f"{law}-{i}-{name}"
                begin = perf_counter()
                head = readout(advance(t, h, cal[0]), cal[1], len(w.labels))
                meta.update(calibration_s=perf_counter() - begin, calibration_tokens=cal[0].size)
                begin = perf_counter()
                metrics = score(t, h, head, tests)
                meta.update(eval_s=perf_counter() - begin)
                f = out / (key + ".npz")
                np.savez_compressed(f, table=t, start=h, head=head)
                report[key] = dict(
                    meta,
                    data=sig,
                    fit=sha(f),
                    panels=metrics,
                    apply_flops=2 * t[0].size,
                    read_flops=2 * head.size,
                    state_bytes=h.nbytes,
                    model_bytes=h.nbytes + head.nbytes + t.nbytes,
                )
                print(key, sum(v["strict"] for v in metrics.values()) / 2520, flush=True)
            write(out / "extra.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
