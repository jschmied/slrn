"""Paired FP64 unit-vector stress. Age zero is the last write."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from .m1 import RULES, Writer, replace


def stream(seed, b, d, rho, size):
    rng = torch.Generator().manual_seed(seed)

    def draw(n):
        return torch.randn(b, n, d, generator=rng, dtype=torch.float64)

    axis = normalize(draw(1), dim=-1)
    noise = draw(4 * d)
    keys = normalize(noise, dim=-1)
    if rho is not None:
        perp = normalize(noise - axis * (axis * noise).sum(-1, True), dim=-1)
        keys = rho**0.5 * axis + (1 - rho) ** 0.5 * perp
    book = normalize(draw(4 * d), dim=-1)
    if size:
        codes = torch.randint(size, (b, 4 * d), generator=rng)
    else:
        codes = torch.arange(4 * d).expand(b, -1)
    return keys, book, codes


def measure(m, k, v, book, codes):
    y = k @ m
    length = y.norm(dim=-1)
    zero = length < 1e-12
    direction = normalize(y, dim=-1, eps=1e-12).masked_fill(zero.unsqueeze(-1), 0)
    scores = direction @ book.mT
    target = scores.gather(2, codes.unsqueeze(-1)).squeeze(2)
    scores.scatter_(2, codes.unsqueeze(-1), -torch.inf)
    hit = (target > scores.amax(2) + 1e-12) & ~zero
    singular = torch.linalg.svdvals(m)
    rank = (singular > 1e-10).sum(-1)
    active = singular[:, 0] / singular.gather(1, (rank - 1).clamp_min(0)[:, None]).flatten()
    arrays = {
        name: x.flip(1).numpy()
        for name, x in {
            "accuracy": hit,
            "cosine": target,
            "zero": zero,
            "norm": length,
            "error": (y - v).norm(dim=-1),
        }.items()
    }
    arrays.update(spectrum=singular.numpy(), rank=rank.numpy(), condition=active.numpy())
    return arrays


def simulate(keys, book, codes, size, rate, rule):
    b, _, d = keys.shape
    m = keys.new_zeros(b, d, d)
    values = book[torch.arange(b)[:, None], codes]
    writer = Writer(rule, rate)
    for n, (k, v) in enumerate(zip(keys.unbind(1), values.unbind(1), strict=True), 1):
        s = writer.gate(m, k, v, None)
        m = replace(m, k, v, s, rule == "two")
        if n in (d // 4, d // 2, d, 2 * d, 4 * d):
            a = measure(m, keys[:, :n], values[:, :n], book[:, : size or n], codes[:, :n])
            if not all(np.isfinite(x).all() for x in a.values()):
                raise ValueError("nonfinite metric")
            if rule == "two" and a["spectrum"].max() > 1 + 1e-10:
                raise ValueError("bound")
            yield n, a


def run(out, seed=842701, trials=32, d=32):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for rho in (None, 0.0, 0.3, 0.6, 0.9):
        for size in (1, 2, 4, 16, 0):
            x = stream(seed, trials, d, rho, size)
            stream_id = hashlib.sha256(b"".join(z.numpy().tobytes() for z in x)).hexdigest()
            for rate in ("full", "half", "frozen"):
                for rule in RULES:
                    for n, a in simulate(*x, size, rate, rule):
                        name = f"cell-{len(rows)}.npz"
                        np.savez_compressed(out / name, **a)
                        rows.append(
                            dict(
                                file=name,
                                stream=stream_id,
                                rho=rho,
                                size=size,
                                rate=rate,
                                rule=rule,
                                n=n,
                                sha256=hashlib.sha256((out / name).read_bytes()).hexdigest(),
                                top=float(a["spectrum"][:, 0].mean()),
                                rank=float(a["rank"].mean()),
                                deficient=float((a["rank"] < d).mean()),
                                active_cond=float(np.median(a["condition"])),
                                **{
                                    f"{key}_{pos}": float(fn(a[key]).mean())
                                    for key in ("cosine", "accuracy", "norm", "zero", "error")
                                    for pos, fn in [
                                        ("all", lambda a: a),
                                        ("oldest", lambda a: a[:, -1]),
                                        ("newest", lambda a: a[:, 0]),
                                    ]
                                },
                            )
                        )
    report = {
        "seed": seed,
        "trials": trials,
        "d": d,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cells": rows,
        "source": {
            f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ("m1.py", "m1_stress.py")
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=842701)
    print(len(run(**vars(p.parse_args()))["cells"]))
