"""CPU-only retrospective analysis of the three archived A-K screens."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

PINS = {
    "c2": "0adadf5ade247a9655f04a9f20cfb8dfb4293fccf5c46f724f3413c92d45455f",
    "sweep": "bfee011ffc10daf1e23b7d344ea24d0a5f88689d7d6548a0fc7fc0b44280253b",
    "replication": "3ba322e01a4c48573b761a6c31b583886f4ad064ff0566721b44855028908503",
}
PAIRS = {
    f"Delta-b10{s}_vs_M0{s}": (f"Delta-b10{s}", f"M0{s}")
    for s in ("", "-seed23", "-seed24", "-32x16", "-long")
}
COUNT, DRAWS, SEED = 1000, 10000, 3628
GROUPS = ("q1", "q2_8")


def _sources(roots):
    reports = {}
    for key, pin in PINS.items():
        raw = (roots[key] / "screen/report.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != pin:
            raise ValueError(f"{key} screen digest mismatch")
        r = reports[key] = json.loads(raw)
        if not r["passed"] or not r["screen"]["valid"] or r["screen"]["data_seed"] != 92:
            raise ValueError(f"invalid {key} screen")
    last = reports["replication"]
    sources = {}
    for name in (name for pair in PAIRS.values() for name in pair):
        path = f"screen/{name}/paired.jsonl"
        (key,) = (k for k, r in reports.items() if path in r["files"])
        model = reports[key]["screen"]["models"][name]
        if model != last["screen"]["models"][name]:
            raise ValueError(f"changed summary for {name}")
        sources[name] = roots[key] / "screen" / path, reports[key]["files"][path], model
    return sources, last["bootstrap"]["contrasts"]


def _case_id(i):
    raw = json.dumps((92, "screening", "A1", 32, "far", i), separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _read(path, digest, model):
    sha = hashlib.sha256()
    identity, values = [], []
    with path.open("rb") as f:
        for line in f:
            sha.update(line)
            row = json.loads(line)
            if (row["name"], row["split"], row["n"]) != ("A1", "far", 32):
                continue
            qs = row["query_metadata"]
            if (
                row["case_id"] != _case_id(len(values) // 8)
                or row["queries"] != len(qs)
                or len(qs) != 8
                or row["lags"] != [q["lag"] for q in qs]
                or row["correct"] != sum(q["correct"] for q in qs)
                or not math.isclose(
                    qs[0]["nll"],
                    row["causal"]["paths"]["11"]["old"]["nll"],
                    abs_tol=1e-5,
                    rel_tol=1e-5,
                )
            ):
                raise ValueError(f"invalid history in {path}")
            prev = -1
            for q in qs:
                pos, write, lag = q["position"], q["write_position"], q["lag"]
                age, target = q["intervening_writes"], q["target"]
                if not (
                    prev < pos < 512
                    and 0 <= write < qs[0]["position"]
                    and 128 <= lag == pos - write <= 255
                    and q["load_at_query"] == 32
                    and 0 <= age < 32
                    and 0 <= target < 256
                    and 0 <= q["prediction"] < 256
                    and q["correct"] == int(q["prediction"] == target)
                    and 0 <= q["nll"] < math.inf
                ):
                    raise ValueError(f"invalid query in {path}")
                prev = pos
                identity.append((pos, write, lag, age, target))
                values.append((q["correct"], q["nll"]))
    if sha.hexdigest() != digest or len(values) != COUNT * 8:
        raise ValueError(f"wrong digest or support for {path}")
    (cell,) = (c for c in model["cells"] if (c["name"], c["split"], c["n"]) == ("A1", "far", 32))
    data = np.asarray(values, dtype=float)
    if (
        cell["sequences"] != COUNT
        or cell["queries"] != len(values)
        or cell["correct"] != data[:, 0].sum()
        or not math.isclose(cell["nll"], data[:, 1].mean(), abs_tol=1e-7)
        or not math.isclose(
            model["first_query"]["32"]["old"]["nll"],
            data[::8, 1].mean(),
            abs_tol=1e-5,
            rel_tol=1e-5,
        )
    ):
        raise ValueError(f"summary mismatch for {path}")
    return identity, data


def _draws(n, draws):
    # Row zero gives the observed estimate. Each other row selects complete histories.
    rng = np.random.Generator(np.random.PCG64(SEED))
    result = np.ones((1 + draws, n), dtype=np.int32)
    for start in range(1, len(result), 100):
        batch = result[start : start + 100]
        indices = rng.integers(n, size=batch.shape, dtype=np.int64)
        indices += np.arange(len(batch))[:, None] * n
        batch[:] = np.bincount(indices.ravel(), minlength=batch.size).reshape(batch.shape)
    return result


def _divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def _effects(estimates, support):
    good = estimates[1:][np.isfinite(estimates[1:, 0])]
    ci = None
    if support >= 10 and len(good) >= 0.99 * (len(estimates) - 1):
        ci = np.percentile(good, [2.5, 97.5], axis=0).T.tolist()
    result = {"usable_draws": len(good), "effects": {}}
    if np.isfinite(estimates[0, 0]):
        for i, label in enumerate(PAIRS):
            result["effects"][label] = {
                k: {"estimate": float(estimates[0, j]), "ci95": ci[j] if ci else None}
                for j, k in enumerate(("accuracy_pp", "nll_nats"), 2 * i)
            }
    return result


def _observed(values, indices):
    out = {"queries": len(indices), "histories": len(np.unique(indices // 8))}
    if len(indices):
        models = out["models"] = {}
        changes = out["discordant"] = {}
        for label, (a, b) in PAIRS.items():
            for arm in (a, b):
                acc, loss = values[arm][indices].mean(axis=0)
                models[arm] = {"accuracy": float(acc), "nll": float(loss)}
            d = values[a][indices, 0] - values[b][indices, 0]
            changes[label] = {"gained": int((d > 0).sum()), "lost": int((d < 0).sum())}
    return out


def _summary(rates, support):
    return {
        k: _effects(rate, n)
        for k, rate, n in zip(
            (*GROUPS, "q1_minus_q2_8"),
            (*rates, rates[0] - rates[1]),
            (*support, min(support)),
            strict=True,
        )
    }


def analyze(identity, values, *, draws=DRAWS):
    n = len(identity) // 8
    weights = _draws(n, draws)
    delta = np.column_stack([(values[a] - values[b]) * [100, 1] for a, b in PAIRS.values()])
    strata = np.array([4 * age + (lag - 128) // 32 for _, _, lag, age, _ in identity])
    later = np.arange(len(identity)) % 8 != 0
    counts = np.zeros((2, draws + 1, 1))
    totals = np.zeros((2, draws + 1, delta.shape[1]))
    mix = np.zeros_like(totals)
    mass = np.zeros_like(counts[0])
    shared = np.zeros(len(identity), dtype=bool)
    cells = []
    for s in range(128):
        low = 128 + 32 * (s % 4)
        cell = {"intervening_writes": s // 4, "lag": [low, low + 31]}
        cells.append(cell)
        sizes, sums = [], []
        for g, key in enumerate(GROUPS):
            idx = np.flatnonzero((strata == s) & (later == g))
            w = weights[:, idx // 8]
            count = w.sum(axis=1, keepdims=True)
            total = np.einsum("ij,jk->ik", w, delta[idx])
            counts[g] += count
            totals[g] += total
            sizes.append(count)
            sums.append(total)
            obs = _observed(values, idx)
            cell[key] = {**obs, **_effects(_divide(total, count), obs["histories"])}
        # Overlap weights n1*n2/(n1+n2), recomputed in every bootstrap replicate.
        either = np.maximum(1, sizes[0] + sizes[1])
        overlap = sizes[0] * sizes[1] / either
        if overlap[0, 0]:
            shared |= strata == s
        cell["overlap_mass"] = float(overlap[0, 0])
        mass += overlap
        for g in range(2):
            mix[g] += sums[g] * (sizes[1 - g] / either)
    support = [_observed(values, np.flatnonzero(shared & (later == g))) for g in range(2)]
    raw = _summary(_divide(totals, counts), [n, n])
    standardized = _summary(_divide(mix, mass), [v["histories"] for v in support])
    for g, key in enumerate(GROUPS):
        raw[key].update(_observed(values, np.flatnonzero(later == g)))
        standardized[key]["eligible"] = support[g]
    for cell in cells:
        cell["weight"] = cell.pop("overlap_mass") / float(mass[0, 0]) if mass[0, 0] else None
    return {
        "method": {
            "screen_sha256": PINS,
            "pairs": PAIRS,
            "draws": draws,
            "seed": SEED,
            "unit": "whole paired history, PCG64, nominal 95% percentile",
            "effect": "b10 minus M0, unedited queries",
            "standardization": "overlap n1*n2/(n1+n2), reweighted per draw",
            "suppression": "CI omitted below 10 histories or 99% usable draws",
        },
        "all": {**_observed(values, np.arange(8 * n)), **_effects(totals.sum(axis=0) / (8 * n), n)},
        "raw": raw,
        "standardized": standardized,
        "shared_cells": sum(c["weight"] is not None and c["weight"] > 0 for c in cells),
        "cells": cells,
    }


def run(roots):
    sources, archived = _sources(roots)
    identity, values = None, {}
    for arm, source in sources.items():
        rows, values[arm] = _read(*source)
        if identity is not None and identity != rows:
            raise ValueError(f"unmatched queries for {arm}")
        identity = rows
    out = analyze(identity, values)
    for label, (a, b) in PAIRS.items():
        for key, idx in (
            ("accuracy", np.arange(COUNT * 8)),
            ("first_half_accuracy", np.flatnonzero(np.asarray(identity)[:, 3] >= 16)),
        ):
            record = archived[label][key]
            d = values[a][idx, 0] - values[b][idx, 0]
            if (len(idx), int((d > 0).sum()), int((d < 0).sum())) != (
                record["count"],
                record["gained"],
                record["lost"],
            ):
                raise ValueError(f"discordant counts changed for {label}")
        ci = out["all"]["effects"][label]["accuracy_pp"]["ci95"]
        if not np.allclose(ci, archived[label]["accuracy"]["ci95_pp"], rtol=0, atol=1e-9):
            raise ValueError(f"bootstrap mismatch for {label}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in PINS:
        parser.add_argument(f"--{key}-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run({k: getattr(args, k + "_root") for k in PINS}), allow_nan=False))
