"""Natural load-64 replay, age effects and an independent load-32 reference."""

from hashlib import sha256
from itertools import batched

import numpy as np

from slrn import capacity_run as cap
from slrn import load64_run as job
from slrn import wide_run

from . import capacity_screen as paired
from . import frozen_natural as natural
from . import wide_screen as wide


def _read(path, load, check):
    """Keep actual chronological rank and lag, independent of query slot."""
    rank, lag = [], []

    def collect(row):
        by_key = {k: (j, t) for j, (t, k, _) in enumerate(row["writes"], 1)}
        rank.append([by_key[k][0] for _, k in row["queries"]])
        lag.append([t - by_key[k][1] for t, k in row["queries"]])

    seed, count, edit = (
        (job.DATA, job.COUNT, job.SLOT) if load == 64 else (cap.DATA, cap.COUNT, cap.SLOT_SEED)
    )
    slots = natural._slots(edit, count=count)
    scores, _, groups, slots, digest, ids, _ = natural._read_rows(
        path, check, paired._NAMES, seed, slots, 0, count=count, load=load, observe=collect
    )
    rank, lag = np.asarray(rank), np.asarray(lag)
    if (
        not np.array_equal(groups, (rank - 1) // (load // 4))
        or not (np.bincount(slots, minlength=8) == count // 8).all()
    ):
        raise ValueError("load quartiles or edit slots changed")
    return scores, groups, rank, lag, slots, digest, ids


def _delta(records):
    """Unmasked b10 minus M0 per query, three fit pairs and two endpoints."""
    columns = []
    for matrix, delta in zip(records[::2], records[1::2], strict=True):
        hits = (delta["accuracy"].astype(float) - matrix["accuracy"]) * 100
        columns.append(np.stack([hits, delta["nll"] - matrix["nll"]], axis=-1))
    return np.stack(columns, axis=2)


def _reference(source, check):
    scores, _, ranks, lags, _, digest, ids = _read(source / "screen/natural.jsonl", 32, check)
    if digest != job.REFERENCE:
        raise ValueError("changed load-32 reference")
    values = []
    for name in paired._NAMES:
        hits, _, nll, *_ = zip(*scores.pop(name), strict=True)
        values.append({"accuracy": np.asarray(hits), "nll": np.asarray(nll)})
    return ranks, lags, _delta(values[:6]), _delta(values[6:]), ids


def _profile(rank, lag, cut):
    eligible = rank <= cut
    if not eligible.any() or lag.min() < 128 or lag.max() > 255:
        raise ValueError("empty age group or wrong lag")
    cell = ((lag - 128) // 32) * 8 + np.arange(8)
    counts = np.bincount(cell[eligible], minlength=32)
    return (
        {
            "queries": int(eligible.sum()),
            "histories": int(eligible.any(axis=1).sum()),
            "mean_lag": float(lag[eligible].mean()),
            "by_slot": eligible.sum(axis=0).tolist(),
            "lag_band_by_slot": counts.reshape(4, 8).tolist(),
        },
        eligible,
        cell,
        counts,
    )


def _balance(ref, current, cut):
    """Fixed overlap weights for descriptive sensitivity, never the primary gate."""
    a, ma, ia, na = _profile(*ref[:2], 8)
    b, mb, ib, nb = _profile(*current[:2], cut)
    pa, pb = na / na.sum(), nb / nb.sum()
    keep = np.minimum(na, nb) >= job.MIN_CELL
    mass = np.where(keep, np.minimum(pa, pb), 0.0)
    result = {
        "load32": a,
        "load64": b,
        "joint_total_variation": float(abs(pa - pb).sum() / 2),
        "lag_change": b["mean_lag"] - a["mean_lag"],
        "supported_cells": int(keep.sum()),
        "common_mass": float(mass.sum()),
        "coverage": [float(p[keep].sum()) for p in (pa, pb)],
        "standardized": None,
    }
    if not keep.any():
        return result
    mass /= mass.sum()

    def standard(mask, cell, counts, delta):
        per_query = (mass / np.maximum(counts, 1))[cell] * mask
        return np.einsum("hq,hqpe->pe", per_query, delta).mean(axis=0)

    x = standard(ma, ia, na, ref[2])
    y = standard(mb, ib, nb, current[3])
    result["standardized"] = {
        "load32_K32": x.tolist(),
        "load64_K64": y.tolist(),
        "change": (y - x).tolist(),
        "weights": mass.reshape(4, 8).tolist(),
    }
    return result


def _cross(ref, current, check):
    """Independent loads. Match pairs and resample whole histories within each."""

    def sample(data, limits, stream):
        rank, _, old, new = data
        mask = rank[:, :, None] <= np.asarray(limits)
        counts = mask.sum(1)
        totals = np.einsum("hqc,khqpe->hckpe", mask, np.stack((old, new)))
        point = totals.sum(0) / counts.sum(0)[:, None, None, None]
        draws = np.empty((cap.DRAWS, *point.shape))
        rng = np.random.Generator(np.random.PCG64(stream))
        n = len(rank)
        for start in range(0, cap.DRAWS, 100):
            check()
            chunk = draws[start : start + 100]
            idx = rng.integers(n, size=(len(chunk), n))
            idx += np.arange(len(chunk))[:, None] * n
            w = np.bincount(idx.ravel(), minlength=idx.size).reshape(idx.shape).astype(float)
            den = w @ counts
            if not den.all():
                raise ValueError("empty oldest group in cross-load bootstrap")
            chunk[:] = (w @ totals.reshape(n, -1)).reshape(chunk.shape) / den[
                :, :, None, None, None
            ]
        return point, draws

    left, right = np.random.SeedSequence(job.CROSS_SEED).spawn(2)
    a, ad = sample(ref, [8], left)
    b, bd = sample(current, [16, 8], right)
    return {
        name: _changes(a[0], ad[:, 0], b[i], bd[:, i])
        for i, name in enumerate(("quarter", "absolute"))
    }


def _changes(a, ad, b, bd):
    result = {}
    for label, i, j in (("matched_ratio", 0, 1), ("fixed_K32", 0, 0), ("fixed_K64", 1, 1)):
        effect = b[j] - a[i]
        diff = bd[:, j] - ad[:, i]
        ci = np.percentile(
            np.concatenate([diff, diff.mean(axis=1, keepdims=True)], axis=1),
            [2.5, 97.5],
            axis=0,
            method="linear",
        )
        result[label] = {
            str(k): {"difference": p.tolist(), "ci95": ci[:, l].T.tolist()}
            for l, (k, p) in enumerate(
                zip((*wide_run.SEEDS, "average"), [*effect, effect.mean(0)], strict=True)
            )
        }
    return result


def _decision(gap):
    avg = gap["average"]
    a = avg["oldest_accuracy"]["ci95"]
    n = avg["oldest_nll"]["ci95"]
    pairs = [
        s
        for s, p in gap["pairs"].items()
        if p["oldest_accuracy"]["difference"] < 0 and p["oldest_nll"]["difference"] > 0
    ]
    return {
        "deficit_detected": a[1] < 0 and n[0] > 0 and len(pairs) >= 2,
        "adverse_pairs": pairs,
        "within_margin": a[0] > cap.ACC and n[1] < cap.LOSS,
        "clearly_outside": a[1] <= cap.ACC or n[0] >= cap.LOSS,
    }


def _rebuild(folder, check, source):
    rank32, lag32, m32, m64, old_ids = _reference(source, check)
    ref = (rank32, lag32, m32, m64)
    scores, groups, rank, lag, slots, digest, ids = _read(folder / "natural.jsonl", 64, check)
    masks = natural._masks(groups)
    masks["first8_accuracy"] = masks["first8_nll"] = rank <= 8
    models, values = {}, []
    for name in paired._NAMES:
        summary, metrics = natural._model(scores.pop(name), masks, slots)
        models[name] = summary
        values.append(metrics)
    old, new = values[:6], values[6:]
    effects = paired.effects(old, new, masks, check)
    current = (rank, lag, _delta(old), _delta(new))
    changes = _cross(ref, current, check)
    comparisons = {}
    for label, cut in (("quarter", 16), ("absolute", 8)):
        comparisons[label] = {"balance": _balance(ref, current, cut), "changes": changes[label]}
    return {
        "valid": True,
        "attempt_sha256": natural._attempt(folder),
        "files_sha256": {"natural.jsonl": digest},
        "ordered_ids_sha256": ids,
        "reference_ids_sha256": old_ids,
        "histories": len(slots),
        "queries": groups.size,
        "slot_counts": np.bincount(slots, minlength=8).tolist(),
        "models": models,
        "transitions": paired.transitions(old, new, masks),
        "effects": effects,
        "cross_load": comparisons,
        "decision": _decision(effects["candidate"]),
    }


def validate(folder, report, check, source):
    rebuilt = _rebuild(folder, check, source)
    if wide._json(rebuilt) != wide._json(report):
        raise ValueError("load screen differs from evidence")
    return rebuilt


def evaluate(arms, folder, check, source):
    import torch

    path = folder / "natural.jsonl"
    attempt = natural._attempt(folder)
    if set(arms) != set(paired._NAMES) or path.is_symlink() or path.exists():
        raise ValueError("need twelve frozen fits and unused load screen")
    wrapped = wide._wrap(arms, check, specs=paired._SPECS)
    device = next(iter(wrapped.values())).device
    if any(a.device != device for a in wrapped.values()):
        raise ValueError("mixed load devices")
    slots = natural._slots(job.SLOT, count=job.COUNT)
    cases = natural._cases(job.DATA, count=job.COUNT, load=64)
    digest = sha256()
    with torch.inference_mode(), path.open("xb") as out:
        for batch in batched(enumerate(cases), 32):
            check()
            for row in wide._score_batch(
                batch, slots, wrapped, device, check, seed=job.DATA, load=64
            ):
                line = wide._json(row) + b"\n"
                out.write(line)
                digest.update(line)
    report = _rebuild(folder, check, source)
    if (
        report["attempt_sha256"] != attempt
        or report["files_sha256"][path.name] != digest.hexdigest()
    ):
        raise ValueError("load evidence changed")
    return report
