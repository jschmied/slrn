"""Twelve aligned fits. Form interactions before resampling entire histories."""

from hashlib import sha256
from itertools import batched

import numpy as np

from slrn import capacity_run as job
from slrn import wide_run

from . import frozen_natural as natural
from . import wide_screen as wide

_SPECS = wide_run.SPECS + job.SPECS
_NAMES = tuple(s.name for s in _SPECS)


def _intervals(columns, counts, check):
    """Reuse one multiplicity matrix across every effect, fit and metric."""
    n, e, p, m = columns.shape
    samples = np.empty((job.DRAWS, e, p + 1, m))
    rng = np.random.Generator(np.random.PCG64(job.BOOT))
    for start in range(0, job.DRAWS, 100):
        check()
        chunk = samples[start : start + 100]
        idx = rng.integers(n, size=(len(chunk), n), dtype=np.int64)
        idx += np.arange(len(chunk))[:, None] * n
        weights = np.bincount(idx.ravel(), minlength=idx.size).reshape(idx.shape).astype(float)
        totals = weights @ counts
        if not totals.all():
            raise ValueError("empty capacity endpoint")
        sums = weights @ columns.reshape(n, -1)
        chunk[:, :, :p] = sums.reshape(-1, e, p, m) / totals[:, None, None, :]
        chunk[:, :, p] = chunk[:, :, :p].mean(axis=2)
    return np.percentile(samples, [2.5, 97.5], axis=0, method="linear")


def effects(old, new, masks, check):
    """Old and new each alternate M0 and b10 within three aligned pairs."""
    counts = np.column_stack([mask.sum(axis=1) for mask in masks.values()])
    if not counts.sum(axis=0).all():
        raise ValueError("missing capacity endpoint")
    scales = np.array([1 if k.endswith("nll") else 100 for k in masks])

    def data(source):
        return np.stack(
            [np.column_stack([values[k].sum(axis=1) for k in masks]) for values in source], axis=1
        ).astype(float)

    a, b = data(old), data(new)
    d0 = a[:, 1::2] - a[:, ::2]
    d1 = b[:, 1::2] - b[:, ::2]
    labels = ("baseline", "candidate", "interaction", "b10_change", "M0_change")
    cols = (
        np.stack([d0, d1, d1 - d0, b[:, 1::2] - a[:, 1::2], b[:, ::2] - a[:, ::2]], axis=1) * scales
    )
    pts = cols.sum(axis=0) / counts.sum(axis=0)
    ci = _intervals(cols, counts, check)
    result = {}
    for i, label in enumerate(labels):

        def report(pair, point, i=i):
            return {
                k: {
                    "count": int(counts[:, j].sum()),
                    "histories": int(np.count_nonzero(counts[:, j])),
                    "unit": "nats" if k.endswith("nll") else "pp",
                    "difference": float(point[j]),
                    "ci95": ci[:, i, pair, j].tolist(),
                }
                for j, k in enumerate(masks)
            }

        result[label] = {
            "pairs": {str(seed): report(p, pts[i, p]) for p, seed in enumerate(wide_run.SEEDS)},
            "average": report(-1, pts[i].mean(axis=0)),
        }
    return result


def _decision(results):
    def interval(label, key):
        return results[label]["average"][key]["ci95"]

    def improves(label):
        return interval(label, "oldest_accuracy")[0] > 0 and interval(label, "oldest_nll")[1] < 0

    concordant = [
        seed
        for seed, pair in results["interaction"]["pairs"].items()
        if pair["oldest_accuracy"]["difference"] > 0 and pair["oldest_nll"]["difference"] < 0
    ]
    reproduced = (
        interval("baseline", "oldest_accuracy")[1] < 0 and interval("baseline", "oldest_nll")[0] > 0
    )
    gates = {
        "reproduced": reproduced,
        "interaction": improves("interaction"),
        "concordance": len(concordant) >= 2,
        "b10_improved": improves("b10_change"),
    }
    failures = []

    def floor(label, key, limit):
        lo, hi = interval(label, key)
        name = label + "_" + key
        gates[name] = lo > limit
        if hi <= limit:
            failures.append(name)

    floor("candidate", "oldest_accuracy", job.ACC)
    lo, hi = interval("candidate", "oldest_nll")
    gates["candidate_oldest_nll"] = hi < job.LOSS
    if lo >= job.LOSS:
        failures.append("candidate_oldest_nll")
    for label in ("candidate", "b10_change"):
        floor(label, "accuracy", job.ACC)
        floor(label, "joint_switch", job.SWITCH)
    verdict = "hold"
    if all(gates.values()):
        verdict = "stop"
    elif reproduced and failures:
        verdict = "hybrid_trigger"
    return {
        "gates": gates,
        "concordant": concordant,
        "clear_failures": failures,
        "decision": verdict,
    }


def transitions(old, new, masks):
    result = {}
    for i, seed in enumerate(wide_run.SEEDS):
        a, b = 2 * i, 2 * i + 1
        rows = {}
        for label, x, y in (
            ("baseline", old[b], old[a]),
            ("candidate", new[b], new[a]),
            ("b10_change", new[b], old[b]),
            ("M0_change", new[a], old[a]),
        ):
            rows[label] = {}
            for k in masks:
                if k.endswith("nll"):
                    continue
                delta = x[k].astype(int) - y[k].astype(int)
                rows[label][k] = {"gained": int((delta > 0).sum()), "lost": int((delta < 0).sum())}
        result[str(seed)] = rows
    return result


def _rebuild(folder, check):
    slots = natural._slots(job.SLOT_SEED, count=job.COUNT)
    scores, _, groups, slots, digest, ids, _ = natural._read_rows(
        folder / "natural.jsonl", check, _NAMES, job.DATA, slots, 0, count=job.COUNT
    )
    masks = natural._masks(groups)
    models, values = {}, []
    for name in _NAMES:
        summary, metrics = natural._model(scores.pop(name), masks, slots)
        models[name] = summary
        values.append(metrics)
    old, new = values[:6], values[6:]
    results = effects(old, new, masks, check)
    return {
        "valid": True,
        "attempt_sha256": natural._attempt(folder),
        "files_sha256": {"natural.jsonl": digest},
        "ordered_ids_sha256": ids,
        "data_seed": job.DATA,
        "histories": len(slots),
        "queries": groups.size,
        "slot_counts": np.bincount(slots, minlength=8).tolist(),
        "models": models,
        "transitions": transitions(old, new, masks),
        "effects": results,
        **_decision(results),
    }


def validate(folder, report, check):
    rebuilt = _rebuild(folder, check)
    if wide._json(rebuilt) != wide._json(report):
        raise ValueError("unmatched capacity screen")
    return rebuilt


def evaluate(arms, folder, check):
    import torch

    path = folder / "natural.jsonl"
    attempt = natural._attempt(folder)
    if set(arms) != set(_NAMES) or path.is_symlink() or path.exists():
        raise ValueError("expected twelve frozen fits and unused screen file")
    wrapped = wide._wrap(arms, check, specs=_SPECS)
    device = next(iter(wrapped.values())).device
    if any(a.device != device for a in wrapped.values()):
        raise ValueError("mixed capacity devices")
    slots = natural._slots(job.SLOT_SEED, count=job.COUNT)
    digest = sha256()
    with torch.inference_mode(), path.open("xb") as out:
        for batch in batched(enumerate(natural._cases(job.DATA, count=job.COUNT)), 32):
            check()
            for row in wide._score_batch(batch, slots, wrapped, device, check, seed=job.DATA):
                line = wide._json(row) + b"\n"
                out.write(line)
                digest.update(line)
    report = _rebuild(folder, check)
    if (
        report["attempt_sha256"] != attempt
        or report["files_sha256"][path.name] != digest.hexdigest()
    ):
        raise ValueError("capacity evidence changed")
    return report
