"""Join intervention evidence to authenticated histories and paired references."""

import json
from hashlib import sha256
from itertools import batched, islice

import numpy as np

from slrn import split_run as job
from slrn import wide_run

from . import capacity_screen as paired
from . import frozen_natural as natural
from . import wide_screen as wide


def _batch(batch, slots, arms, wrapped, check, seed, load):
    from .split_memory import splice

    device = next(iter(wrapped.values())).device
    rows, x, edited, targets = wide._inputs(batch, slots, device, seed=seed, load=load)
    for name, arm in wrapped.items():
        leakage = None
        with splice(arms[name], load):
            for mode in job.MODES:
                wide._score(arm, x, edited, rows, targets, check, shared_leakage=leakage)
                if mode == "full":
                    leakage = [r["scores"][name]["leakage"] for r in rows]
                for r in rows:
                    r["scores"][name + "/" + mode] = r["scores"].pop(name)
    return rows


def score(arms, source, load, check, out=None):
    """Preflight replays one full batch. Screen records only new scores."""
    import torch

    seed, count, edit, digest = job.CELLS[load]
    slots = natural._slots(edit, count=count)
    wrapped = wide._wrap(arms, check, specs=job.SPECS)
    n = min(count, 32) if out is None else count
    cases = islice(natural._cases(seed, count=count, load=load), n)
    h = sha256()
    with torch.inference_mode(), source.open("rb") as prior:
        for batch in batched(enumerate(cases), 32):
            rows = _batch(batch, slots, arms, wrapped, check, seed, load)
            for r in rows:
                line = prior.readline()
                h.update(line)
                archived = json.loads(line)
                refs = archived.pop("scores")
                scores = r.pop("scores")
                if r != archived or any(
                    wide._json(scores.pop(name + "/full")) != wide._json(refs[name])
                    for name in wrapped
                ):
                    raise ValueError("split b10 replay mismatch")
                if out is not None:
                    out(wide._json([r["case_id"], scores]) + b"\n")
        if out is not None and (prior.read(1) or h.hexdigest() != digest):
            raise ValueError("changed split source")
    return h.hexdigest()


def _read(path, source, load, check):
    seed, count, edit, digest = job.CELLS[load]
    slots = natural._slots(edit, count=count)
    names = [s.name + "/" + m for s in job.SPECS for m in job.MODES[1:]]
    records = {name: [] for name in (*paired._NAMES, *names)}
    seen = set()
    ranks = []
    raw, h = sha256(), sha256()
    if path.is_symlink() or source.is_symlink():
        raise ValueError("linked split evidence")
    with source.open("rb") as prior, path.open("rb") as stream:
        for i, slot in enumerate(slots):
            if i % 32 == 0:
                check()
            line = prior.readline()
            raw.update(line)
            row = json.loads(line)
            labels, _ = wide._history(row, i, slot, seen, seed=seed, load=load)
            by_key = {k: j for j, (_, k, _) in enumerate(row["writes"])}
            ranks.append([by_key[k] for _, k in row["queries"]])
            line = stream.readline()
            h.update(line)
            cid, scores = json.loads(line)
            if (
                cid != row["case_id"]
                or line != wide._json([cid, scores]) + b"\n"
                or scores.keys() != set(names)
                or any(
                    s["leakage"] != row["scores"][k.split("/")[0]]["leakage"]
                    for k, s in scores.items()
                )
            ):
                raise ValueError("unmatched split row or control")
            natural._collect(records, row["scores"] | scores, labels, slot, row["replacement"])
        # The source digest binds all history IDs and reference scores.
        if stream.read(1) or prior.read(1) or raw.hexdigest() != digest:
            raise ValueError("changed split evidence length or reference")
    return records, np.asarray(ranks), np.asarray(slots), h.hexdigest()


def _effects(values, specs, masks, check):
    """Compute each mask separately, with the same whole-history draws."""
    den = np.column_stack([mask.sum(1) for mask in masks.values()])
    scale = np.array([1 if k.endswith("nll") else 100 for k in masks])

    def totals(name):
        return np.column_stack([values[name][k].sum(1) for k in masks]).astype(float)

    names = {"M0": [s.reference for s in specs], "full": [s.name for s in specs]}
    names.update({m: [s.name + "/" + m for s in specs] for m in job.MODES[1:]})
    raw = {m: np.stack([totals(n) for n in group], axis=1) for m, group in names.items()}
    cols = np.stack([raw[a] - raw[b] for a, b in job.PAIRS], axis=1) * scale
    points = cols.sum(0) / den.sum(0)
    ci = paired._intervals(cols, den, check)
    result = {}
    for i, (a, b) in enumerate(job.PAIRS):
        pairs = {}
        for j, seed in enumerate(wide_run.SEEDS):
            transition = {}
            for key in masks:
                if key.endswith("nll"):
                    continue
                delta = values[names[a][j]][key].astype(int) - values[names[b][j]][key]
                transition[key] = {"gain": int((delta > 0).sum()), "loss": int((delta < 0).sum())}
            pairs[str(seed)] = {
                "transitions": transition,
                "metrics": {
                    k: [float(points[i, j, l]), *ci[:, i, j, l].tolist()]
                    for l, k in enumerate(masks)
                },
            }
        mean = points[i].mean(0)
        result[a + "_minus_" + b] = {
            "pairs": pairs,
            "average": {
                k: [float(mean[l]), *ci[:, i, -1, l].tolist()] for l, k in enumerate(masks)
            },
        }
    return result


def rebuild(folder, source, load, check):
    path = folder / f"split-{load}.jsonl"
    records, ranks, slots, h = _read(path, source, load, check)
    groups = ranks // (load // 4)
    masks = {k: m for k, m in natural._masks(groups).items() if not k.startswith("slot_")}
    if load == 64:
        masks["first8_accuracy"] = masks["first8_nll"] = ranks < 8
    models, comparisons = {}, {}
    for width in (32, 64):
        specs = [s for s in job.SPECS if s.key_dim == width]
        values = {}
        for s in specs:
            for name in (s.reference, s.name, *(s.name + "/" + m for m in job.MODES[1:])):
                check()
                models[name], values[name] = natural._model(records.pop(name), masks, slots)
        comparisons[str(width)] = _effects(values, specs, masks, check)
    return {
        "sha256": h,
        "source_sha256": job.CELLS[load][3],
        "histories": len(slots),
        "counts": {k: [int(m.sum()), int(m.any(1).sum())] for k, m in masks.items()},
        "models": models,
        "comparisons": comparisons,
    }


def evaluate(arms, folder, source, load, check):
    path = folder / f"split-{load}.jsonl"
    h = sha256()
    with path.open("xb") as out:

        def save(line):
            h.update(line)
            out.write(line)

        score(arms, source, load, check, save)
    report = rebuild(folder, source, load, check)
    if report["sha256"] != h.hexdigest():
        raise ValueError("changed split output")
    return report
