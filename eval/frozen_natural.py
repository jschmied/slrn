"""Frozen A1 far/32 comparisons and a paired half-subtraction prefix diagnostic."""

import json
from hashlib import sha256
from itertools import batched
from pathlib import Path

import numpy as np

from slrn.sweep_config import NAMESPACE
from slrn.wide_run import PAIRS

from . import wide_screen as wide

_FILE = "natural.jsonl"
_COUNT, _PREFIX = 4096, 512
_DATA, _SLOT_SEED, _BOOT_SEED, _DRAWS = 193, 3664, 3663, 10_000
_DELTAS = tuple(test for test, _ in PAIRS.values())
_QUARTILES = ("oldest", "q2", "q3", "q4")
_ACC_MARGIN, _NLL_MARGIN = -0.5, 0.02


def _slots(seed=None, *, count=None):
    rng = np.random.Generator(np.random.PCG64(_SLOT_SEED if seed is None else seed))
    return rng.permutation(
        np.tile(np.arange(8), (_COUNT if count is None else count) // 8)
    ).tolist()


def _cases(seed=None, *, count=None, load=32):
    from data.manifests import Case
    from data.synthetic import generate_ak

    for i in range(_COUNT if count is None else count):
        key = wide._id(i, seed=_DATA if seed is None else seed, load=load)
        sample = generate_ak(load, seed=int(key, 16), lag_bin="far", full_load=True)
        yield Case(key, sample, source="A1", phase="screening")


def _attempt(folder):
    attempt = folder / "attempt.json"
    if folder.is_symlink() or attempt.is_symlink() or not attempt.is_file():
        raise ValueError("invalid natural screen stage")
    return sha256(attempt.read_bytes()).hexdigest()


def _oldest(row):
    slots = {key: i for i, (_, key) in enumerate(row["queries"])}
    return next((pos, slots[key]) for pos, key, _ in row["writes"] if key in slots)


def _probe(arm, model, inputs, rows, targets, logits, check):
    """Score the oldest queried key with both matrices frozen at its write."""
    from contextlib import ExitStack

    import torch

    from .cg_k_signal import _scores
    from .screen import _forward

    check()
    positions, slots = zip(*map(_oldest, rows), strict=True)
    time = torch.arange(inputs["kind"].shape[1], device=arm.device)
    keep = time[None, :] <= torch.tensor(positions, device=arm.device)[:, None]
    times = torch.tensor(
        [row["queries"][j][0] for row, j in zip(rows, slots, strict=True)], device=arm.device
    )
    visited = []

    def cut(block, args):
        visited.append(block)
        return (*args[:2], args[2] & keep, *args[3:])

    with ExitStack() as stack:
        for block in model.blocks:
            stack.enter_context(block.register_forward_pre_hook(cut))
        before = _forward(arm, inputs, (torch.arange(len(rows), device=arm.device), times))
    if visited != list(model.blocks):
        raise ValueError("incomplete margin intervention")
    chosen = torch.arange(len(rows)), torch.tensor(slots)
    labels = targets[chosen]
    return [
        [a["margin"], b["margin"]]
        for a, b in zip(_scores(before, labels), _scores(logits[chosen], labels), strict=True)
    ]


def _score_batch(batch, arms, wrapped, device, slots, check):
    from slrn.frozen_stage import half_prediction

    rows, inputs, edited, targets = wide._inputs(batch, slots, device, seed=_DATA)
    n = sum(i < _PREFIX for i, _ in batch)
    original = {k: v[:n] for k, v in inputs.items()}
    for row in rows[:n]:
        row["margin_probe"] = {}
    for name, arm in wrapped.items():
        logits = wide._score(arm, inputs, edited, rows, targets, check)
        if n and name in _DELTAS:
            pairs = _probe(arm, arms[name], original, rows[:n], targets[:n], logits[:n], check)
            for row, pair in zip(rows[:n], pairs, strict=True):
                row["margin_probe"][name] = [pair]
    if n:
        replay = [dict(row, scores={}) for row in rows[:n]]
        changed = dict(original, value=edited["value"][:n])
        with half_prediction(arms):
            for name in _DELTAS:
                arm = wrapped[name]
                logits = wide._score(arm, original, changed, replay, targets[:n], check)
                pairs = _probe(arm, arms[name], original, rows[:n], targets[:n], logits, check)
                for row, pair in zip(rows[:n], pairs, strict=True):
                    row["margin_probe"][name].append(pair)
        for row, extra in zip(rows[:n], replay, strict=True):
            row["half"] = extra["scores"]
    return rows


def evaluate(arms, folder, check):
    """Write one joint evidence file alongside the other frozen screens."""
    import torch

    check()
    folder = Path(folder)
    attempt = _attempt(folder)
    path = folder / _FILE
    if sorted(arms) != wide._names(PAIRS) or path.is_symlink() or path.exists():
        raise ValueError("expected six frozen arms and unused natural evidence path")
    wrapped = wide._wrap(arms, check)
    device = next(iter(wrapped.values())).device
    if any(arm.device != device for arm in wrapped.values()):
        raise ValueError("unmatched natural screen devices")
    slots, digest = _slots(), sha256()
    with torch.inference_mode(), path.open("xb") as out:
        for batch in batched(enumerate(_cases()), 32):
            check()
            try:
                rows = _score_batch(batch, arms, wrapped, device, slots, check)
            except FloatingPointError as exc:
                raise ValueError("nonfinite natural model output") from exc
            for row in rows:
                line = wide._json(row) + b"\n"
                out.write(line)
                digest.update(line)
    report = _rebuild(folder, check)
    if report["files_sha256"][_FILE] != digest.hexdigest() or report["attempt_sha256"] != attempt:
        raise ValueError("natural screen changed on disk")
    return report


def _collect(records, scores, targets, slot, replacement):
    if not isinstance(scores, dict) or scores.keys() != records.keys():
        raise ValueError("unmatched natural score inventory")
    for name, rows in records.items():
        score = scores[name]
        outcome = wide._outcome(score, targets, slot, replacement)
        old, new = score["old"], score["new"]
        rows.append((*outcome, old["correct"], new["correct"], old["rank"] == 1, new["rank"] == 1))


def _read(path, check):
    return _read_rows(path, check, wide._names(PAIRS), _DATA, _slots(), _PREFIX)


def _read_rows(path, check, names, seed, slots, prefix, *, count=None, load=32, observe=None):
    """Use one parser for all natural studies. Only A has additional replay rows."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected regular natural evidence")
    scores = {a: [] for a in names}
    half = {a: [] for a in _DELTAS}
    margins = {a: [] for a in _DELTAS}
    quartiles = []
    digest, ids, seen = sha256(), sha256(), set()
    with path.open("rb") as stream:
        for i, slot in enumerate(slots):
            if i % 32 == 0:
                check()
            line = stream.readline()
            row = json.loads(line)
            if not isinstance(row, dict) or wide._json(row) + b"\n" != line:
                raise ValueError("noncanonical natural history")
            digest.update(line)
            replay = row.pop("half") if i < prefix else None
            probe = row.pop("margin_probe") if i < prefix else None
            targets, _ = wide._history(row, i, slot, seen, seed=seed, load=load)
            if observe is not None:
                observe(row)
            ids.update(row["case_id"].encode())
            # Writes are in chronological order. Query slot does not determine age.
            group = {key: j // (load // 4) for j, (_, key, _) in enumerate(row["writes"])}
            quartiles.append([group[key] for _, key in row["queries"]])
            _collect(scores, row["scores"], targets, slot, row["replacement"])
            if i < prefix:
                _collect(half, replay, targets, slot, row["replacement"])
                _, focal = _oldest(row)
                if probe.keys() != margins.keys():
                    raise ValueError("unmatched margin models")
                for name, pair in probe.items():
                    if not isinstance(pair, list) or len(pair) != 2:
                        raise ValueError("expected both margin probes")
                    for values, scoreset in zip(pair, (row["scores"], replay), strict=True):
                        if (
                            not isinstance(values, list)
                            or len(values) != 2
                            or not all(map(wide._finite, values))
                        ):
                            raise ValueError("invalid margin probe")
                        hit = scoreset[name]["predictions"][focal] == targets[focal]
                        if (hit and values[1] < 0) or (not hit and values[1] > 0):
                            raise ValueError("margin disagrees with prediction")
                    margins[name].append(pair)
        if stream.read(1) or len(quartiles) != (_COUNT if count is None else count):
            raise ValueError("wrong natural history count")
    return (
        scores,
        half,
        np.asarray(quartiles),
        np.asarray(slots),
        digest.hexdigest(),
        ids.hexdigest(),
        margins,
    )


def _masks(groups):
    all_queries = np.ones_like(groups, dtype=bool)
    masks = {"accuracy": all_queries, "nll": all_queries}
    for i, label in enumerate(_QUARTILES):
        masks[f"{label}_accuracy"] = masks[f"{label}_nll"] = groups == i
    masks["joint_switch"] = all_queries[:, :1]
    for i in range(8):
        masks[f"slot_{i + 1}_nll"] = np.broadcast_to(np.arange(8) == i, groups.shape)
    return masks


def _model(records, masks, slots):
    hits, joint, losses, leakage, *edits = map(np.asarray, zip(*records, strict=True))
    summary = {"leakage_checks": len(records), "max_memory_off_change": float(leakage.max())}
    values = {}
    for key, mask in masks.items():
        n = int(mask.sum())
        if not n:
            raise ValueError("empty natural endpoint")
        if key.endswith("nll"):
            values[key] = losses * mask
            summary[key] = float(values[key].sum() / n)
        else:
            values[key] = joint[:, None] if key == "joint_switch" else hits * mask
            correct = int(values[key].sum())
            summary[key] = {"count": n, "correct": correct, "rate": correct / n}

    def counts(selected):
        before, after, strict_before, strict_after = (int(x[selected].sum()) for x in edits)
        return {
            "count": int(selected.sum()),
            "baseline_hits": before,
            "after_hits": after,
            "strict_baseline_hits": strict_before,
            "strict_after_hits": strict_after,
            "joint_switches": int(joint[selected].sum()),
        }

    summary["edit"] = counts(slots >= 0)
    summary["edit_by_slot"] = [counts(slots == i) for i in range(8)]
    return summary, values


def _bootstrap(columns, denominators, scales, check):
    """One multiplicity vector per draw across all paired effects and endpoints."""
    n, pairs, metrics = columns.shape
    samples = np.empty((_DRAWS, pairs + 1, metrics))
    rng = np.random.Generator(np.random.PCG64(_BOOT_SEED))
    for start in range(0, _DRAWS, 100):
        check()
        batch = samples[start : start + 100]
        indices = rng.integers(n, size=(len(batch), n), dtype=np.int64)
        indices += np.arange(len(batch))[:, None] * n
        weights = np.bincount(indices.ravel(), minlength=indices.size).reshape(indices.shape)
        counts = weights @ denominators
        if not counts.all():
            raise ValueError("empty natural endpoint in bootstrap draw")
        sums = np.einsum("bh,hpm->bpm", weights.astype(float), columns)
        batch[:, :-1] = sums * scales / counts[:, None, :]
        batch[:, -1] = batch[:, :-1].mean(axis=1)
    check()
    return np.percentile(samples, [2.5, 97.5], axis=0, method="linear")


def _effects(comparisons, masks, check):
    """Each entry contains two aligned sets of per-query values, test then reference."""
    diffs = [{k: left[k] - right[k] for k in masks} for left, right in comparisons.values()]
    columns = np.stack([np.column_stack([d[k].sum(axis=1) for k in masks]) for d in diffs], axis=1)
    denominators = np.column_stack([mask.sum(axis=1) for mask in masks.values()])
    scales = np.array([1 if k.endswith("nll") else 100 for k in masks])
    totals = denominators.sum(axis=0)
    points = columns.sum(axis=0) * scales / totals
    limits = _bootstrap(columns, denominators, scales, check)

    def report(i, estimates):
        row = {}
        for j, key in enumerate(masks):
            unit = "nats" if key.endswith("nll") else "pp"
            row[key] = {
                "count": int(totals[j]),
                "histories": int(np.count_nonzero(denominators[:, j])),
                f"difference_{unit}": float(estimates[j]),
                f"ci95_{unit}": limits[:, i, j].tolist(),
            }
            if unit == "pp" and i >= 0:
                delta = diffs[i][key]
                row[key].update(gained=int((delta > 0).sum()), lost=int((delta < 0).sum()))
        return row

    contrasts = {label: report(i, points[i]) for i, label in enumerate(comparisons)}
    return contrasts, report(-1, points.mean(axis=0))


def _decision(average):
    low, high = average["oldest_accuracy"]["ci95_pp"]
    lower, upper = average["oldest_nll"]["ci95_nats"]
    if low > _ACC_MARGIN and upper < _NLL_MARGIN:
        return "keep_b10"
    if high < 0 and lower > 0:
        return "deficit_confirmed"
    return "hold"


def _diagnostic(scores, half, groups, slots, check):
    masks = _masks(groups)
    models, references, comparisons = {}, {}, {}
    for name in _DELTAS:
        models[name], test = _model(half[name], masks, slots)
        references[name], ref = _model(scores[name][:_PREFIX], masks, slots)
        comparisons[name] = test, ref
    contrasts, average = _effects(comparisons, masks, check)
    return {
        "lambda": 0.5,
        "histories": _PREFIX,
        "comparison": "Half subtraction minus unchanged b10 on the same prefix",
        "models": models,
        "reference_models": references,
        "contrasts": contrasts,
        "average": average,
        "deprioritize": all(
            row["oldest_accuracy"]["difference_pp"] < 0
            and row["oldest_nll"]["difference_nats"] > 0
            and row["accuracy"]["difference_pp"] < 0
            for row in contrasts.values()
        ),
    }


def _rebuild(folder, check):
    check()
    attempt = _attempt(folder)
    try:
        scores, half, groups, slots, digest, ids, margins = _read(folder / _FILE, check)
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError, RecursionError) as exc:
        raise ValueError("malformed natural evidence") from exc
    masks = _masks(groups)
    models, values = {}, {}
    for name, records in scores.items():
        models[name], values[name] = _model(records, masks, slots)
    comparisons = {label: (values[a], values[b]) for label, (a, b) in PAIRS.items()}
    contrasts, average = _effects(comparisons, masks, check)
    for label, (test, ref) in PAIRS.items():
        contrasts[label].update(test=test, reference=ref)
    diagnostic = _diagnostic(scores, half, groups[:_PREFIX], slots[:_PREFIX], check)
    diagnostic["oldest_queried_margin"] = {
        "histories": _PREFIX,
        "columns": ["through_target_write", "all_writes"],
        "rows": ["b10", "half"],
        "means": {name: np.mean(values, axis=0).tolist() for name, values in margins.items()},
    }
    check()
    return {
        "valid": True,
        "namespace": NAMESPACE,
        "data_seed": _DATA,
        "attempt_sha256": attempt,
        "files_sha256": {_FILE: digest},
        "ordered_ids_sha256": ids,
        "cell": {"name": "A1", "split": "far", "n": 32, "histories": _COUNT, "queries": 8 * _COUNT},
        "method": {
            "generator": "NumPy PCG64",
            "slot_seed": _SLOT_SEED,
            "slot_counts": np.bincount(slots, minlength=8).tolist(),
            "edit": "Assigned write byte XOR (1 + zero-based history index modulo 255)",
            "joint_switch": "Both assigned targets strictly first on their respective inputs",
            "leakage_tolerance": wide._TOLERANCE,
            "quartiles": "Chronological writes 1-8, 9-16, 17-24, 25-32",
            "primary": ["oldest_accuracy", "oldest_nll"],
            "guardrails": ["accuracy", "joint_switch"],
            "accuracy_margin_pp": _ACC_MARGIN,
            "nll_margin_nats": _NLL_MARGIN,
            "bootstrap_seed": _BOOT_SEED,
            "draws": _DRAWS,
            "sampling": "Shared whole histories with replacement within full and prefix samples",
            "effects": "Test minus reference, ratios of summed counts, unedited NLL in nats",
            "average": "Equal pair weights in each draw, shared counts reported once",
            "interval": "Nominal 95% linear percentiles conditional on fixed fits",
        },
        "models": models,
        "contrasts": contrasts,
        "average": average,
        "decision": _decision(average),
        "half": diagnostic,
    }


def validate(folder, report, check):
    """Rebuild the complete report in the parent using only JSON, sparse events and NumPy."""
    rebuilt = _rebuild(Path(folder), check)
    if wide._json(rebuilt) != wide._json(report):
        raise ValueError("unmatched natural report")
    return rebuilt
