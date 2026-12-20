"""One untouched confirmation sample, scored once per model with paired edits."""

from hashlib import sha256
from itertools import batched
from pathlib import Path

import numpy as np

from slrn import retention_run as runner
from slrn import wide_run

from . import frozen_natural as natural
from . import wide_screen as wide

_SPECS = wide_run.SPECS + runner.SPECS
_NAMES = tuple(s.name for s in _SPECS)


def _decision(b10, matrix):
    g = runner.GATES

    def bounds(ref, metric, unit):
        return ref["average"][metric]["ci95_" + unit]

    concordant = [
        k
        for k, r in b10["contrasts"].items()
        if r["oldest_accuracy"]["difference_pp"] > 0 and r["oldest_nll"]["difference_nats"] < 0
    ]
    passed = {
        "oldest_vs_b10_accuracy": bounds(b10, "oldest_accuracy", "pp")[0]
        > g["oldest_vs_b10_accuracy_lb_pp"],
        "oldest_vs_b10_nll": bounds(b10, "oldest_nll", "nats")[1] < g["oldest_vs_b10_nll_ub"],
        "oldest_vs_M0_accuracy": bounds(matrix, "oldest_accuracy", "pp")[0]
        > g["oldest_vs_M0_accuracy_lb_pp"],
        "oldest_vs_M0_nll": bounds(matrix, "oldest_nll", "nats")[1] < g["oldest_vs_M0_nll_ub"],
        "all_vs_b10": bounds(b10, "accuracy", "pp")[0] > g["all_vs_b10_accuracy_lb_pp"],
        "joint_vs_b10": bounds(b10, "joint_switch", "pp")[0] > g["joint_vs_b10_lb_pp"],
        "concordance": len(concordant) >= g["concordant_pairs"],
    }
    return {
        "gates": passed,
        "concordant": concordant,
        "decision": "promote" if all(passed.values()) else "hold",
    }


def _rebuild(folder, check):
    path = folder / "natural.jsonl"
    slots = natural._slots(runner.SLOT_SEED)
    scores, _, groups, slots, digest, ids, _ = natural._read_rows(
        path, check, _NAMES, runner.DATA, slots, 0
    )
    masks = natural._masks(groups)
    models, values = {}, {}
    for name in _NAMES:
        models[name], values[name] = natural._model(scores[name], masks, slots)

    def comparison(refs):
        pairs = {
            f"{s.name}_vs_{ref}": (values[s.name], values[ref])
            for s, ref in zip(runner.SPECS, refs, strict=True)
        }
        contrasts, avg = natural._effects(pairs, masks, check)
        return {"contrasts": contrasts, "average": avg}

    b10 = comparison(wide_run.REUSE)
    matrix = comparison([s.name for s in wide_run.SPECS if not s.calibrated])
    return {
        "valid": True,
        "attempt_sha256": natural._attempt(folder),
        "files_sha256": {"natural.jsonl": digest},
        "ordered_ids_sha256": ids,
        "data_seed": runner.DATA,
        "histories": len(slots),
        "queries": groups.size,
        "slot_counts": np.bincount(slots, minlength=8).tolist(),
        "models": models,
        "half_minus_b10": b10,
        "half_minus_M0": matrix,
        **_decision(b10, matrix),
    }


def validate(folder, report, check):
    rebuilt = _rebuild(Path(folder), check)
    if wide._json(rebuilt) != wide._json(report):
        raise ValueError("unmatched retention screen")
    return rebuilt


def evaluate(arms, folder, check):
    import torch

    folder = Path(folder)
    path = folder / "natural.jsonl"
    attempt = natural._attempt(folder)
    if set(arms) != set(_NAMES) or path.is_symlink() or path.exists():
        raise ValueError("expected nine frozen fits and unused confirmation file")
    wrapped = wide._wrap(arms, check, specs=_SPECS)
    device = next(iter(wrapped.values())).device
    if any(a.device != device for a in wrapped.values()):
        raise ValueError("mixed confirmation devices")
    slots = natural._slots(runner.SLOT_SEED)
    digest = sha256()
    with torch.inference_mode(), path.open("xb") as out:
        for batch in batched(enumerate(natural._cases(runner.DATA)), 32):
            check()
            for row in wide._score_batch(batch, slots, wrapped, device, check, seed=runner.DATA):
                line = wide._json(row) + b"\n"
                out.write(line)
                digest.update(line)
    report = _rebuild(folder, check)
    if (
        report["attempt_sha256"] != attempt
        or report["files_sha256"][path.name] != digest.hexdigest()
    ):
        raise ValueError("confirmation evidence changed")
    return report
