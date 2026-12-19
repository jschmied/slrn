"""Frozen H2-T value swaps at unity and 256x projected read gain."""

import json
from collections import defaultdict
from itertools import batched
from statistics import median

import torch

from data.at_h2t_frozen import edit
from slrn.at_h2t_frozen import BATCH

_GAINS = ("unity", "amplified")


def _margin(logits, label):
    other = torch.cat((logits[:label], logits[label + 1 :])).max()
    return float(logits[label] - other)


def _scores(before, after, original, replacement):
    # Use FP64 for differences of the supplied FP32 logits, including near ties.
    before, after = before.double(), after.double()
    delta = after - before
    old = _margin(before, original)
    new = _margin(before, replacement)
    edited = _margin(after, replacement)
    return {
        "original_margin_before": old,
        "original_margin_after": _margin(after, original),
        "replacement_margin_before": new,
        "replacement_margin_after": edited,
        "pair_shift": float(delta[replacement] - delta[original])
        if original != replacement
        else None,
        "logit_delta_max": float(delta.abs().max()),
        "new_win": new <= 0 < edited,
        "original_correct": old > 0,
        "edited_correct": edited > 0,
        "joint_correct": old > 0 and edited > 0,
    }


def _batch(model, cases, predict, check):
    samples = [case.sample for case in cases]
    edits = [edit(s) for s in samples]
    if any(partner is None for _, partner, _ in edits):
        raise ValueError("expected N=2 or N=4 swaps")

    def query(values):
        check()
        unity, amplified = predict(model, samples, values, check, parity=True)
        for z in (unity, amplified):
            if z.device.type != "cpu" or z.dtype != torch.float32 or z.shape != (BATCH, 256):
                raise ValueError("expected CPU float32 query logits of shape [8, 256]")
            if not z.isfinite().all():
                raise FloatingPointError("nonfinite swap logits")
        return unity, amplified

    before = query(None)
    after = query([values for values, _, _ in edits])
    for i, (values, partner, collision) in enumerate(edits):
        s = samples[i]
        (q,) = s.queries
        original = int(s.targets[q.position])
        replacement = int(values[q.write_position])
        candidates = {int(s.value[q.position - d]) for d in s.candidate_lags}
        row = {
            "case_id": cases[i].case_id,
            "load": s.n_writes,
            "lag": q.lag,
            "partner_lag": partner,
            "collision": collision,
            "candidate_collision": len(candidates) < len(s.candidate_lags),
        }
        for gain, a, b in zip(_GAINS, before, after, strict=True):
            if collision or model.family == "M0":
                context = f"{row['case_id']} {gain} swap control"
                torch.testing.assert_close(
                    b[i],
                    a[i],
                    atol=0 if collision else 1e-4,
                    rtol=0 if collision else 1e-5,
                    msg=lambda msg, context=context: f"{context}: {msg}",
                )
            row[gain] = _scores(a[i], b[i], original, replacement)
        yield row


def _summary(rows):
    effective = [r for r in rows if not r["collision"]]
    result = {
        "histories": len(rows),
        "effective": len(effective),
        "swap_collisions": len(rows) - len(effective),
        "candidate_collisions": sum(r["candidate_collision"] for r in rows),
    }
    for gain in _GAINS:
        scores = [r[gain] for r in effective]
        stats = {
            "original_correct": sum(s["original_correct"] for s in scores),
            "edited_correct": sum(s["edited_correct"] for s in scores),
            "joint_correct": sum(s["joint_correct"] for s in scores),
            "new_wins": sum(s["new_win"] for s in scores),
            "positive_pairs": sum(s["pair_shift"] > 0 for s in scores),
            "median_pair_shift": median(s["pair_shift"] for s in scores) if scores else None,
            "logit_delta_max": max(r[gain]["logit_delta_max"] for r in rows),
        }
        for label in ("original", "replacement"):
            for side in ("before", "after"):
                key = f"{label}_margin_{side}"
                stats[f"median_{key}"] = median(s[key] for s in scores) if scores else None
            changes = [s[f"{label}_margin_after"] - s[f"{label}_margin_before"] for s in scores]
            stats[f"median_{label}_change"] = median(changes) if changes else None
        result[gain] = stats

    contrast = {}
    for key in ("new_win", "edited_correct", "joint_correct"):
        contrast[key] = {
            "gained": sum(r["amplified"][key] and not r["unity"][key] for r in effective),
            "lost": sum(r["unity"][key] and not r["amplified"][key] for r in effective),
        }
    for label, key in (
        ("original", "original_margin_before"),
        ("edited", "replacement_margin_after"),
    ):
        changes = [r["amplified"][key] - r["unity"][key] for r in effective]
        contrast[f"median_{label}_change"] = median(changes) if changes else None
    result["vs_unity"] = contrast
    return result


def swaps(model, cases, path, predict, check) -> dict:
    """Write ordered case rows and return counts and paired medians.

    Correctness requires a strictly positive margin. A new win is a replacement
    crossing from nonpositive to positive under the edit at one gain. Only the
    collision counts, histories and maximum absolute deviations include no-ops.
    """
    check()
    if not cases or len(cases) % BATCH:
        raise ValueError("expected full batches of eight swaps")
    rows = []
    groups = {
        "by_load": defaultdict(list),
        "by_lag": defaultdict(list),
        "by_cell": defaultdict(list),
    }
    with path.open("x") as out:
        for batch in batched(cases, BATCH):
            for row in _batch(model, batch, predict, check):
                out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                rows.append(row)
                n, lag = str(row["load"]), str(row["lag"])
                groups["by_load"][n].append(row)
                groups["by_lag"][lag].append(row)
                groups["by_cell"][f"{n}/{lag}"].append(row)
    check()
    result = {"overall": _summary(rows)}
    for name, cells in groups.items():
        result[name] = {key: _summary(cell) for key, cell in cells.items()}
    check()
    return result
