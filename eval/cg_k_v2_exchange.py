"""First-query A1 replays. Only the two public bytes change on exchange."""

from collections import Counter

import torch

from eval import cg_k_signal, screen
from eval.gain_diagnostics import target_only_writes

LOADS = (4, 16)
_OUTCOMES = ("neither", "edited_only", "original_only", "both")


def replay(arm, samples, exchanged, intact):
    """Use the exact intact batch and reset the cache on each replay."""
    device = arm.device
    fields = [s.public() for s in samples]
    inputs = {k: torch.stack([x[k] for x in fields]).to(device) for k in fields[0]}
    times = [s.queries[0].position for s in samples]
    index = torch.arange(len(samples), device=device), torch.tensor(times, device=device)
    positions = []
    for sample in samples:
        if sample.queries[0].load_at_query < 2:
            raise ValueError("missing earlier distractor")
        positions.append(cg_k_signal._addresses(sample)[:2])
    labels = torch.stack([s.value[p] for s, p in zip(samples, positions, strict=True)])
    original, edited = labels.unbind(1)
    swapped = torch.stack([x.value for x in exchanged]).to(device)
    with target_only_writes(arm.model, inputs["kind"], samples):
        isolated = screen._forward(arm, inputs, index)
    changed = screen._forward(arm, dict(inputs, value=swapped), index)
    equal = original == edited
    if not torch.equal(intact[equal], changed[equal]):
        raise ValueError("equal-byte exchange changed first-query logits")

    for i, (before, after, alone) in enumerate(
        zip(
            cg_k_signal._scores(intact, original),
            cg_k_signal._scores(changed, edited),
            cg_k_signal._scores(isolated, original),
            strict=True,
        )
    ):
        # In a tie argmax can still predict the label. Require a strict win here.
        for score in (before, after, alone):
            score["strict_win"] = score["margin"] > 0
        no_op = bool(equal[i])
        outcome = _OUTCOMES[2 * before["strict_win"] + after["strict_win"]]
        yield {
            "position": times[i],
            "target_write": positions[i][0],
            "other_write": positions[i][1],
            "target": int(original[i]),
            "edited_target": int(edited[i]),
            "no_op": no_op,
            "intact": before,
            "edited": after,
            "target_only": alone,
            "outcome": None if no_op else outcome,
        }


def summarize(rows):
    """Keep equal bytes in intact/target-only scores, outside the exchange denominator."""
    counts = Counter(r["outcome"] for r in rows)
    eligible = len(rows) - counts[None]
    result = {
        "histories": len(rows),
        "no_ops": counts[None],
        "eligible": eligible,
        **{k: counts[k] for k in _OUTCOMES},
        "both_rate": counts["both"] / eligible if eligible else None,
    }
    for key in ("intact", "target_only"):
        scores = [row[key] for row in rows]
        result[key] = {
            "accuracy": sum(s["correct"] for s in scores) / len(rows),
            "strict_wins": sum(s["strict_win"] for s in scores),
            "nll": sum(s["nll"] for s in scores) / len(rows),
        }
    return result
