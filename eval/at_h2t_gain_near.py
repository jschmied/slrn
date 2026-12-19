"""Paired unity and amplified read scores on the committed near sweep."""

import json
from itertools import batched
from math import fsum

import torch

from data.synthetic import LOADS, OFFSETS
from eval.at_h2t_screen import BATCH
from eval.at_shift_screen import _PER_OFFSET


def _scores(logits, targets):
    if (
        logits.shape != (len(targets), 256)
        or logits.dtype != torch.float32
        or logits.device.type != "cpu"
    ):
        raise ValueError("expected CPU float32 query logits")
    if not logits.isfinite().all():
        raise FloatingPointError("nonfinite near logits")
    # Match the matrix's argmax tie rule and FP64 log probabilities.
    correct = logits.argmax(-1) == targets
    scores = logits.double()
    index = targets[:, None]
    nll = -scores.log_softmax(-1).gather(1, index)
    best_other = scores.scatter(1, index, -torch.inf).amax(1, keepdim=True)
    margin = scores.gather(1, index) - best_other
    return [
        {"correct": int(hit), "nll": loss, "margin": gap}
        for hit, loss, gap in zip(
            correct.tolist(), nll.flatten().tolist(), margin.flatten().tolist(), strict=True
        )
    ]


def _summary(pairs):
    count = len(pairs)
    gains = sum(b["correct"] > a["correct"] for a, b in pairs)
    losses = sum(b["correct"] < a["correct"] for a, b in pairs)
    return {
        "count": count,
        "unity_correct": sum(a["correct"] for a, _ in pairs),
        "amplified_correct": sum(b["correct"] for _, b in pairs),
        "gains": gains,
        "losses": losses,
        "net_accuracy_pp": 100 * (gains - losses) / count,
        "nll_change": fsum(b["nll"] - a["nll"] for a, b in pairs) / count,
        "margin_change": fsum(b["margin"] - a["margin"] for a, b in pairs) / count,
    }


def _verified(pairs, metrics):
    result = _summary(pairs)
    accuracy = metrics["accuracy"]
    if (accuracy["numerator"], accuracy["denominator"]) != (result["unity_correct"], len(pairs)):
        raise ValueError("unity near accuracy differs from matrix")
    return result


def near(model, name, cases, matrix_summary, path, predict, check) -> dict:
    """Write private rows in stream order. Changes are mean amplified minus unity."""
    offsets = OFFSETS["near"]
    cells = [c for c in matrix_summary["cells"] if c["stream"] == "near" and c["model"] == name]
    reference = {c["n"]: c for c in cells}
    if len(cells) != len(LOADS) or set(reference) != set(LOADS):
        raise ValueError("expected one near matrix cell per load")

    groups = {(n, d): [] for n in LOADS for d in offsets}
    ids = set()
    with path.open("x") as out:
        for i, chunk in enumerate(batched(cases, BATCH)):
            check()
            samples = [c.sample for c in chunk]
            if any(c.source != "near" or c.sample.split != "near" for c in chunk):
                raise ValueError("unexpected near stream")
            targets = torch.tensor(
                [int(s.targets[s.queries[0].position]) for s in samples], device="cpu"
            )
            unity, amplified = predict(model, samples, None, check, parity=i == 0)
            for case, a, b in zip(
                chunk, _scores(unity, targets), _scores(amplified, targets), strict=True
            ):
                n, d = case.sample.n_writes, case.sample.queries[0].lag
                if not case.case_id or case.case_id in ids:
                    raise ValueError("duplicate or empty near case ID")
                ids.add(case.case_id)
                if (n, d) not in groups or len(groups[n, d]) >= _PER_OFFSET:
                    raise ValueError("unbalanced near sweep")
                groups[n, d].append((a, b))
                row = {"case_id": case.case_id, "load": n, "lag": d, "unity": a, "amplified": b}
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out)

    check()
    if any(len(group) != _PER_OFFSET for group in groups.values()):
        raise ValueError("unbalanced near sweep")
    by_load = {}
    for n in LOADS:
        cell = reference[n]
        pairs = [p for d in offsets for p in groups[n, d]]
        if cell["histories"] != len(pairs):
            raise ValueError("near matrix history count mismatch")
        by_load[str(n)] = {
            **_verified(pairs, cell["metrics"]),
            "by_offset": {
                str(d): _verified(groups[n, d], cell["by_offset"][str(d)]) for d in offsets
            },
        }
    return {
        "by_load": by_load,
        "by_offset": {str(d): _summary([p for n in LOADS for p in groups[n, d]]) for d in offsets},
    }
