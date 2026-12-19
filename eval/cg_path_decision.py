"""Paired first-query summaries and the frozen 245-step read-path decision table.

Accuracy and saturation are fractions. Benefits are reference minus replay NLL
in nats. Margin and accuracy changes are replay minus reference.
"""

import math
from decimal import Decimal
from statistics import fmean, median

from data.synthetic import LAG_BINS

_PRIMARY = ("C2-0", "Q4-0")
_ARMS = (*_PRIMARY, "D0", "M0")
_NEAR = ("near/1", "near/4", "near/16")
_FAR = ("far/1", "far/4", "far/16")
_CELLS = _NEAR + _FAR
_COUNT = 128
_GROUPS = {"near": _NEAR, "far": _FAR, "far/4+16": _FAR[1:], "all": _CELLS}
_REFERENCES = {"S": "native", "U": "native", "D": "native", "SU": "S"}
_DIRECTIONS = ("U", "D", "SU")
_FULL = ("native", *_REFERENCES)
_NATIVE = ("native",)


def _number(value, low=-math.inf, high=math.inf):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"invalid or nonfinite measurement {value!r}")
    return value


def _validate(row, modes):
    cell, lag = row["cell"], row["lag"]
    if cell not in _CELLS or type(lag) is not int:
        raise ValueError("invalid cell or lag")
    lo, hi = LAG_BINS[cell.split("/")[0]]
    if not lo <= lag <= hi:
        raise ValueError("lag outside cell")
    if set(row["scores"]) != set(modes):
        raise ValueError("inconsistent replays")
    for score in row["scores"].values():
        pred = score["prediction"]
        if type(pred) is not int or not 0 <= pred < 256 or score["correct"] not in (True, False):
            raise ValueError("invalid byte prediction or hit")
        _number(score["nll"], 0)
        _number(score["margin"])
    if len(row["blocks"]) != 2:
        raise ValueError("expected two blocks")
    for block in row["blocks"]:
        for key in ("read_rms", "local_rms", "ratio"):
            _number(block[key], 0)


def _paired(before, after, reference):
    gains = losses = 0
    total = Decimal(0)
    margins = []
    for a, b in zip(before, after, strict=True):
        gains += int(b["correct"] and not a["correct"])
        losses += int(a["correct"] and not b["correct"])
        # Subtract the serialized observations before averaging. In particular
        # 5.00 - 4.95 must not fall just below the inclusive 0.05 cutoff.
        total += Decimal(str(a["nll"])) - Decimal(str(b["nll"]))
        margins.append(b["margin"] - a["margin"])
    return {
        "reference": reference,
        "benefit": float(total / len(before)),
        "benefit_sum": str(total),
        "margin_change": fmean(margins),
        "gains": gains,
        "losses": losses,
        "net_accuracy_pp": 100 * (gains - losses) / len(before),
    }


def _group(rows, modes):
    if not rows:
        return {"histories": 0}
    scores = {m: [r["scores"][m] for r in rows] for m in modes}
    means = {}
    for mode, observations in scores.items():
        hits = sum(int(s["correct"]) for s in observations)
        means[mode] = {
            "hits": hits,
            "accuracy": hits / len(rows),
            "nll": fmean(s["nll"] for s in observations),
            "margin": fmean(s["margin"] for s in observations),
        }
    blocks = []
    for group in zip(*(r["blocks"] for r in rows), strict=True):
        block = {k: fmean(b[k] for b in group) for k in ("read_rms", "local_rms", "ratio")}
        block["median_ratio"] = median(b["ratio"] for b in group)
        blocks.append(block)
    return {
        "histories": len(rows),
        "scores": means,
        "blocks": blocks,
        "comparisons": {
            m: _paired(scores[_REFERENCES[m]], scores[m], _REFERENCES[m]) for m in modes[1:]
        },
    }


def _total(cells, group, mode):
    # Preserve the decimal sums across a JSON round trip. All cells have
    # 128 histories, so the common denominator gives equal cell weights.
    return sum(Decimal(cells[c]["comparisons"][mode]["benefit_sum"]) for c in group)


def _mean(cells, group, modes):
    """Average cells equally. Hits, gains and losses remain counts."""

    def aggregate(section, mode, metrics, counts):
        rows = [cells[c][section][mode] for c in group]
        return {
            **{k: fmean(r[k] for r in rows) for k in metrics},
            **{k: sum(r[k] for r in rows) for k in counts},
        }

    return {
        "histories": sum(cells[c]["histories"] for c in group),
        "scores": {
            m: aggregate("scores", m, ("accuracy", "nll", "margin"), ("hits",)) for m in modes
        },
        "comparisons": {
            m: {
                "reference": _REFERENCES[m],
                "benefit": float(_total(cells, group, m) / (_COUNT * len(group))),
                **aggregate(
                    "comparisons",
                    m,
                    ("margin_change", "net_accuracy_pp"),
                    ("gains", "losses"),
                ),
            }
            for m in modes[1:]
        },
    }


def summarize(rows):
    """Summarize one arm at one milestone, retaining the actual far lag split per load."""
    if len(rows) != _COUNT * len(_CELLS):
        raise ValueError("expected 768 histories")
    modes = _NATIVE if set(rows[0]["scores"]) == {"native"} else _FULL
    groups = {c: [] for c in _CELLS}
    ids = set()
    for row in rows:
        _validate(row, modes)
        if row["case_id"] in ids:
            raise ValueError("duplicate case ID")
        ids.add(row["case_id"])
        groups[row["cell"]].append(row)
    if any(len(group) != _COUNT for group in groups.values()):
        raise ValueError("expected 128 histories per cell")
    cells = {c: _group(group, modes) for c, group in groups.items()}
    return {
        "histories": len(rows),
        "cells": cells,
        "lag_strata": {
            c: {
                "lt192": _group([r for r in groups[c] if r["lag"] < 192], modes),
                "ge192": _group([r for r in groups[c] if r["lag"] >= 192], modes),
            }
            for c in _FAR
        },
        "means": {k: _mean(cells, group, modes) for k, group in _GROUPS.items()},
    }


def _check_summary(summary, modes):
    cells = summary["cells"]
    if set(cells) != set(_CELLS) or summary["histories"] != _COUNT * len(_CELLS):
        raise ValueError("incomplete cell grid")
    for cell in cells.values():
        comparisons = cell["comparisons"]
        if (
            cell["histories"] != _COUNT
            or set(cell["scores"]) != set(modes)
            or set(comparisons) != set(modes[1:])
            or len(cell["blocks"]) != 2
        ):
            raise ValueError("inconsistent 245 summary")
        for m, pair in comparisons.items():
            ref = _REFERENCES[m]
            gains, losses = pair["gains"], pair["losses"]
            delta = cell["scores"][m]["hits"] - cell["scores"][ref]["hits"]
            if (
                pair["reference"] != ref
                or min(gains, losses) < 0
                or gains + losses > _COUNT
                or gains - losses != delta
                or pair["net_accuracy_pp"] != 100 * delta / _COUNT
            ):
                raise ValueError("inconsistent paired counts or reference")
            if _number(pair["benefit"]) != float(Decimal(pair["benefit_sum"]) / _COUNT):
                raise ValueError("inconsistent benefit")
            _number(pair["margin_change"])
    if summary["means"] != {k: _mean(cells, group, modes) for k, group in _GROUPS.items()}:
        raise ValueError("inconsistent equal-weight means")
    if set(summary["lag_strata"]) != set(_FAR) or any(
        g["lt192"]["histories"] + g["ge192"]["histories"] != _COUNT
        for g in summary["lag_strata"].values()
    ):
        raise ValueError("inconsistent lag strata")


def _flags(summary, geometry, gradients):
    if len(geometry) != 2 or set(gradients) != set(_CELLS):
        raise ValueError("expected two dictionaries and six gradient cells")
    flags = {
        "decoder": [_number(b["accuracy_drop"], -1, 1) >= 0.10 for b in geometry],
        "saturation": {c: _number(gradients[c]["max_saturation"], 0, 1) > 0.50 for c in _CELLS},
    }
    cells = summary["cells"]
    if not cells["far/1"]["comparisons"]:
        return flags

    def meets(mode, group, threshold):
        return _total(cells, group, mode) >= Decimal(threshold) * _COUNT * len(group)

    flags["direction"] = {
        m: {
            "far_mean": meets(m, _FAR, "0.05"),
            "near": {c: meets(m, (c,), "-0.05") for c in _NEAR},
        }
        for m in _DIRECTIONS
    }
    scale = {c: cells[c]["comparisons"]["S"] for c in _CELLS}
    flags["scale"] = {
        "far_1": meets("S", ("far/1",), "0.05"),
        "far_4_16": meets("S", _FAR[1:], "0.05"),
        "margin": scale["far/1"]["margin_change"] > 0,
        "near_nll": {c: meets("S", (c,), "-0.10") for c in _NEAR},
        "near_accuracy": {c: scale[c]["net_accuracy_pp"] >= -5 for c in _NEAR},
    }
    return flags


def decide(summaries, geometry, gradients):
    """Apply the priority table at 245 after upstream verification and derivative checks."""
    if any(set(source) != set(_ARMS) for source in (summaries, geometry, gradients)):
        raise ValueError("expected exactly four arms")
    arms = {}
    for a in _ARMS:
        _check_summary(summaries[a], _NATIVE if a == "M0" else _FULL)
        arms[a] = _flags(summaries[a], geometry[a], gradients[a])
    review = any(any(arms[a]["decoder"]) or any(arms[a]["saturation"].values()) for a in _PRIMARY)
    directions = {}
    for m in _DIRECTIONS:
        checks = [arms[a]["direction"][m] for a in _PRIMARY]
        directions[m] = all(x["far_mean"] and all(x["near"].values()) for x in checks)
    scale = all(
        x["far_1"]
        and x["far_4_16"]
        and x["margin"]
        and all(x["near_nll"].values())
        and all(x["near_accuracy"].values())
        for x in (arms[a]["scale"] for a in _PRIMARY)
    )
    if review:
        decision = "review_decoder_or_saturation"
        interpretation = "Review decoder separation or saturation on frozen states first."
    elif any(directions.values()):
        decision = "prioritize_direction"
        interpretation = "Prioritize a separate matched-norm direction study."
    elif scale:
        decision = "review_scale_pilot"
        interpretation = (
            "Promote the conditional fixed-scale pilot for review only. No training is authorized."
        )
    else:
        decision = "stop"
        interpretation = "Stop without gain selection, extension or new training."
    return {
        "flags": {
            "arms": arms,
            "decoder_or_saturation": review,
            "direction": directions,
            "scale": scale,
        },
        "decision": decision,
        "interpretation": interpretation,
    }
