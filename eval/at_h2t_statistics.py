"""Descriptive, single-seed H2-T estimates from original paired history rows.

The caller retains the raw rows and checks integrity, edits and control gates.
All accuracy contrasts are left minus right in percentage points. Other rates
(including the inputs to capacity and joint floor/ceiling flags) are fractions.
"""

from collections import defaultdict
from itertools import chain

import numpy as np

from data.synthetic import OFFSETS
from eval import at_shift_screen as screen

_P1, _P2, _REF = "D1-L-P1", "D1-L-P2", "D0-L"
_HYBRIDS = ("A0", "D0", _REF, _P1, _P2, "L16-L", "M0", "M0-d")
_MODELS = ("T0", "T1", *_HYBRIDS)
_OFF = tuple(f"{name}-off" for name in _HYBRIDS)
_PAIRS = (
    (_P1, _REF),
    (_P2, _REF),
    (_P2, _P1),
    (_REF, "D0"),
    (_P1, "D0"),
    (_P2, "D0"),
    (_P1, "L16-L"),
    (_P2, "L16-L"),
    (_REF, "L16-L"),
    ("L16-L", "T0"),
    ("D0", "A0"),
    ("M0-d", "M0"),
    ("M0-d", "D0"),
    ("M0-d", _P1),
    ("M0-d", _P2),
)
_PRIMARY_LOADS = (2, 4)
_CONTINUOUS = {"nll", "candidate_mass", "log_probability_lift"}


def _strata(rows, stream, n, split, requests, case_ids):
    groups = {offset: [] for offset in sorted(OFFSETS[split])}
    if len(rows) != len(groups) * screen._PER_OFFSET:
        raise ValueError(f"{stream} N={n}: incomplete history count")
    for row in rows:
        case_id = row.get("case_id")
        if not case_id or case_id in case_ids:
            raise ValueError("missing or duplicate case_id")
        case_ids.add(case_id)
        offset = row.get("offset")
        if (
            row.get("stream") != stream
            or row.get("split") != split
            or row.get("n") != n
            or offset not in groups
            or len(row.get("lags", ())) != requests
            or row["lags"][0] != offset
            or len(row.get("targets", ())) != requests
            or len(set(row["lags"])) != requests
        ):
            raise ValueError(f"{case_id}: mismatched cell or incomplete requests")
        if requests > 1 and any(name in row for name in _OFF):
            raise ValueError("unexpected intervention read-off scores")
        groups[offset].append(row)
    if any(len(group) != screen._PER_OFFSET for group in groups.values()):
        raise ValueError(f"{stream} N={n}: unbalanced offsets")
    return groups


def _values(rows, names):
    """Keep the same metric columns (including optional edits) on every row."""
    columns = None
    values = []
    for row in rows:
        try:
            metrics = [screen._metrics(row, name) for name in names]
        except KeyError as exc:
            raise ValueError(f"{row['case_id']}: missing model or score {exc}") from exc
        if any(("edited_correct" in row[name]) != ("edit_max_abs" in row[name]) for name in names):
            raise ValueError(f"{row['case_id']}: incomplete edited scores")
        layout = [
            (name, key, weight)
            for name, scores in zip(names, metrics, strict=True)
            for key, (_, weight) in scores.items()
        ]
        if columns is None:
            columns = layout
        elif layout != columns:
            raise ValueError(f"{row['case_id']}: inconsistent edited scores")
        values.append([value for scores in metrics for value, _ in scores.values()])
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite metric")
    for i, (_, key, weight) in enumerate(columns):
        if key not in _CONTINUOUS:
            counts = values[:, i]
            if ((counts < 0) | (counts > weight) | (counts != np.floor(counts))).any():
                raise ValueError(f"invalid {key} count")
    return columns, values


def _estimates(columns, totals, size):
    """Row zero is observed. All later rows use the same bootstrap draw IDs."""
    if not np.isfinite(totals).all():
        raise ValueError("nonfinite bootstrap totals")
    denominators = np.array([size * weight for _, _, weight in columns])
    bounds = np.quantile(totals[1:], [0.025, 0.975], axis=0).T / denominators[:, None]
    metrics = defaultdict(dict)
    hits = {}
    for i, (name, key, _) in enumerate(columns):
        total = totals[0, i]
        denom = int(denominators[i])
        metrics[name][key] = {
            "numerator": float(total) if key in _CONTINUOUS else int(total),
            "denominator": denom,
            "value": float(total / denom),
            "ci95": bounds[i].tolist(),
        }
        if key == "accuracy":
            hits[name] = totals[:, i]
    return metrics, hits


def _interval(points):
    return {"value": float(points[0]), "ci95": np.quantile(points[1:], [0.025, 0.975]).tolist()}


def _contrasts(hits, denominator):
    pairs = list(_PAIRS)
    if _OFF[0] in hits:
        pairs.extend(zip(_OFF, _HYBRIDS, strict=True))
    result = {
        f"{left} minus {right}": _interval(100 * (hits[left] - hits[right]) / denominator)
        for left, right in pairs
    }
    result["D1-L mean minus D0-L"] = _interval(
        50 * (hits[_P1] + hits[_P2] - 2 * hits[_REF]) / denominator
    )
    return result


def _flags(hits, denominator):
    ref = hits[_REF][0]
    return {
        name: {
            "joint_floor": bool(100 * max(ref, hits[name][0]) <= 10 * denominator),
            "joint_ceiling": bool(100 * min(ref, hits[name][0]) >= 97 * denominator),
        }
        for name in (_P1, _P2)
    }


def _primary(seen, size):
    # Equal-sized offset groups and loads make pooled hit counts exact. Work
    # in counts through subtraction so that a zero effect has an exact sign.
    totals = {name: sum(seen[n][name] for n in _PRIMARY_LOADS) for name in (_P1, _P2, _REF)}
    denom = size * len(_PRIMARY_LOADS)
    p1 = 100 * (totals[_P1] - totals[_REF]) / denom
    p2 = 100 * (totals[_P2] - totals[_REF]) / denom
    flags = {str(n): _flags(seen[n], size) for n in _PRIMARY_LOADS}
    uninformative = [
        name for name in (_P1, _P2) if all(any(load[name].values()) for load in flags.values())
    ]
    opposite = bool(p1[0] * p2[0] < 0)
    return {
        "stream": "seen",
        "loads": list(_PRIMARY_LOADS),
        "reference": _REF,
        "histories": denom,
        "unit": "percentage points",
        "p1": _interval(p1),
        "p2": _interval(p2),
        "pooled": _interval((p1 + p2) / 2),
        "p2_minus_p1": _interval(p2 - p1),
        "by_load": flags,
        "opposite_signs": opposite,
        "uninformative_permutations": uninformative,
        "inconclusive": opposite or bool(uninformative),
    }


def summarize(cells, check_budget):
    """Summarize the 22 paired screen cells, excluding validation and training.

    cells maps (stream, numeric load) to rows in consumption order. The returned
    cells and capacity lists follow the shifted screen schema, including -off
    model names. contrasts has one entry per stream/load, including replications
    and interventions separately. primary is the only cross-load effect.
    """
    check_budget()
    expected = {(s, n) for s, (_, loads) in screen._STREAMS.items() for n in loads}
    if cells.keys() != expected:
        raise ValueError("incomplete or unexpected H2-T cells")
    rng = np.random.default_rng(11)
    case_ids = set()
    results, contrasts = [], []
    curves = defaultdict(dict)
    seen = {}
    group_count = 0
    for stream, n in sorted(expected):
        check_budget()
        split = screen._STREAMS[stream][0]
        intervention = stream.startswith("intervention-")
        requests = min(n, 3) if intervention else 1
        names = _MODELS if intervention else _MODELS + _OFF
        rows = cells[stream, n]
        groups = _strata(rows, stream, n, split, requests, case_ids)
        columns, values = _values(chain.from_iterable(groups.values()), names)
        combined = np.zeros((screen._DRAWS + 1, len(columns)))
        by_offset = {name: {} for name in names}
        differences = {}
        for i, offset in enumerate(groups):
            check_budget()
            size = screen._PER_OFFSET
            group = values[i * size : (i + 1) * size]
            totals = np.vstack((group.sum(axis=0), screen._bootstrap(group, rng)))
            combined += totals
            group_count += 1
            metrics, hits = _estimates(columns, totals, size)
            differences[str(offset)] = _contrasts(hits, size * requests)
            for name in names:
                by_offset[name][str(offset)] = metrics[name]
                if stream in ("near", "seen"):
                    # Store only integer hits (at most 1,000) between loads.
                    curves[name, stream, offset][n] = hits[name].astype(np.uint16)

        metrics, hits = _estimates(columns, combined, len(rows))
        for name in names:
            if "edited_accuracy" in metrics[name]:
                maximum = np.asarray([row[name]["edit_max_abs"] for row in rows], dtype=float)
                if not np.isfinite(maximum).all():
                    raise ValueError("nonfinite edit_max_abs")
                metrics[name]["edit_max_abs"] = float(maximum.max())
            results.append(
                {
                    "model": name,
                    "stream": stream,
                    "split": split,
                    "n": n,
                    "histories": len(rows),
                    "metrics": metrics[name],
                    "by_offset": by_offset[name],
                }
            )
            if stream in ("near", "seen"):
                curves[name, stream, None][n] = hits[name].astype(np.uint16)
        denominator = len(rows) * requests
        contrasts.append(
            {
                "stream": stream,
                "n": n,
                "accuracy_pp": _contrasts(hits, denominator),
                "by_offset": differences,
                "flags": _flags(hits, denominator),
            }
        )
        if stream == "seen" and n in _PRIMARY_LOADS:
            seen[n] = {name: hits[name].copy() for name in (_P1, _P2, _REF)}

    capacity = []
    for (name, stream, offset), points in curves.items():
        check_budget()
        size = screen._PER_OFFSET * (len(OFFSETS[stream]) if offset is None else 1)
        rates = {n: counts / size for n, counts in points.items()}
        capacity.append(dict(model=name, stream=stream, offset=offset, **screen._capacity(rates)))
    check_budget()
    return {
        "primary": _primary(seen, screen._PER_OFFSET * len(OFFSETS["seen"])),
        "cells": results,
        "contrasts": contrasts,
        "capacity": capacity,
        "bootstrap": {
            "seed": 11,
            "draws": screen._DRAWS,
            "unit": "history",
            "strata": ["stream", "n", "offset"],
            "groups": group_count,
            "per_group": screen._PER_OFFSET,
        },
    }
