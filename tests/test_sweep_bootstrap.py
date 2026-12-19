"""Fixed CPU records in the standard screen's paired-row format."""

import json
from copy import deepcopy

import numpy as np
import pytest

from eval import sweep_bootstrap as job

CELL = {"name": "A1", "split": "far", "n": 32}
PAIRS = {"main": ("A", "B"), "extra": ("B", "A")}


def _row(i, arm):
    group = i % 4
    first = (0, 1, 7, 8)[group]
    hit = group != 2 if arm == "A" else group in (1, 2)
    case = f"case-{i}"
    queries = []
    for j in range(8):
        later = 16 + j if j < first else 15 - j
        queries.append(
            {
                "position": 200 + j,
                "write_position": 31 - later,
                "lag": 200 + j - (31 - later),
                "load_at_query": 32,
                "intervening_writes": later,
                "target": 0,
                "prediction": int(not hit),
                "correct": int(hit),
                "nll": 1.0,
            }
        )
    # A tied argmax is correct for accuracy but fails strict rank one.
    old_tie = arm == "A" and group == 3
    new_tie = arm == "A" and group == 1
    old = {
        "prediction": int(not hit),
        "rank": 2 if old_tie or not hit else 1,
        "margin": 0 if old_tie else 1 if hit else -1,
        "correct": hit,
        "nll": 1.0,
    }
    replacement = 1 + i % 255
    new_hit = group != 2
    new = {
        "prediction": replacement if new_hit else 0,
        "rank": 2 if new_tie or not new_hit else 1,
        "margin": 0 if new_tie else 1 if new_hit else -1,
        "correct": new_hit,
        "nll": 1.0,
    }
    edit = {
        "case_id": case,
        "query": 200,
        "target_write": queries[0]["write_position"],
        "target": 0,
        "replacement": replacement,
        "paths": {"11": {"old": old, "new": new}},
    }
    return dict(
        **CELL,
        case_id=case,
        queries=8,
        correct=8 * hit,
        query_metadata=queries,
        lags=[q["lag"] for q in queries],
        causal=edit,
    )


def _model(correct, first):
    return {
        "cells": [
            dict(**CELL, sequences=1000, queries=8000, correct=correct, accuracy=correct / 8000)
        ],
        "write_order": [
            {"n": 32, "half": "first", "queries": 4000, "correct": first, "accuracy": first / 4000}
        ],
        "first_query": {"32": {"histories": 1000, "joint": 250, "rate": 0.25}},
    }


@pytest.fixture(scope="module")
def rows():
    return {arm: [_row(i, arm) for i in range(1000)] for arm in ("A", "B")}


@pytest.fixture
def standard():
    change = dict(
        **CELL,
        queries=8000,
        gained=4000,
        lost=2000,
        difference_pp=25.0,
        switch_gained=250,
        switch_lost=250,
        switch_difference_pp=0.0,
    )
    return {
        "models": {"A": _model(6000, 2250), "B": _model(4000, 2000)},
        "paired_changes": {"main": [change]},
    }


def test_paired_ratios(rows, standard):
    result = job.evaluate(rows, standard, PAIRS, lambda: None)
    saved = json.loads(json.dumps(result, allow_nan=False))
    job.validate(saved, standard, PAIRS)
    assert saved == job.evaluate(rows, standard, dict(reversed(PAIRS.items())), lambda: None)

    # Independent reference using only the sampled frequencies of the four fixture types.
    rng = np.random.default_rng(3628)
    samples = []
    for _ in range(200):
        groups = rng.integers(1000, size=(50, 1000)) % 4
        a, b, c, d = [(groups == i).sum(axis=1) for i in range(4)]
        samples.append(
            np.column_stack(
                (
                    100 * (a - c + d) / 1000,
                    100 * (8 * d - 7 * c) / (b + 7 * c + 8 * d),
                    100 * (a - b) / 1000,
                )
            )
        )
    intervals = np.percentile(np.vstack(samples), [2.5, 97.5], axis=0).T
    for key, point, ci in zip(
        ("accuracy", "first_half_accuracy", "joint_switch"), (25, 6.25, 0), intervals, strict=True
    ):
        assert saved["contrasts"]["main"][key]["difference_pp"] == point
        assert saved["contrasts"]["main"][key]["ci95_pp"] == pytest.approx(ci)
        assert saved["contrasts"]["extra"][key]["ci95_pp"] == pytest.approx(-ci[::-1])


def test_reject_bad_records(rows, standard):
    broken = {**rows, "B": rows["B"][:-1]}
    with pytest.raises(ValueError, match="1000"):
        job.evaluate(broken, standard, PAIRS, lambda: None)
    for path, bad in [
        (("case_id",), "case-1"),
        (("query_metadata", 2, "target"), 42),
        (("causal", "replacement"), 7),
        (("causal", "paths", "11", "new", "rank"), 2),
        (("correct",), 7),
        (("split",), "near"),
    ]:
        broken = {**rows, "B": list(rows["B"])}
        node = broken["B"][0] = deepcopy(rows["B"][0])
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = bad
        with pytest.raises(ValueError):
            job.evaluate(broken, standard, PAIRS, lambda: None)
    standard["models"]["B"] = _model(4000, 2001)
    with pytest.raises(ValueError, match="summary"):
        job.evaluate(rows, standard, PAIRS, lambda: None)


def test_validate(rows, standard):
    result = job.evaluate(rows, standard, PAIRS, lambda: None)
    for path, bad in [
        (("method", "seed"), 1),
        (("contrasts", "extra", "test"), "A"),
        (("contrasts", "extra", "first_half_accuracy", "difference_pp"), 0),
        (("contrasts", "main", "accuracy", "count"), 7999),
        (("contrasts", "main", "joint_switch", "ci95_pp"), [1, -1]),
        (("contrasts", "main", "joint_switch", "ci95_pp"), [float("nan"), 1]),
        (("contrasts", "main", "accuracy", "ci95_pp"), [0, 101]),
        (("contrasts", "main", "accuracy"), {}),
    ]:
        node = broken = deepcopy(result)
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = bad
        with pytest.raises(ValueError):
            job.validate(broken, standard, PAIRS)
    change = standard["paired_changes"]["main"][0]
    change.update(switch_gained=249, switch_lost=249)
    with pytest.raises(ValueError, match="paired changes"):
        job.validate(result, standard, PAIRS)


def test_duplicate_and_misaligned_cases(rows, standard):
    for arm, match in (("A", "duplicate"), ("B", "unmatched history")):
        broken = {**rows, arm: list(rows[arm])}
        record = broken[arm][0] = deepcopy(rows[arm][0])
        record["case_id"] = record["causal"]["case_id"] = "case-1"
        with pytest.raises(ValueError, match=match):
            job.evaluate(broken, standard, PAIRS, lambda: None)


def test_empty_first_half_draw_and_cancellation():
    first = np.zeros(1000)
    first[0] = 1
    columns = [np.zeros(1000)] * 3
    with pytest.raises(ValueError, match="no first-half"):
        job._intervals(columns, first, lambda: None)

    def stop():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        job._intervals(columns, first, stop)
