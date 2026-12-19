"""Small hand-built near grids with simulated query scores."""

import json
import math
from unittest.mock import Mock, call

import pytest
import torch

from data.manifests import Case
from data.synthetic import LOADS, OFFSETS, TIME, _events
from eval import at_h2t_gain_near as gain


def _metrics(hits, count):
    return {"accuracy": {"numerator": hits, "denominator": count}}


@pytest.fixture
def grid(monkeypatch):
    monkeypatch.setattr(gain, "_PER_OFFSET", 2)
    cases, cells = [], []
    for n in LOADS:
        cells.append(
            {
                "model": "M0",
                "stream": "near",
                "n": n,
                "histories": 8,
                "metrics": _metrics(5, 8),
                "by_offset": {str(d): _metrics(2 if d == 31 else 1, 2) for d in OFFSETS["near"]},
            }
        )
    for label in (255, 0):
        for d in reversed(OFFSETS["near"]):
            for n in LOADS:
                writes = {j: (TIME, 3) for j in range(n - 1)}
                writes[160 - d] = (TIME, label)
                sample = _events(161, writes, {160: 160 - d}, "near", (d,))
                cases.append(Case(f"{label}/{d}/{n}", sample, source="near"))
    cells.extend([dict(cells[0], stream="intervention-near"), dict(cells[0], model="M0-off")])
    return cases, {"cells": cells}


def _predict(model, samples, values, check, *, parity):
    unity = torch.zeros(len(samples), 256)
    amplified = torch.zeros_like(unity)
    for i, s in enumerate(samples):
        if s.queries[0].lag == 31:
            unity[i, s.targets[160]] = 1
        amplified[i, 255] = 2
    return unity, amplified


@torch.inference_mode()
def test_near(tmp_path, grid):
    cases, matrix = grid
    model, check = object(), Mock()
    predict = Mock(side_effect=_predict)
    path = tmp_path / "near.jsonl"
    result = gain.near(model, "M0", iter(cases), matrix, path, predict, check)
    assert predict.call_args_list == [
        call(model, [c.sample for c in cases[:32]], None, check, parity=True),
        call(model, [c.sample for c in cases[32:]], None, check, parity=False),
    ]
    check.assert_called_with()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["case_id"] for r in rows] == [c.case_id for c in cases]
    assert rows[0]["load"] == 1 and rows[0]["lag"] == 31
    assert rows[0]["unity"] == pytest.approx(
        {"correct": 1, "nll": math.log(255 + math.e) - 1, "margin": 1}
    )
    log_z = math.log(255 + math.exp(2))
    assert rows[0]["amplified"] == pytest.approx({"correct": 1, "nll": log_z - 2, "margin": 2})
    assert rows[-1]["amplified"] == pytest.approx({"correct": 0, "nll": log_z, "margin": -2})
    assert rows[-1]["unity"]["margin"] == 0 and rows[-1]["unity"]["correct"] == 1

    assert list(result["by_load"]) == list(map(str, LOADS))
    load = result["by_load"]["128"]
    assert load["count"] == 8 and load["unity_correct"] == 5 and load["amplified_correct"] == 4
    assert load["gains"] == 3 and load["losses"] == 4 and load["net_accuracy_pp"] == -12.5
    assert load["margin_change"] == -0.25
    assert load["by_offset"]["8"]["nll_change"] == pytest.approx(log_z - 1 - math.log(256))
    assert load["by_offset"]["31"]["net_accuracy_pp"] == -50
    assert result["by_offset"]["31"]["count"] == 16
    assert result["by_offset"]["31"]["losses"] == 8
    assert "case_id" not in json.dumps(result, allow_nan=False)
    with pytest.raises(FileExistsError):
        gain.near(model, "M0", cases, matrix, path, _predict, check)


@pytest.mark.parametrize("level", ["load", "offset"])
def test_matrix_mismatch(tmp_path, grid, level):
    cases, matrix = grid
    cell = matrix["cells"][0]
    metrics = cell["metrics"] if level == "load" else cell["by_offset"]["16"]
    metrics["accuracy"]["numerator"] -= 1
    with pytest.raises(ValueError, match="unity near accuracy"):
        gain.near(None, "M0", cases, matrix, tmp_path / "rows", _predict, lambda: None)


def test_incomplete(tmp_path, grid):
    cases, matrix = grid
    with pytest.raises(ValueError, match="unbalanced"):
        gain.near(None, "M0", cases[:-1], matrix, tmp_path / "rows", _predict, lambda: None)


def test_nonfinite(tmp_path, grid):
    cases, matrix = grid
    logits = torch.zeros(32, 256)
    predict = Mock(return_value=(logits, logits + torch.inf))
    with pytest.raises(FloatingPointError, match="nonfinite"):
        gain.near(None, "M0", cases, matrix, tmp_path / "rows", predict, lambda: None)


def test_deadline(tmp_path, grid):
    cases, matrix = grid
    predict = Mock()
    with pytest.raises(TimeoutError):
        gain.near(
            None, "M0", cases, matrix, tmp_path / "rows", predict, Mock(side_effect=TimeoutError)
        )
    predict.assert_not_called()
