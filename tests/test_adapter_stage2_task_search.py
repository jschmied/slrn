"""Synthetic tests only. Never score a registered panel."""

import time
from itertools import product

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_composition.experiment import fingerprint
from slrn.adapter.stage2_task_search import experiment as ex
from slrn.adapter.stage2_task_search import metrics, runner


def panel(p):
    cases = []
    n = 2 if p % 2 else 3
    for i in range(96):
        rows = []
        for layout, a, b in product(range(2), range(n), range(n)):
            y = 1 + ((i + a + b) % 3 if n == 3 else 2 * a + b)
            rows.append({"layout": layout, "a": a, "b": b, "gold": y, "ids": [y], "end": 0})
        cases.append(
            {
                "index": i,
                "start": 800,
                "intermediates": [6, 7, 8] if n == 3 else [],
                "tokens": list(range(1, 4 if n == 3 else 5)),
                "rows": rows,
            }
        )
    return {
        "model": "1.5" if p < 2 else "3",
        "task": "path" if n == 3 else "compass",
        "panel": p,
        "width": 1,
        "cases": cases,
    }


def test_ties_and_nonfinite():
    logits = torch.tensor([[0.0, 2.0, 2.0, 2.0], [3.0, 1.0, 2.0, 2.0]])
    row = ex.scores(logits, [[3, 2], [3, 2]], [3, 2])
    assert row["top"].tolist() == [1, 0] and row["forced"].tolist() == [2, 2]
    assert row["ties"].tolist() == [3, 1] and row["forced_ties"].tolist() == [2, 2]
    logits[1, 0] = torch.nan
    with pytest.raises(ValueError):
        ex.scores(logits, [[3, 2], [3, 2]], [3, 2])


@pytest.mark.parametrize("p", [0, 1])
def test_forced_alone_never_enough(p):
    t = panel(p)
    x = metrics.metadata(t["cases"])
    logits = torch.zeros(len(x["gold"]), 9)
    logits[np.arange(len(logits)), x["gold"]] = 1
    logits[:, 6] = 2
    x.update(ex.scores(logits, x["choices"], x["gold"]))
    r = metrics.recount(t, x)
    assert r["forced"]["passed"] and not r["passed"] and r["full"]["hits"] == 0
    assert r["intermediate"] == (1728 if p == 0 else 0)
    x["forced"][0] = 9
    with pytest.raises(ValueError, match="score drift"):
        metrics.recount(t, x)


def test_strict_and_class_and_pair_gates():
    labels = np.tile(np.arange(4).reshape(2, 2), (96, 1, 1))
    hits = np.ones((96, 2, 2, 2), dtype=bool)
    for i in range(39):
        hits[i, i % 2, i // 2 % 2, i // 4 % 2] = False
    assert not metrics.gates(hits, labels, 2)["passed"]
    hits[38] = True
    assert metrics.gates(hits, labels, 2)["passed"]
    hits[:] = True
    hits[:15, 1, 1, 1] = False
    assert not metrics.gates(hits, labels, 2)["passed"]
    hits[:] = True
    for i in range(20):
        hits[i, 1, 0, i % 2] = False
        hits[i, 1, 1, 1 - i % 2] = False
    r = metrics.gates(hits, labels, 2)
    assert r["layouts"][1]["both_correct"] == [152, 152] and not r["passed"]


@pytest.mark.parametrize("winner", [0, 1, 2, 3, None])
def test_sequential_seal(monkeypatch, tmp_path, winner):
    panels = [panel(i) for i in range(4)]
    loaded = []
    for name in ("plan.json", "manifest.json"):
        (tmp_path / name).write_text("{}")

    def load(size):
        loaded.append(size)
        model = torch.nn.Linear(1, 1).eval().requires_grad_(False)
        model.device = torch.device("cpu")
        monkeypatch.setitem(runner.STATES, size, fingerprint(model, {}, {})[1])
        return model, {}

    def forward(model, rows, starts, width):
        p = len(list(tmp_path.glob("selection-*.json")))
        out = torch.zeros(len(rows), 9)
        out[range(len(rows)), [r["ids"][0] for r in rows]] = 1
        if p != winner:
            out[:, 0] = 2
        return out

    monkeypatch.setattr(ex, "forward", forward)
    res = runner.search(panels, load, tmp_path, Progress(tmp_path), time.monotonic() + 600)
    assert res["nominated"] == winner and res["decision"] == "stop_for_review"
    count = 4 if winner is None else winner + 1
    assert loaded == (["1.5"] if count <= 2 else ["1.5", "3"])
    assert len(list(tmp_path.glob("*.npz"))) == 12 * count and res["skipped"] == list(
        range(count, 4)
    )
    assert len(list(tmp_path.glob("selection-*.json"))) == count
    with (tmp_path / "panel-0-0.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="evidence drift"):
        ex.verify(tmp_path, res["files"])


def test_budget_uses_slower_of_first_and_mean():
    assert ex.budget([1, 3], 69)["admitted"]
    assert not ex.budget([3, 1], 69)["admitted"]


def test_padded_forward_matches_frozen_decoder():
    from test_adapter_stage2 import setup_tiny

    model = setup_tiny()[0]
    rows = [{"ids": [1, 4], "end": 1}, {"ids": [6, 8, 2], "end": 2}]
    x = torch.tensor([[1, 4, 0], [6, 8, 2]])
    positions = torch.tensor([[823, 824, 825], [807, 808, 809]])
    expected = model(x, position_ids=positions, use_cache=False).logits
    actual = ex.forward(model, rows, [823, 807], 3)
    assert torch.equal(actual, expected[[0, 1], [1, 2]])


def test_repeat_mismatch_stops_before_selection(monkeypatch, tmp_path):
    p = panel(1)
    pins = iter(("before", "after"))
    monkeypatch.setattr(ex, "evaluate", lambda *_: ({"fake": np.ones(64)}, next(pins)))
    with pytest.raises(ValueError, match="preflight drift"):
        ex.screen(None, p, tmp_path, Progress(tmp_path), time.monotonic() + 600, {})
    assert (tmp_path / "panel-1-0.npz").exists()
    assert not list(tmp_path.glob("selection*"))
