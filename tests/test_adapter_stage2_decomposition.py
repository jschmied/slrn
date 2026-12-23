"""Synthetic CPU controls for the separated forced-choice decisions."""

from itertools import product

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from slrn.adapter.stage2_decomposition import experiment, inputs, metrics
from slrn.adapter.stage2_task_search.experiment import combine, scores


def synthetic():
    cases = []
    for i, (order, base, shifts) in enumerate(inputs.decks()):
        rows = []
        for task, layout, a, b in product(range(2), range(2), range(4), range(4)):
            if task == 0:
                card = base[shifts[b] :] + base[: shifts[b]]
                line = order.index(a)
                ids = (1, 3 + layout, 5 + a, *[20 + k for k in card])
                gold = inputs.TOKENS[0][card[a]]
            else:
                card = (-1,) * 4
                line = -1
                ids = (2, 3 + layout, 5 + a, 10 + b)
                gold = inputs.TOKENS[1][(a + b) % 4]
            rows.append(
                {
                    "task": task,
                    "layout": layout,
                    "first": a,
                    "second": b,
                    "card": card,
                    "line": line,
                    "ids": ids,
                    "end": len(ids) - 1,
                    "gold": gold,
                }
            )
        inputs.check_edits(rows)
        cases.append({"start": i + 1, "index": i, "rows": rows})
    return {"cases": cases, "width": 7, "models": ["1.5", "3"]}


def fixture(panel, tie=False):
    x = metrics.metadata(panel["cases"])
    x["valid"] = np.arange(panel["width"]) <= x["end"][:, None]
    parts = []
    for j in range(0, len(x["gold"]), 64):
        z = torch.zeros(64, 11000)
        gold = x["gold"][j : j + 64]
        if not tie:
            z[np.arange(64), gold] = 2
        z[:, 4] = 3
        parts.append(scores(z, x["choices"][j : j + 64], gold))
    x.update(combine(parts))
    x["mass"] = np.exp(x["candidate"].astype(float) - x["lse"][:, None]).sum(1)
    return x


def test_separate_decisions_and_corruption():
    panel = synthetic()
    x = fixture(panel)
    result = metrics.recount(panel, x)
    for task in inputs.TASKS:
        r = result[task]
        assert r["passed"] and len(r["checks"]) == 65 and r["perfect_backgrounds"] == 48
        assert r["off_list"] == 1536 and r["full_hits"] == 0 and r["flips"] == 0
        assert np.array_equal(r["answer_confusion"], np.eye(4, dtype=int) * 384)
    assert result["C"]["selected_lines"] == [384] * 4
    assert result["T"]["neither"]["hits"] == 864 and result["T"]["neither"]["union"] == 0
    assert result["T"]["north_or_straight"]["hits"] == 672
    for k in (
        "task",
        "card",
        "line",
        "end",
        "gold",
        "forced",
        "mass",
        "forced_margin",
        "candidate",
    ):
        bad = x[k].copy()
        bad.flat[0] += 1
        with pytest.raises(ValueError):
            metrics.recount(panel, {**x, k: bad})
    ties = fixture(panel, True)
    assert np.array_equal(ties["forced"], ties["choices"].min(1))
    mixed = {
        k: np.concatenate(
            [
                v.reshape((48, 64) + v.shape[1:])[:, :32],
                ties[k].reshape((48, 64) + v.shape[1:])[:, 32:],
            ],
            axis=1,
        ).reshape(v.shape)
        for k, v in x.items()
    }
    y = metrics.recount(panel, mixed)
    assert y["C"] == result["C"] and not y["T"]["passed"]
    assert y["T"]["forced_ties"] == 1536 and y["T"]["checks"]["overall"]["hits"] == 384
    assert y["T"]["neither"] == {
        "hits": 192,
        "total": 864,
        "heading": 288,
        "turn_from_north": 288,
        "overlap": 96,
        "union": 480,
    }


@pytest.mark.parametrize("task", inputs.TASKS)
def test_all_cells_and_factor_pairs(task):
    panel = synthetic()
    meta = metrics.metadata(panel["cases"])
    mask = meta["task"] == inputs.TASKS.index(task)
    target = metrics.validate_grid(panel, meta)[mask]
    fields = {k: v[mask] for k, v in meta.items()}
    column = target if task == "C" else fields["second"]
    for layout, a, b in product(range(2), range(4), range(4)):
        rows = np.flatnonzero((fields["layout"] == layout) & (fields["first"] == a) & (column == b))
        assert len(rows) == 48
        hit = np.ones(metrics.SHAPE, dtype=bool)
        hit.flat[rows[:7]] = False
        name = f"order{layout}/cell/{a}/{b}"
        good = metrics.gates(task, hit, fields, target)
        assert good["passed"] and good["checks"][name]["hits"] == 41
        hit.flat[rows[7]] = False
        bad = metrics.gates(task, hit, fields, target)
        assert not bad["passed"] and bad["checks"][name]["shortfall"] == 1
        assert [k for k, v in bad["checks"].items() if v["shortfall"]] == [name]
    hit = np.random.default_rng(42).random(metrics.SHAPE) < 0.9
    checks = metrics.gates(task, hit, fields, target)["checks"]
    for layout in range(2):
        names = ("direction", "remap") if task == "C" else ("heading", "turn")
        for axis, name in enumerate(names, 1):
            grid = np.moveaxis(hit[:, layout], axis, -1)
            n = sum(int((grid[..., i] & grid[..., j]).sum()) for i in range(4) for j in range(i))
            assert checks[f"order{layout}/pairs/{name}"]["hits"] == n


def test_edits_estimates_and_deadline():
    rows = synthetic()["cases"][0]["rows"]
    for i in (0, 32):
        saved = rows[i + 1]["ids"]
        rows[i + 1]["ids"] = rows[i]["ids"]
        with pytest.raises(ValueError, match="factor edit"):
            inputs.check_edits(rows)
        rows[i + 1]["ids"] = saved
    results = [
        {task: {"by_background": [n] * 48} for task, n in zip(inputs.TASKS, counts, strict=True)}
        for counts in ((16, 8), (20, 4))
    ]
    paired = metrics.paired(results)
    assert len(paired) == 8
    for k, v in (("3/C_minus_T", 50), ("3_minus_1.5/T", -12.5), ("1.5/C", 50)):
        assert paired[k]["ci95_pp"] == [v, v] and paired[k]["mean_pp"] == v
    assert not experiment.budget([1], 200, 0)["admitted"]
    assert experiment.budget([1], 200, 1)["admitted"]
    assert not experiment.budget([1] * 48, 56, 1)["admitted"]
    assert experiment.budget([1] * 48, 56.25, 1)["admitted"]
