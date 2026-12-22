"""Synthetic tests for the controlled composition panel, without dev scoring."""

from itertools import product

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from slrn.adapter.stage2_forced_choice import experiment, inputs, metrics
from slrn.adapter.stage2_task_search.experiment import scores


def synthetic():
    cases = []
    for i, (order, base, shifts) in enumerate(inputs.decks()):
        rows = []
        for layout, h, t, m in product(range(2), range(4), range(4), range(4)):
            card = base[shifts[m] :] + base[: shifts[m]]
            d = (h + t) % 4
            ids = (layout + 1, h + 3, t + 9, *[20 + k for k in card])
            rows.append(
                {
                    "ids": ids,
                    "layout": layout,
                    "end": len(ids) - 1,
                    "heading": h,
                    "turn": t,
                    "remap": m,
                    "card": card,
                    "direction": d,
                    "line": order.index(d),
                    "gold": inputs.TOKENS[card[d]],
                }
            )
        inputs.check_edits(rows)
        cases.append({"start": i + 1, "index": i, "rows": rows})
    return {"cases": cases, "width": 7, "models": ["1.5", "3"]}


def test_forced_only_and_corruption():
    panel = synthetic()
    row = metrics.metadata(panel["cases"])
    row["valid"] = np.arange(panel["width"]) <= row["end"][:, None]
    logits = torch.zeros(len(row["gold"]), 500)
    logits[np.arange(len(logits)), row["gold"]] = 2
    logits[:, 4] = 3
    row.update(scores(logits, row["choices"], row["gold"]))
    row["mass"] = np.exp(row["candidate"].astype(float) - row["lse"][:, None]).sum(1)
    result = metrics.recount(panel, row)
    assert result["passed"] and result["off_list"] == 6144 and result["full_hits"] == 0
    assert result["perfect_backgrounds"] == 48
    assert np.array_equal(result["direction_confusion"], np.eye(4, dtype=int) * 1536)
    for k in ("card", "heading", "end", "gold", "forced", "mass", "forced_margin", "candidate"):
        bad = row[k].copy()
        bad.flat[0] += 1
        with pytest.raises(ValueError):
            metrics.recount(panel, {**row, k: bad})


def test_each_cell_is_binding():
    panel = synthetic()
    meta = metrics.metadata(panel["cases"])
    meta["label"] = metrics.validate_grid(panel, meta)
    for layout, h, t in product(range(2), range(4), range(4)):
        hit = np.ones(metrics.SHAPE, dtype=bool)
        hit[:7, layout, h, t, :] = False
        name = f"order{layout}/cell/{h}/{t}"
        good = metrics.gates(hit, meta)
        assert good["passed"] and good["checks"][name]["hits"] == 164
        hit[7, layout, h, t, 0] = False
        bad = metrics.gates(hit, meta)
        assert not bad["passed"] and bad["checks"][name]["shortfall"] == 1
        assert [k for k, v in bad["checks"].items() if v["shortfall"]] == [name]
    for v in good["checks"].values():
        n = v["required"]
        assert metrics.gate(n, v["total"], n)["shortfall"] == 0
        assert metrics.gate(n - 1, v["total"], n)["shortfall"] == 1


def test_edits_pairs_and_budget():
    panel = synthetic()
    rows = panel["cases"][0]["rows"]
    rows[1]["ids"] = rows[0]["ids"]
    with pytest.raises(ValueError, match="factor edit"):
        inputs.check_edits(rows)
    meta = metrics.metadata(panel["cases"])
    meta["label"] = metrics.validate_grid(panel, meta)
    rng = np.random.default_rng(42)
    hit = rng.random(metrics.SHAPE) < 0.9
    info = metrics.gates(hit, meta)["checks"]
    for layout in range(2):
        for axis, name in enumerate(("heading", "turn", "remap"), 1):
            grid = np.moveaxis(hit[:, layout], axis, -1)
            count = sum(
                int((grid[..., i] & grid[..., j]).sum()) for i in range(4) for j in range(i)
            )
            assert count == info[f"order{layout}/pairs/{name}"]["hits"]
    paired = metrics.paired([{"by_background": [32] * 48}, {"by_background": [64] * 48}])
    assert paired["3_minus_1.5"]["ci95_pp"] == [25.0, 25.0]
    assert not experiment.budget([1], 200, 0)["admitted"]
    assert experiment.budget([1], 200, 1)["admitted"]
    assert not experiment.budget([1] * 96, 56, 1)["admitted"]
