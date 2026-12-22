"""CPU-only F tests. Synthetic logits and training fixtures, no measured panel scores."""

import json
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from test_adapter_stage2 import setup_tiny

from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_format import experiment as ex
from slrn.adapter.stage2_format import metrics
from slrn.adapter.stage2_format.inputs import FORMS, LABELS, NO, YES, template
from slrn.adapter.stage2_format.protocol import PLAN
from slrn.adapter.stage2_format.runner import execute


def fake(form, start=7568):
    a, b = LABELS[form[0]]
    gold = np.tile([a, b, b, a], (128, 1))
    m = np.where(gold == a, 1.0, -1.0)
    return {
        "index": np.arange(start, start + 128),
        "top": gold.copy(),
        "forced": gold.copy(),
        "gold": gold,
        "equal": m,
        "unequal": np.zeros_like(m),
        "margin": m,
        "nll": np.ones_like(m),
    }


def test_forms_and_token_ties():
    assert sha(Path("docs/adapter-stage2-format.md")) == PLAN
    assert FORMS == ("Y0", "S0", "R0", "Y4", "S4", "R4")
    for f in FORMS:
        system, ask, demos = template(f)
        assert ("different code words" in system and "different code words" in ask) == f.startswith(
            "R"
        )
        assert ("Same or Different" in system) == f.startswith("S")
        assert demos.count(" -> ") == (4 if f.endswith("4") else 0)
    assert template("R4")[2] == (
        "Examples:\nalpha, alpha -> No\nalpha, beta -> Yes\n"
        "beta, alpha -> Yes\nbeta, beta -> No\n\n"
    )
    assert LABELS["R"] == (NO, YES)
    for a, b in LABELS.values():
        logits = torch.zeros(4, 34000)
        logits[:, a] = torch.tensor([2.0, -2.0, 1.0, 0.0])
        logits[2, 17] = 4
        x = ex.scores(logits, (a, b))
        assert x["forced"].tolist() == [[a, b, a, min(a, b)]]
        assert x["gold"].tolist() == [[a, b, b, a]]
        assert x["top"][0, 2] == 17
        assert x["margin"].tolist() == [[2.0, -2.0, 1.0, 0.0]]


@torch.no_grad()
def test_stock_logits_positions_and_independence():
    model, *_ = setup_tiny()
    seq = [(1, 2, 3, 4) if j % 2 else (5, 6, 7) for j in range(64)]
    starts = [700 + j for j in range(64)]
    ids = torch.tensor([s + (0,) * (7 - len(s)) for s in seq])
    pos = torch.tensor(starts)[:, None] + torch.arange(7)
    h = model.model(ids, position_ids=pos, use_cache=False).last_hidden_state
    expected = model.lm_head(h[torch.arange(64), [len(s) - 1 for s in seq]])
    assert torch.equal(expected, ex.forward(model, seq, starts, 7))
    seq[1] = (9, 8, 7, 6)
    result = ex.forward(model, seq, starts, 7)
    assert torch.equal(result[2:], expected[2:]) and not torch.equal(result[1], expected[1])


def test_thresholds_selection_and_diagnostics():
    data = {k: fake(k) for k in FORMS}
    first = metrics.screen(data)
    assert first["winner"] == "Y0"
    assert first["full"]["reversal"]["0"] == {"both_correct": 1.0, "yes_no_flip": 1.0}
    assert first["rows"]["R0"]["interaction"] == 2
    assert all(r["full"]["hits"] == 128 for r in first["rows"]["S4"]["by_order"].values())
    row = data["Y0"]
    row["top"][:38, 0] = 0
    row["top"][38:51, 1] = 0
    first = metrics.screen(data)
    y = first["rows"]["Y0"]
    assert y["passed"] and y["full"]["hits"] == 461 and y["full"]["strict"] == 77
    assert y["full"]["confusion"]["equal"]["other"] == 38
    assert first["full"]["four_minus_plain"]["Y"]["accuracy"]["gained"] == 51
    row["top"][38, 1] = row["gold"][38, 1]
    row["top"][38, 0] = 0
    assert not metrics.screen(data)["rows"]["Y0"]["gates"]["equal"]
    row["top"][38, 0] = row["gold"][38, 0]
    row["top"][38:52, 1] = 0
    assert (row["top"] == row["gold"]).sum() == 460
    assert not metrics.screen(data)["rows"]["Y0"]["gates"]["full"]
    # S0 has fewer hits, but retains more complete quartets than Y4.
    for form in ("R0", "R4", "S4"):
        data[form]["top"][:] = 0
    data["S0"]["top"][0, :] = 0
    data["Y4"]["top"][:2, 0] = 0
    assert metrics.screen(data)["winner"] == "S0"
    data["Y4"]["top"][1, 0] = YES
    assert metrics.screen(data)["winner"] == "Y4"
    with pytest.raises(ValueError, match="only the winner"):
        metrics.recount(data, {"S0": fake("S0", 7696)})
    with pytest.raises(ValueError, match="incomplete"):
        metrics.recount(data, {"Y4": fake("Y4")})


@pytest.mark.parametrize("outcome", ["screen_miss", "validation_miss", "format_pass"])
def test_locked_validation(monkeypatch, tmp_path, outcome):
    model, *_ = setup_tiny()
    log = Progress(tmp_path)
    for name in ("manifest", "plan"):
        (tmp_path / (name + ".json")).write_text("{}")
    manifest = {
        "width": 101,
        "preflight": list(range(16)),
        "screen": list(range(7568, 7696)),
        "validation": list(range(7696, 7824)),
    }
    order = []

    def evaluate(model, group, form, width):
        assert len(group) == 16 and width == 101
        order.append((group[0], form))
        validation = group[0] >= 7696
        if validation:
            lock = json.loads((tmp_path / "selection.json").read_text())
            assert form == lock["screen"]["winner"] == "Y0"
            assert len(lock["files"]) == 8 and all(
                sha(tmp_path / k) == v for k, v in lock["files"].items()
            )
        x = fake(form, group[0])
        if outcome == "screen_miss" or (validation and outcome == "validation_miss"):
            x["top"][:] = 0
        return {k: v[:16] for k, v in x.items()}

    monkeypatch.setattr(ex, "evaluate", evaluate)
    r = ex.run(model, manifest, tmp_path, log, time.monotonic() + 600)
    assert r["decision"] == "stop_for_review" and r["interpretation"] == outcome
    assert r["passed"] == (outcome == "format_pass")
    assert order[:7] == [(0, k) for k in (*FORMS, "Y4")]
    assert order[7:55] == [(i, f) for i in range(7568, 7696, 16) for f in FORMS]
    validation = [] if outcome == "screen_miss" else [(i, "Y0") for i in range(7696, 7824, 16)]
    assert order[55:] == validation
    assert len(list(tmp_path.glob("validation-*.npz"))) == len(validation)
    assert all(sha(tmp_path / k) == v for k, v in r["files"].items())
    json.dumps(r, allow_nan=False)


def test_failed_checks(tmp_path):
    with pytest.raises(ValueError, match="outside inputs"):
        execute(Namespace(out=tmp_path / "child", composition=tmp_path))
    assert not (tmp_path / "child").exists()
    assert ex.budget(10, 137.5)["admitted"] and not ex.budget(10, 137.49)["admitted"]
    x = fake("R0")
    x["forced"][0, 1] = NO
    with pytest.raises(ValueError, match="prediction"):
        metrics.summarize(x, "R0", 7568)
    with pytest.raises(ValueError, match="files"):
        ex.load_panel(tmp_path, "screen", FORMS)
