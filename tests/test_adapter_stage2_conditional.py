"""Synthetic CPU checks. No pretrained scoring or new panel draws."""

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

from slrn.adapter.s1_data import sample
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_conditional import experiment as ex
from slrn.adapter.stage2_conditional import inputs, metrics
from slrn.adapter.stage2_conditional.protocol import PLAN
from slrn.adapter.stage2_conditional.runner import execute

START = inputs.START
TOKENS = np.tile([7, 3], (128, 1))


def perfect(start=START):
    gold = np.tile([7, 7, 3, 3, 7, 3, 7, 3], (128, 1))
    delta = np.where(gold == 7, 2.0, -2.0)
    return {
        "index": np.arange(start, start + 128),
        "tokens": TOKENS.copy(),
        "top": gold.copy(),
        "forced": gold.copy(),
        "gold": gold,
        "u": delta,
        "v": np.zeros_like(delta),
        "margin": delta.copy(),
        "nll": np.ones_like(delta),
    }


def test_protocol_and_assignment():
    assert sha(Path("docs/adapter-stage2-conditional.md")) == PLAN
    assert START == 7824 and inputs.LAYOUTS == ("SRB", "SBR", "RBS", "BRS")
    for i in range(16):
        h = sample("train", i)
        slots, labels = inputs.roles(i, h)
        assert "".join(sorted(slots, key=slots.get)) == inputs.LAYOUTS[i % 4]
        assert (
            len({frozenset(n for n, rel in h.keys if rel == h.keys[j][1]) for j in slots.values()})
            == 3
        )
        assert len(set(labels)) == 2 and not set(labels).intersection(h.labels)
        assert not {inputs.WORDS[j] for j in labels}.intersection(inputs.ALIASES)


def test_native_forced_ties_and_row_specific_candidates():
    x = torch.zeros(16, 11)
    x[0, 7] = x[8, 2] = 4
    x[2, 9] = 3
    d = ex.scores(x, np.array([[7, 3], [2, 6]]))
    assert d["gold"].tolist() == [[7, 7, 3, 3, 7, 3, 7, 3], [2, 2, 6, 6, 2, 6, 2, 6]]
    assert d["top"][0, 2] == 9
    assert d["forced"].tolist() == [[7] + [3] * 7, [2] * 8]
    assert d["margin"][0, 0] == 4 and d["margin"][1, 0] == 4
    x[5, 6] = float("nan")
    with pytest.raises(ValueError, match="logit"):
        ex.scores(x, TOKENS[:2])


def test_edges_and_layouts():
    s = metrics.summarize(perfect(), START, TOKENS)
    assert s["passed"] and s["full"] == s["forced"]
    assert len(s["by_layout"]) == 16
    assert all(v["full"]["strict"] == 8 for v in s["by_layout"].values())
    for name, total, change in [
        ("selected", 512, 512),
        ("unused", 512, 0),
        ("selector_different", 256, 256),
        ("selector_equal", 256, 0),
    ]:
        assert s["full"]["edges"][name] == {
            "changed": change,
            "unchanged": total - change,
            "both_correct": total,
            "total": total,
        }
    row = perfect()
    row["top"][:] = 1
    s = metrics.summarize(row, START, TOKENS)
    assert s["other"] == 1024 and s["forced"]["hits"] == 1024
    assert s["full"]["edges"]["unused"]["unchanged"] == 512
    assert s["full"]["edges"]["unused"]["both_correct"] == 0
    assert not s["passed"]


def test_gate_boundaries_and_integrity():
    row = perfect()

    def summary():
        return metrics.summarize(row, START, TOKENS)

    row["top"][:51, [0, 5]] = 0
    assert summary()["passed"] and summary()["full"]["strict"] == 77
    row["top"][51, 0] = 0
    assert not summary()["gates"]["full"] and not summary()["gates"]["strict"]
    for field, cols in (("red", [0, 1]), ("blue", [6, 7]), ("different", [1, 6])):
        row = perfect()
        row["top"][:38, cols] = 0
        assert summary()["passed"] and summary()["full"][field] == 436
        row["top"][38, cols[0]] = 0
        assert not summary()["gates"][field]
    for key in ("index", "gold", "margin", "forced", "tokens"):
        row = perfect()
        row[key].flat[0] += 1
        with pytest.raises(ValueError, match="drift"):
            summary()


@pytest.mark.parametrize("outcome", ["screen_miss", "validation_miss", "conditional_pass"])
def test_locked_screen(monkeypatch, tmp_path, outcome):
    model, *_ = setup_tiny()
    state = ex.fingerprint(model, {}, {})[1]
    for name in ("manifest", "plan"):
        (tmp_path / (name + ".json")).write_text("{}")

    def group(i, n):
        return [{"index": j, "tokens": [7, 3]} for j in range(i, i + n)]

    manifest = {
        "width": 85,
        "preflight": group(0, 16),
        "screen": group(START, 128),
        "validation": group(START + 128, 128),
    }
    order = []

    def evaluate(model, batch, width):
        i = batch[0]["index"]
        order.append(i)
        assert len(batch) == 16 and width == 85
        second = i >= START + 128
        if second:
            receipt = json.loads((tmp_path / "selection.json").read_text())
            assert receipt["screen"]["passed"] and len(receipt["files"]) == 8
            assert all(sha(tmp_path / k) == v for k, v in receipt["files"].items())
        d = perfect(i)
        if outcome == "screen_miss" or (second and outcome == "validation_miss"):
            d["top"][:] = 0
        return {k: v[:16] for k, v in d.items()}

    monkeypatch.setattr(ex, "evaluate", evaluate)
    log = Progress(tmp_path)
    r = ex.run(model, manifest, tmp_path, log, time.monotonic() + 600, state)
    assert r["decision"] == "stop_for_review" and r["interpretation"] == outcome
    assert r["passed"] == (outcome == "conditional_pass")
    end = START + (128 if outcome == "screen_miss" else 256)
    assert order == [0, 0] + list(range(START, end, 16))
    assert (r["validation"] is None) == (outcome == "screen_miss")
    assert len(list(tmp_path.glob("*.npz"))) == len(order) - 2
    assert all(sha(tmp_path / k) == v for k, v in r["files"].items())
    json.dumps(r, allow_nan=False)


def test_reject_wrong_validation_and_outputs(tmp_path):
    with pytest.raises(ValueError, match="outside inputs"):
        execute(Namespace(format_run=tmp_path, out=tmp_path / "child"))
    manifest = {"screen": [{"tokens": [7, 3]}] * 128}
    with pytest.raises(ValueError, match="boundary"):
        metrics.recount(perfect(), None, manifest)
    miss = perfect()
    miss["top"][:] = 0
    with pytest.raises(ValueError, match="boundary"):
        metrics.recount(miss, perfect(START + 128), manifest)
    assert ex.budget(10, 137.5)["admitted"] and not ex.budget(10, 137.49)["admitted"]


def test_seal_drift_stops_before_validation(tmp_path, monkeypatch):
    model, *_ = setup_tiny()
    state = ex.fingerprint(model, {}, {})[1]
    for name in ("manifest", "plan"):
        (tmp_path / (name + ".json")).write_text("{}")
    log = Progress(tmp_path)
    event = log.event

    def changed(phase, action, **fields):
        event(phase, action, **fields)
        if phase == "selection":
            (tmp_path / "screen-0.npz").write_bytes(b"changed")

    monkeypatch.setattr(log, "event", changed)

    def evaluate(model, batch, width):
        i = batch[0]["index"]
        return {k: v[:16] for k, v in perfect(i).items()}

    monkeypatch.setattr(ex, "evaluate", evaluate)
    manifest = {
        "width": 85,
        "preflight": [{"index": 0}] * 16,
        "screen": [{"index": i, "tokens": [7, 3]} for i in range(START, START + 128)],
    }
    with pytest.raises(ValueError, match="artifacts changed"):
        ex.run(model, manifest, tmp_path, log, time.monotonic() + 600, state)
    assert not list(tmp_path.glob("validation*"))


@torch.no_grad()
def test_forward_matches_stock_last_real_token_and_ignores_candidates():
    model, *_ = setup_tiny()
    group = [
        {
            "index": i,
            "start": 700 + i,
            "tokens": [2 + i, 25 + i],
            "ids": [(1, 2, j + 3) + (4,) * (i % 2) for j in range(8)],
        }
        for i in range(16)
    ]
    output = ex.evaluate(model, group, 5)
    for half in (0, 8):
        rows = group[half : half + 8]
        seq = [s for t in rows for s in t["ids"]]
        ids = torch.tensor([s + (0,) * (5 - len(s)) for s in seq])
        pos = torch.tensor([t["start"] for t in rows for _ in range(8)])[:, None] + torch.arange(5)
        h = model.model(ids, position_ids=pos, use_cache=False).last_hidden_state
        logits = model.lm_head(h[torch.arange(64), [len(s) - 1 for s in seq]])
        expected = logits.argmax(-1).reshape(8, 8).numpy()
        np.testing.assert_array_equal(output["top"][half : half + 8], expected)
    for t in group:
        t["tokens"] = [41, 42]
    np.testing.assert_array_equal(output["top"], ex.evaluate(model, group, 5)["top"])
