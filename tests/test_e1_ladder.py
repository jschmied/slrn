"""E1a-2 CPU fixtures. Training labels are final answers only."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from data.e1 import WIDTH, generate, panels
from slrn.e1 import ARMS, CORES, HeldTrace, build, held_answer
from slrn.e1_compare import paired
from slrn.e1_eval import evaluate, tensors
from slrn.e1_ladder import COST, LONG, RAMP, SHORT, first_op, ladder, permutation, step_cost
from slrn.e1_run import learn, monitor, run


@pytest.fixture(autouse=True, scope="module")
def cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1102)
        yield
    torch.set_num_threads(previous)


def test_ladder_and_schedules():
    items = list(ladder())
    assert len(set(items)) == 52 and items[:36] == list(panels())
    for k in (8, 16, 32, 64):
        for novel in (False, True):
            for depth in (1, 2):
                assert (k, depth, "ordinary", novel) in items
    assert (RAMP, SHORT, LONG) == (150, 600, 12000)
    assert step_cost("anneal", 0) == 0
    assert 0 < step_cost("anneal", 75) < COST
    assert step_cost("anneal", 149) == step_cost("anneal", 599) == COST
    assert step_cost("reference", 0) == step_cost("long", 11999) == 0.001
    lengths = np.tile(np.arange(1, 9), 100)
    order = permutation(lengths, 4, np.random.default_rng(42))
    np.testing.assert_array_equal(np.sort(order), np.arange(800))
    assert [a.max() for a in np.split(lengths[order], [40, 80, 160])] == [1, 2, 4, 8]


@pytest.mark.parametrize("arm", ARMS)
def test_depth_diagnostics(arm):
    model = build(arm, 8)
    b = generate(39, "D4", 8, 8, 1)
    np.testing.assert_array_equal(first_op(b), b.answer)
    b = generate(39, "D4", 8, 8, 2)
    row, a = evaluate(arm, model, b, "cpu")
    assert row["first_op_accuracy"] == np.mean(first_op(b) == b.answer)
    if arm == "Transformer":
        assert row["first_step_stop"] is row["indexed_time"] is None
        x, q = tensors(b, "cpu")
        with torch.no_grad():
            direct = model(x[torch.arange(8)[:, None], torch.from_numpy(b.route[:, :2])], q)
            torch.testing.assert_close(torch.from_numpy(a["path_only_logits"]), direct.logits[:, 0])
    else:
        assert row["first_step_stop"] == np.mean(a["hazard"][:, 0] >= 0)
        assert row["indexed_time"] == np.mean(a["indexed_logits"][:, 1].argmax(1) == b.answer)
    metrics = monitor(model, "D4", 841101, 96, "cpu")
    assert len(metrics["by_depth"]) == 8
    for field in ("accuracy", "first_op_accuracy", "first_step_stop"):
        if metrics[field] is not None:
            agg = sum(z[field] * z["n"] for z in metrics["by_depth"].values())
            assert agg / 288 == pytest.approx(metrics[field])


@pytest.mark.parametrize("arm", [*CORES, "Loop"])
def test_hold_actual_read_and_frozen_head(arm):
    b = generate(72, "D4", 4, 8, 4)
    model = build(arm, 8)
    x, q = tensors(b, "cpu")
    h = model(x, q, hold=True)
    normal = model(x, q, inspect=True)
    weights = normal.reads
    if arm in CORES:
        weights = weights @ x[:, :, :WIDTH].transpose(1, 2)
    expected = weights @ x[:, :, -1:]
    torch.testing.assert_close(h.halt_read, expected.squeeze(-1))
    torch.testing.assert_close(h.logits, normal.logits)
    assert not h.halt_read.requires_grad
    with pytest.raises(ValueError, match="autonomous"):
        model(x, q, hold=True, forced=torch.from_numpy(b.route))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    before = [p.detach().clone() for p in model.stop.parameters()]
    blind = replace(b, route=None, lengths=None)
    row = learn(model, opt, blind, "cpu", hold=True)
    assert row["hold_misses"] == int((expected.squeeze(-1) < 0.5).all(1).sum())
    for p, v in zip(model.stop.parameters(), before, strict=True):
        assert p.grad is None and torch.equal(p, v) and p not in opt.state
    assert model.head.weight.grad.abs().sum() > 0
    learn(model, opt, blind, "cpu")
    assert model.stop.weight.grad.abs().sum() > 0


def test_hold_first_crossing_and_cap():
    logits = torch.randn(3, 3, 8, requires_grad=True)
    raw = torch.tensor([[0.5, 1.0, 1.0], [-0.4, 1.3, 1.0], [0.2, 0.3, 0.4]])
    chosen, t, miss = held_answer(HeldTrace(logits, raw))
    assert t.tolist() == [1, 2, 3] and miss.tolist() == [False, False, True]
    chosen.sum().backward()
    torch.testing.assert_close(logits.grad[:, :, 0], torch.eye(3))


@pytest.mark.parametrize("schedule", ["anneal", "hold"])
def test_fixed_control_has_no_stop_schedule(tmp_path, schedule):
    with pytest.raises(ValueError, match="no STOP"):
        run(tmp_path / "unused", "explore", "Transformer", "D4", 841301, "cpu", schedule)


def test_compare_pairs_and_rejects_mismatches(tmp_path):
    def make(schedule, source="same"):
        d = tmp_path / schedule
        d.mkdir()
        plan = {
            "law": "D4",
            "seed": 1,
            "arm": "Loop",
            "mode": "explore",
            "source": source,
            "schedule": schedule,
            "size": 4,
        }
        monitor = {
            "phase": "monitor",
            "accuracy": 0.2,
            "first_op_accuracy": 0.3,
            "first_step_stop": 0.8,
        }
        (d / "plan.json").write_text(json.dumps(plan))
        (d / "progress.jsonl").write_text(json.dumps(monitor))
        files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir()}
        files["start.pt"] = "start"
        panels = {
            j: {"k": k, "depth": t, "kind": kind, "novel": novel, "accuracy": 0.25}
            for j, (k, t, kind, novel) in enumerate(ladder())
        }
        report = {
            "panels": panels,
            "files": files,
            "schedule": schedule,
            "train_examples": 100,
            "train_flops": 123,
            "plateau": True,
            "id_slope_pp_per_check": 0,
            "first_id90_examples": None,
            "reference_600_data": "abc",
        }
        (d / "report.json").write_text(json.dumps(report))
        return d

    ref, treatment = make("reference"), make("anneal")
    rows = list(paired([treatment, ref]))
    assert [r["schedule"] for r in rows] == ["reference", "anneal"]
    assert rows[0]["d2_accuracy"] == 0.25
    with pytest.raises(ValueError, match="unmatched"):
        list(paired([ref, make("hold", "different")]))
    with pytest.raises(ValueError, match="duplicate"):
        list(paired([ref, ref]))
    with pytest.raises(ValueError, match="missing reference"):
        list(paired([treatment]))
    (ref / "progress.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="seal"):
        list(paired([ref]))
