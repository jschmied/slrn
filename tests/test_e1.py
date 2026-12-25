"""E1a CPU contracts. No accelerator, external fixtures or training screen."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from data.dihedral import multiply
from data.e1 import cap, generate, interpret, panels, permutation_table, public
from slrn.e1 import ARMS, CORES, Trace, build, decision, delta_pair, objective, rotate
from slrn.e1_eval import costs, evaluate, scores, tensors
from slrn.e1_run import learn, monitor_trend


@pytest.fixture(autouse=True, scope="module")
def cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1101)
        yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize(("law", "n"), [("D4", 4), ("S3", 3)])
def test_oracle_and_panels(law, n):
    x = np.arange(2 * n)
    table = permutation_table(n)
    np.testing.assert_array_equal(table, multiply(x[:, None], x, n))
    assert (table != table.T).any()
    assert len(set(panels())) == 36
    for k, t, kind, novel in panels():
        b = generate(31, law, 16, k, t, kind, novel)
        assert np.all((b.ids >= 512) == novel)
        assert np.all(np.diff(np.sort(b.ids), axis=1) > 0)
        assert (b.lengths == t).all() and (b.route[:, t:] == -1).all()
        assert t < cap(k)
        assert all(len(set(row[:t])) == t - (kind == "cycle") for row in b.route)
        if kind == "cycle":
            np.testing.assert_array_equal(b.route[:, 0], b.route[:, 2])
            assert (b.route[:, 1] != b.route[:, 3]).all()
        if kind == "fork":
            assert (b.answer[:8] != b.answer[8:]).all()
            assert np.all((b.fields[:8] != b.fields[8:]).sum((1, 2)) == 2)
            np.testing.assert_array_equal(b.route[:8, :2], b.route[8:, :2])
    b = generate(44, law, 4, 8)
    broken = b.fields.copy()
    broken[:, :, 3] = 0
    with pytest.raises(ValueError, match="did not halt"):
        interpret(broken, b.start, law)


def test_branch_holdout_and_public_boundary():
    for split in ("ordinary", "pattern"):
        b = generate(8, "D4", 256, 16, 8, split)
        op = b.fields[np.arange(256)[:, None], b.route[:, :4], 0]
        bits = np.bitwise_xor.accumulate(op % 2, axis=1)
        assert ((bits == (0, 1, 0, 1)).all(1) == (split == "pattern")).all()
        other = generate(8, "D4", 256, 16, 8, split, True)
        np.testing.assert_array_equal(b.ids + 512, other.ids)
        np.testing.assert_array_equal(b.fields, other.fields)
        mock = replace(b, route=None, lengths=None, answer=None)
        for actual, expected in zip(public(mock), public(b), strict=True):
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("d", [3, 4])
def test_givens(d):
    x = torch.eye(d, dtype=torch.double).repeat(1, 12 // d)
    theta = torch.randn(1, 6 * (d - 1), dtype=torch.double).expand(d, -1)
    y = rotate(x, theta, d).reshape(d, -1, d).transpose(0, 1)
    torch.testing.assert_close(y.transpose(1, 2) @ y, torch.eye(d, dtype=x.dtype).expand_as(y))
    torch.testing.assert_close(torch.linalg.det(y), torch.ones(len(y), dtype=x.dtype))


def test_delta_against_affine():
    h = torch.randn(2, 12, dtype=torch.double)
    raw = torch.randn(2, 40, dtype=h.dtype)
    x = h.reshape(2, 4, 3, 1)
    for step in raw.reshape(2, 2, 4, 5).unbind(1):
        key = torch.nn.functional.normalize(step[..., :3], dim=-1).unsqueeze(-1)
        u = key * (2 * step[..., None, 4:].sigmoid())
        x = (torch.eye(3) - u @ key.transpose(-1, -2)) @ x + u * step[..., None, 3:4]
    torch.testing.assert_close(delta_pair(h, raw), x.flatten(1))


@pytest.mark.parametrize("arm", ARMS)
def test_answer_only_training_and_invariance(arm):
    batch = generate(91, "D4", 4, 8, 3, "fork")
    model = build(arm, 8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    row = learn(model, optimizer, replace(batch, lengths=None, route=None), "cpu")
    assert row["grad"] > 0 and np.isfinite(row["loss"])
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if arm in CORES:
        assert model.pointer.weight.grad.abs().sum() > 0
    if arm != "Transformer":
        assert model.stop.weight.grad.abs().sum() > 0
    stats, arrays = evaluate(arm, model, batch, "cpu", paired=True)
    assert ("joint" in stats) == (arm != "Transformer")
    assert ("key_logits" in arrays) == (arm in CORES)
    assert stats["both_correct"] <= stats["accuracy"]
    x, q = tensors(batch, "cpu")
    with torch.no_grad():
        other = model(x.flip(1), q)
        torch.testing.assert_close(
            other.logits, torch.from_numpy(arrays["logits"]), atol=2e-5, rtol=2e-5
        )


def test_halting_route_denominators_and_ties():
    b = generate(92, "D4", 2, 8, 3)
    x, _ = tensors(b, "cpu")
    hazard = torch.full((2, cap(8)), -2.0)
    hazard[0, 0] = 0
    logits = torch.zeros(2, cap(8), 8)
    reads = torch.nn.functional.one_hot(torch.from_numpy(b.route).clamp_min(0), 8).float()
    tr = Trace(logits, hazard, reads)
    _, when, miss = decision(tr)
    assert when.tolist() == [1, 10] and miss.tolist() == [False, True]
    s = scores(tr, b, "Loop", x, tr)
    assert s["cap_miss"] == 0.5 and s["accuracy"] == 0 and s["exact_stop"] == 0
    assert s["route_by_step"] == [1.0, 0.5, 0.5] and s["route"] == pytest.approx(4 / 6)
    assert s["indexed_time"] == 0 and s["route_all"] == 0.5
    flat = Trace(logits[:, :2], torch.zeros(2, 2), None)
    assert objective(flat, torch.tensor([0, 1])).item() == pytest.approx(np.log(8) + 0.0015)


@pytest.mark.parametrize("law", ["D4", "S3"])
def test_match(law):
    census = costs(law)
    assert set(census) == set(ARMS)
    for entry in census.values():
        assert entry["within_budget"] and 95000 < entry["parameters"] < 105000
        for k, r in entry["shapes"].items():
            assert r["forward"] > 1000000
            if int(k) <= 16:
                assert r["train"] > 2 * r["forward"]


@pytest.mark.parametrize(
    ("hits", "expected"),
    [
        ((200, 201, 205), True),
        ((200, 202, 206), False),
        ((206, 202, 200), False),
        ((200, 209, 200), False),
        ((200, 208, 200), True),
    ],
)
def test_monitor_trend(tmp_path, hits, expected):
    progress = tmp_path / "progress.jsonl"
    rows = []
    for i, count in enumerate((0, *hits)):
        rows.append({"phase": "monitor", "examples": (i + 7) * 5760, "accuracy": count / 288})
        rows.append({"phase": "fit", "loss": 1.0})
    rows.append({"phase": "test", "accuracy": 1.0})
    progress.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = monitor_trend(progress)
    assert result["plateau"] is expected
    assert result["id_slope_pp_per_check"] == pytest.approx(50 * (hits[-1] - hits[0]) / 288)
    assert result["id_span_pp"] == pytest.approx(100 * (max(hits) - min(hits)) / 288)


def test_incomplete_or_irregular_monitor(tmp_path):
    progress = tmp_path / "progress.jsonl"
    rows = [{"phase": "monitor", "examples": x, "accuracy": 0.5} for x in (0, 864, 5760)]
    progress.write_text("".join(json.dumps(row) + "\n" for row in rows[:2]))
    assert all(v is None for v in monitor_trend(progress).values())
    with progress.open("a") as stream:
        print(json.dumps(rows[-1]), file=stream)
    with pytest.raises(ValueError, match="equally spaced"):
        monitor_trend(progress)
