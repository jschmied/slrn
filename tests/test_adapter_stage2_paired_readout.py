"""Small CPU checks for the paired readout, admission and seal recovery."""

import json
from copy import deepcopy
from time import monotonic

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from test_adapter_stage2_readout_fit import fixture

from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_joint_readout import seals
from slrn.adapter.stage2_paired_readout import (
    audit,
    budget,
    fit,
    inference,
    inputs,
    metrics,
    runner,
)


def test_paired_gradient_is_one_mean():
    args, readers, batch, _ = fixture()
    model = args[0]
    paired, _ = fit.warm_start(model, readers["L"], "L", batch)
    reference = deepcopy(paired)
    masks = torch.from_numpy(inputs.assignment(args[-1] * 16))
    parts = fit.backward(model, paired, batch, "P", masks, 0)
    assert list(parts) == ["A", "I"] and torch.equal(paired.weight, reference.weight)
    logits = torch.cat(
        [fit.read(model, batch.paths["L"], "L", reference, batch.signals[v])[0] for v in "AI"]
    )
    loss = torch.nn.functional.cross_entropy(logits, batch.gold.flatten().repeat(2))
    loss.backward()
    assert sum(c["loss"] for c in parts.values()) / 2 == pytest.approx(loss.item())
    torch.testing.assert_close(paired.weight.grad, reference.weight.grad, rtol=1e-4, atol=2e-6)


def test_mask_and_step_bindings(tmp_path):
    args, readers, b, row = fixture()
    rows = args[-1] * 16
    masks = inputs.assignment(rows)
    assert (masks.sum((1, 2)) == 64).all()
    np.testing.assert_array_equal(masks[:16], ~masks[16:32])
    np.testing.assert_array_equal(masks[:32], masks[32:])
    targets = np.array([r["target"] for r in rows]).reshape(16, 16, 8)
    for q in range(4):
        assert ((masks[:16] & (targets // 4 == q)).sum(2) == 1).all()
    signals = {
        k: np.tile(row[k], (16,) + (1,) * (row[k].ndim - 1)) for k in ("A/signal", "I/signal", "y")
    }
    arms = {}
    for v in "AIJP":
        bridge, info = fit.optimize(
            args[0],
            readers["L"],
            v,
            [b] * 16,
            torch.from_numpy(masks),
            tmp_path,
            monotonic() + 120,
        )
        assert info["steps"] == 64 and info["labels"] == (16384 if v == "P" else 8192)
        arms["L/" + v] = bridge
        audit.verify_steps(tmp_path, "L-" + v, signals, masks)
    with pytest.raises(ValueError, match="step binding"):
        audit.verify_steps(tmp_path, "L-J", signals, ~masks)
    path = tmp_path / "L-P.jsonl"
    lines = path.read_text().splitlines()
    first = json.loads(lines[0])
    first["components"]["I"]["signal_sha256"] = "bad"
    lines[0] = json.dumps(first)
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="step binding"):
        audit.verify_steps(tmp_path, "L-P", signals, masks)
    inference.evaluate(args[0], b, arms, args[4], row)
    pins = {k: fit.weight_pin(w) for k, w in arms.items()}
    audit.check_scores(row, args[-1], pins)
    for k in ["L/P/A/weight", "L/J/I/prefix", "L/A/I/input", "L/P/I/top", "target", "selected"]:
        altered = row[k].copy()
        altered.flat[0] += 1
        with pytest.raises(ValueError):
            audit.check_scores({**row, k: altered}, args[-1], pins)


def test_paired_decision_and_ratio_recount():
    n = 28
    rng = np.random.default_rng(42)
    t = np.tile(np.arange(0, 16, 2), (n, 1))
    t[2:, 0] = 1
    y = rng.integers(10, size=t.shape)
    a = {
        "y": y,
        "target": t,
        "selected": t.copy(),
        "A/signal": np.zeros((n, 8, 2)),
        "I/signal": np.ones((n, 8, 2)),
    }
    for c in inference.CELLS:
        a[f"L/{c}/top"] = y + rng.integers(2, size=y.shape)
        a[f"L/{c}/ce"] = rng.random(y.shape)
        a[f"L/{c}/relative"] = np.ones_like(y)
    d = metrics.recount(a, True, 2500)
    rows = d["results"]["L"]
    ids = np.random.default_rng(142).integers(0, n, (2500, n), dtype=np.int32)
    for v in "AI":
        diff = 100.0 * (a[f"L/P/{v}/top"] == y) - 100.0 * (a[f"L/{v}/{v}/top"] == y)
        sample = diff.mean(axis=1)[ids].mean(1)
        assert d["retention"]["gates"][v]["lower"] == pytest.approx(np.quantile(sample, 0.05 / 3))
        sizes = (t == 0).sum(1)[ids].sum(1)
        hits = (diff * (t == 0)).sum(1)[ids].sum(1)
        valid = sizes > 0
        item = rows["slot0"]["estimates"]["hit/P-" + v]
        assert item["undefined"] == (~valid).sum() > 0
        np.testing.assert_allclose(
            item["ci95"], np.quantile(hits[valid] / sizes[valid], [0.025, 0.975])
        )
    assert rows["identical"]["estimates"]["both/J"]["mean"] is None
    both = (a["L/J/A/top"] == y) & (a["L/J/I/top"] == y)
    assert rows["all"]["paired"]["J"]["both"] == both.sum()

    def correct(source, metric):
        return a[f"L/{source}/{metric}/top"] == y

    def values(source, k):
        if k == "both":
            return correct(source, "A") & correct(source, "I")
        hit = correct(source, k[-1])
        return hit[:, 6:] if k == "late_A" else hit

    for k in ("A", "I", "late_A", "both"):
        sample = (values("P", k) * 100.0 - values("J", k) * 100.0).mean(1)[ids].mean(1)
        np.testing.assert_allclose(
            d["retention"]["direct"][k]["adjusted"], np.quantile(sample, [0.05 / 8, 1 - 0.05 / 8])
        )
    assert metrics.recount(a, False, 100)["retention"]["status"] == "inconclusive"
    a["selected"][0, 0] += 1
    assert metrics.recount(a, True, 100)["retention"]["status"] == "inconclusive"
    for v in "AI":
        rows["all"]["estimates"]["hit/P-" + v]["lower"] = -2.9
    rows["quarter4"]["estimates"]["hit/P-A"]["lower"] = -5.0
    rows["all"]["estimates"]["hit/P-J/A"]["adjusted"] = [1.0, 2.0]
    rows["all"]["estimates"]["hit/P-J/I"]["adjusted"] = [-3.0, -1.0]
    rows["all"]["estimates"]["both/P-J"]["adjusted"] = [0.0, 1.0]
    outcome = metrics.decision(rows, True)
    assert outcome["overall_retained"] and not outcome["retained_with_late"]
    assert all(r["call"] == "descriptive" for r in outcome["direct"].values())
    rows["quarter4"]["estimates"]["hit/P-A"]["lower"] = -4.9
    direct = metrics.decision(rows, True)["direct"]
    assert [direct[k]["call"] for k in ("A", "I", "both")] == ["gain", "loss", "unresolved"]
    rows["all"]["estimates"]["hit/P-I"]["lower"] = -3.0
    assert not metrics.decision(rows, True)["overall_retained"]


def test_reserves():
    for phase, times, limit in (
        ("train", [5], 467),
        ("fit", [], 392),
        ("fit", [3] * 4, 332),
        ("dev", [8], 366.25),
    ):
        assert budget.primary(phase, times, limit)["admitted"]
        assert not budget.primary(phase, times, limit - 0.01)["admitted"]


def test_recover_valid_l_even_if_packaging_fails(tmp_path):
    log = Progress(tmp_path)
    deadline = monotonic() + 600
    path = tmp_path / "proof"
    path.write_bytes(b"abc")
    report = {
        "retention": {"status": "review", "overall_retained": False},
        "files": {"proof": sha(path)},
    }
    pin = seals.seal_primary(tmp_path, report, log, deadline)
    with log.path.open("a") as f:
        f.write('{"phase":"packaging')
    info = runner.interruption(tmp_path, deadline, -9, TimeoutError())
    assert (
        info["L_seal_sha256"] == pin
        and info["retention"] == report["retention"]
        and info["packaging"] == "interrupted"
    )
    with pytest.raises(ValueError):
        seals.recover(tmp_path, deadline - 1)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        seals.recover(tmp_path, deadline)


def test_no_valid_seal_is_inconclusive(tmp_path):
    info = runner.interruption(tmp_path, monotonic() + 600, 1, RuntimeError())
    assert info["retention"]["status"] == "inconclusive"
    assert json.loads((tmp_path / "interrupted.json").read_text()) == info
