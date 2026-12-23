"""Small CPU checks for the weighted readout, admission and seal recovery."""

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
from slrn.adapter.stage2_weighted_readout import (
    audit,
    fit,
    inference,
    metrics,
    runner,
)


@pytest.mark.parametrize(("source", "units"), [("P", 1), ("W", 2)])
def test_gradient_and_first_adamw_step(source, units):
    args, readers, batch, _ = fixture()
    model = args[0]
    paired, _ = fit.warm_start(model, readers["L"], "L", batch)
    reference = deepcopy(paired)
    opt = fit.optimizer(paired)
    baseline = torch.optim.AdamW([reference.weight], lr=0.001, weight_decay=0.01)
    parts = fit.backward(model, paired, batch, source)
    assert list(parts) == ["A", "I"] and torch.equal(paired.weight, reference.weight)
    assert [c["coefficient"] for c in parts.values()] == [units / (units + 1), 1 / (units + 1)]
    losses = []
    for v in "AI":
        logits, _ = fit.read(model, batch.paths["L"], "L", reference, batch.signals[v])
        losses.append(torch.nn.functional.cross_entropy(logits, batch.gold.flatten()))
    loss = (units * losses[0] + losses[1]) / (units + 1)
    loss.backward()
    assert sum(c["loss"] * c["coefficient"] for c in parts.values()) == pytest.approx(loss.item())
    torch.testing.assert_close(paired.weight.grad, reference.weight.grad, rtol=1e-5, atol=1e-7)
    opt.step()
    baseline.step()
    torch.testing.assert_close(paired.weight, reference.weight, rtol=1e-5, atol=1e-7)
    for k in ("step", "exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(opt.state[paired.weight][k], baseline.state[reference.weight][k])


def test_exposure_and_step_bindings(tmp_path):
    args, readers, b, row = fixture()
    bindings = {}
    signals = {
        k: np.tile(row[k], (16,) + (1,) * (row[k].ndim - 1)) for k in ("A/signal", "I/signal", "y")
    }
    arms = {}
    for v in "AIPW":
        bridge, info = fit.optimize(
            args[0],
            readers["L"],
            v,
            [b] * 16,
            tmp_path,
            monotonic() + 120,
        )
        assert info["steps"] == 64 and info["labels"] == (16384 if v in ("P", "W") else 8192)
        arms["L/" + v] = bridge

        bindings[v] = audit.verify_steps(tmp_path, "L-" + v, signals)
    assert len(bindings["W"]) == 128 and bindings["W"] == bindings["P"]
    path = tmp_path / "L-W.jsonl"
    original = path.read_text().splitlines()
    for key, bad in (("signal_sha256", "bad"), ("labels", 64), ("coefficient", 0.5)):
        first = json.loads(original[0])
        first["components"]["I"][key] = bad
        path.write_text("\n".join([json.dumps(first), *original[1:]]))
        with pytest.raises(ValueError, match="step binding"):
            audit.verify_steps(tmp_path, "L-W", signals)
    first = json.loads(original[0])
    first["loss"] += 1
    path.write_text("\n".join([json.dumps(first), *original[1:]]))
    with pytest.raises(ValueError, match="weighted loss"):
        audit.verify_steps(tmp_path, "L-W", signals)
    inference.evaluate(args[0], b, arms, args[4], row)
    pins = {k: fit.weight_pin(w) for k, w in arms.items()}
    audit.check_scores(row, args[-1], pins)
    for k in ["L/W/A/weight", "L/P/I/prefix", "L/A/I/input", "L/W/I/top", "target", "selected"]:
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
    ids = np.random.default_rng(146).integers(0, n, (2500, n), dtype=np.int32)
    for v in "AI":
        diff = 100.0 * (a[f"L/W/{v}/top"] == y) - 100.0 * (a[f"L/{v}/{v}/top"] == y)
        sample = diff.mean(axis=1)[ids].mean(1)
        assert d["retention"]["gates"][v]["lower"] == pytest.approx(np.quantile(sample, 0.05 / 3))
        sizes = (t == 0).sum(1)[ids].sum(1)
        hits = (diff * (t == 0)).sum(1)[ids].sum(1)
        valid = sizes > 0
        item = rows["slot0"]["estimates"]["hit/W-" + v]
        assert item["undefined"] == (~valid).sum() > 0
        np.testing.assert_allclose(
            item["ci95"], np.quantile(hits[valid] / sizes[valid], [0.025, 0.975])
        )
    assert rows["identical"]["estimates"]["both/P"]["mean"] is None
    both = (a["L/P/A/top"] == y) & (a["L/P/I/top"] == y)
    assert rows["all"]["paired"]["P"]["both"] == both.sum()

    nz = t > 0
    sizes = nz.sum(1)[ids].sum(1)
    assert rows["nonzero"]["total"] == nz.sum()
    for c, ref, key in [("W", "A", "W-A"), ("W", "P", "W-P/A"), ("P", "A", "P-A")]:
        delta = a[f"L/{c}/A/ce"] - a[f"L/{ref}/A/ce"]
        gap = 100.0 * (a[f"L/{c}/A/top"] == y) - 100.0 * (a[f"L/{ref}/A/top"] == y)
        for label, values_ in [("nll", delta), ("hit", gap)]:
            sample = (values_ * nz).sum(1)[ids].sum(1) / sizes
            est = rows["nonzero"]["estimates"][label + "/" + key]
            assert est["mean"] == pytest.approx(values_[nz].mean())
            np.testing.assert_allclose(est["ci95"], np.quantile(sample, [0.025, 0.975]))

    def correct(source, metric):
        return a[f"L/{source}/{metric}/top"] == y

    def values(source, k):
        if k == "both":
            return correct(source, "A") & correct(source, "I")
        hit = correct(source, k[-1])
        return hit[:, 6:] if k == "late_A" else hit

    for k in ("A", "I", "late_A", "both"):
        sample = (values("W", k) * 100.0 - values("P", k) * 100.0).mean(1)[ids].mean(1)
        np.testing.assert_allclose(
            d["retention"]["direct"][k]["adjusted"], np.quantile(sample, [0.05 / 8, 1 - 0.05 / 8])
        )
    assert metrics.recount(a, False, 100)["retention"]["status"] == "inconclusive"
    a["selected"][0, 0] += 1
    assert metrics.recount(a, True, 100)["retention"]["status"] == "inconclusive"
    for v in "AI":
        rows["all"]["estimates"]["hit/W-" + v]["lower"] = -2.9
    rows["quarter4"]["estimates"]["hit/W-A"]["lower"] = -5.0
    rows["all"]["estimates"]["hit/W-P/A"]["adjusted"] = [1.0, 2.0]
    rows["all"]["estimates"]["hit/W-P/I"]["adjusted"] = [-3.0, -1.0]
    rows["all"]["estimates"]["both/W-P"]["adjusted"] = [0.0, 1.0]
    outcome = metrics.decision(rows, True)
    assert outcome["overall_retained"] and not outcome["retained_with_late"]
    assert all(r["call"] == "descriptive" for r in outcome["direct"].values())
    rows["quarter4"]["estimates"]["hit/W-A"]["lower"] = -4.9
    direct = metrics.decision(rows, True)["direct"]
    assert [direct[k]["call"] for k in ("A", "I", "both")] == ["gain", "loss", "unresolved"]
    rows["all"]["estimates"]["hit/W-I"]["lower"] = -3.0
    assert not metrics.decision(rows, True)["overall_retained"]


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
