"""Small random CPU fixtures only. No evaluation panel is loaded here."""

import json
from time import monotonic

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from test_adapter_stage2_independent_writer import TOKENS, harness, synthetic

from slrn.adapter.stage2_readout_fit import audit, experiment, fit, inference, inputs, metrics


def fixture():
    group, meta = synthetic()
    for c, x in zip(group, meta, strict=True):
        x.update(target=x["16"]["target"], keys=c.case.history.keys)
    model, head, probes, readers = harness()
    args = (model, head, probes, group, torch.tensor(TOKENS), meta)
    b, row = inference.cache(*args)
    return args, readers, b, row


def test_separated_train_and_crossed_inputs():
    args, readers, b, row = fixture()
    meta = args[-1]
    with pytest.raises(ValueError, match="overlap"):
        inputs.split_audit(meta, meta)
    audit.validate(row, meta)
    stats = audit.means(row)
    baseline = audit.shift(row["I/bank"], stats)
    change = row["I/bank"].copy()
    change[0, 1] = change[1, 2]
    edited = audit.shift(change, stats)
    assert (baseline != edited).any(-1).nonzero().tolist() == [[0, 1]]
    b, dev = inference.cache(*args, stats)
    bridges = {f"{k}/{j}": v for k, v in readers.items() for j in "FAI"}
    pins = {k: fit.weight_pin(v) for k, v in bridges.items()}
    checks = inference.controls(*args[:3], b, dev, bridges)
    assert len(checks) == 11
    inference.evaluate(args[0], b, bridges, args[4], dev)
    audit.validate(dev, meta, stats, pins)
    audit.verify_cache(b, dev)
    for k in (
        "M/bank",
        "selected",
        "I/signal",
        "KV/A/I/prefix",
        "L/I/M/input",
        "H/F/M/weight",
        "H/A/I/margin",
        "L/F/I/top",
    ):
        bad = dev[k].copy()
        bad.flat[0] += 1
        with pytest.raises(ValueError):
            audit.validate({**dev, k: bad}, meta, stats, pins)
    result = metrics.recount(dev, False, draws=100)
    assert result["interpretation"]["L"]["status"] == "withheld_wrong_slot"
    assert result["paired"]["L"]["interaction"]["overall"]["mean"] == 0


def test_fits_start_from_frozen_reader(tmp_path):
    args, readers, b, row = fixture()
    for arm, source in fit.FITS:
        old = readers[arm].weight.clone()
        new, info = fit.optimize(
            args[0], readers[arm], arm, source, [b] * 16, tmp_path, monotonic() + 120
        )
        assert info["steps"] == 64 and info["labels"] == 8192
        assert info["initial"] == fit.weight_pin(readers[arm]) != info["final"]
        assert torch.equal(old, readers[arm].weight)
        assert not new.weight.requires_grad and new.weight.grad is None
        logs = list(map(json.loads, (tmp_path / f"{arm}-{source}.jsonl").read_text().splitlines()))
        assert [x["batch"] for x in logs] == list(range(16)) * 4
        assert all(x["gradient"] > 0 for x in logs)
        audit.verify_cache(b, row)
    assert all(x.grad is None for x in args[0].parameters())


def test_paired_contrasts_and_attribution():
    n = 16
    draws = 1500
    q = np.tile(np.repeat(np.arange(4), 2), (n, 1))
    rng = np.random.default_rng(42)
    cells = {k: rng.integers(2, size=q.shape) * 100.0 for k in inference.CELLS}
    effects = metrics.effects(cells)
    delta = cells["I/I"] - cells["A/I"] - cells["I/A"] + cells["A/A"]
    assert np.array_equal(effects["interaction"], delta)
    w = metrics.weights(n, draws)
    report = metrics.contrasts(delta, q, w)
    idx = np.random.default_rng(132).integers(0, n, (draws, n), dtype=np.int32)
    v = delta[:, -2:].mean(1) - delta[:, :2].mean(1)
    assert np.allclose(
        report["late_minus_early"]["adjusted"],
        np.quantile(v[idx].mean(1), [0.05 / 240, 1 - 0.05 / 240]),
    )
    paired = {k: {s: {"adjusted": [1, 2]} for s in metrics.SUBSETS} for k in metrics.FAMILY}
    paired["I/I-A/I"]["late"]["adjusted"] = [0, 3]
    paired["interaction"]["early"]["adjusted"] = [-4, -1]
    decision = metrics.decide(paired, True)
    assert decision["matched_advantage"] == {"overall": True, "early": True, "late": False}
    assert decision["input_specific_benefit"] == {"overall": True, "early": False, "late": False}
    assert metrics.decide(paired, False)["status"] == "withheld_wrong_slot"


def test_deadlines():
    for stage, times, limit in (("train", [12], 554), ("fit", [10], 359), ("dev", [10], 243.75)):
        assert experiment.reserve(stage, times, limit)["admitted"]
        assert not experiment.reserve(stage, times, limit - 0.01)["admitted"]
