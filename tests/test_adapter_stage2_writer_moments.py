"""Frozen transfer tests using synthetic train cases only."""

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from test_adapter_stage2_independent_writer import TOKENS, harness, synthetic

from slrn.adapter.stage2_single_fact.inference import bits
from slrn.adapter.stage2_writer_moments import audit, inference, metrics, moments


def test_known_moments_and_independent_rows():
    x = torch.arange(-32, 32, dtype=torch.float32).reshape(2, 16, 2)
    shift = torch.tensor([2.0, -3.0])
    y = 2 * x + shift
    raw = bits(x.bfloat16())
    identity = moments.statistics(raw, raw)
    stats = moments.statistics(bits(y.bfloat16()), raw)
    for k in "MS":
        assert torch.equal(moments.transform(raw, identity, k), x.bfloat16())
    assert torch.equal(moments.transform(raw, stats, "S"), y.bfloat16())
    assert torch.equal(moments.transform(raw, stats, "M"), (x + x.mean((0, 1)) + shift).bfloat16())
    changed = raw.copy()
    changed[0, 0] = raw[1, 2]
    for k in "MS":
        diff = moments.transform(changed, stats, k) != moments.transform(raw, stats, k)
        assert diff.any(-1).nonzero().tolist() == [[0, 0]]
    with pytest.raises(ValueError, match="invalid calibration"):
        moments.statistics(raw, np.zeros_like(raw))
    with pytest.raises(ValueError, match="invalid constants"):
        moments.transform(raw, {**stats, "sd_I": np.full(2, np.nan)}, "S")


def test_calibration_and_binding():
    group, meta = synthetic()
    model, head, probes, readers = harness()
    minimal = [
        {
            k: x[k]
            for k in (
                "short",
                "long",
                "slots16",
                "slots64",
                "header",
                "independent",
                "index",
                "stem_lengths",
            )
        }
        for x in meta
    ]
    row = inference.calibration_batch(model, head, probes["COMMON"]["v_mean"], minimal)
    audit.validate_calibration(row, minimal)
    assert "query" not in row and "selected" not in row and "y" not in row
    stats = moments.statistics(row["A/bank"], row["I/bank"])
    saved = inference.evaluate(
        model, head, probes, readers, group, torch.tensor(TOKENS), meta, stats
    )
    audit.validate(saved, meta, stats)
    for k in ("M/bank", "S/bank", "S/signal", "M/L/input", "S/KV/prefix", "selected"):
        bad = saved[k].copy()
        bad.flat[0] += 1
        with pytest.raises(ValueError):
            audit.validate({**saved, k: bad}, meta, stats)
    wrong = saved["selected"].copy()
    wrong[0, 0] = (saved["target"][0, 0] + 1) % 16
    report = metrics.recount({**saved, "selected": wrong}, draws=100)
    for arm in inference.SITES:
        assert report["interpretation"][arm]["status"] == "withheld_wrong_slot"
        assert len(report["paired"][arm]) == 8
        assert len(report["results"]["all"][arm]["switches"]) == 10


def test_majority_recovery_and_intervals():
    n = 256
    rng = np.random.default_rng(42)
    fields = {k: 100.0 * rng.integers(0, 2, (n, 8)) for k in "ADIMS"}
    series = metrics.effects(fields)
    q = np.tile([3, 3, 2, 2, 0, 0, 1, 1], (n, 1))
    w = metrics.weights(n, 1001)
    idx = np.random.default_rng(117).integers(0, n, (1001, n), dtype=np.int32)
    pairs = {k: metrics.contrasts(series[k], q, w) for k in metrics.FAMILY}
    x = 2 * fields["S"] - fields["A"] - fields["I"]
    diff = x[:, :2].mean(1) - x[:, 4:6].mean(1)
    bounds = np.quantile(diff[idx].mean(1), [0.05 / 192, 1 - 0.05 / 192])
    assert np.array_equal(bounds, pairs["2S-A-I"]["late_minus_early"]["adjusted"])
    for k in ("2S-A-I", "A-I", "S-I"):
        pairs[k]["overall"]["adjusted"] = [1, 3]
    assert metrics.decide(pairs, True)["majority_recovery"]["S"]["overall"]
    for k in ("2S-A-I", "A-I", "S-I"):
        pairs[k]["overall"]["adjusted"] = [0, 3]
        assert not metrics.decide(pairs, True)["majority_recovery"]["S"]["overall"]
        pairs[k]["overall"]["adjusted"] = [1, 3]
