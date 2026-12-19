"""Synthetic A-K traces and independent serial references, CPU only."""

import json
from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from data.synthetic import _events
from eval.cg_path_vectors import analyze, calibration
from slrn.cg_k_v2 import CGModel
from slrn.matrix_state import rmsnorm_fixed

_ARMS = ("C2-0", "Q4-0", "D0", "M0")


def _model(name):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return CGModel(name).eval()


def _traces(model):
    samples = [
        _events(202, {1: (1, 0), 9: (2, 33)}, {4: 1, 12: 9}, "near"),
        _events(202, {0: (2, 55), 2: (5, 255), 20: (8, 29)}, {194: 2, 200: 0}, "far"),
        _events(202, {0: (4, 17)}, {200: 0}, "far"),
    ]
    inputs = {k: torch.stack([s.public()[k] for s in samples]) for k in samples[0].public()}
    traces = []
    model(**inputs, traces=traces)
    return traces, samples


def _rms(x):
    return float(x.square().mean().sqrt())


@pytest.mark.parametrize("name", _ARMS)
@torch.inference_mode()
def test_calibration_serial_midpoint(name):
    model = _model(name)
    medians = calibration(model)
    assert len(medians) == 2
    byte = torch.arange(256)
    key = model.key(torch.tensor([(17 * b) % 4096 for b in range(256)]))
    for block, actual in zip(model.blocks, medians, strict=True):
        m = block.memory
        state = m.write(key, model.value(byte), torch.ones(256, dtype=torch.bool))
        for _ in range(192):
            state = m.advance(state)
        reads = m.read(state, key, torch.zeros(256, 3), torch.zeros(256, dtype=torch.long))
        ordered = sorted(map(_rms, reads))
        assert isinstance(actual, float)
        assert actual == pytest.approx((ordered[127] + ordered[128]) / 2, rel=5e-6)


@pytest.mark.parametrize("name", _ARMS)
@torch.inference_mode()
def test_causal_decomposition_against_serial_reads(name):
    model = _model(name)
    traces, samples = _traces(model)
    metrics, edits = analyze(model, traces, samples, None)
    assert edits == {} and json.loads(json.dumps(metrics, allow_nan=False)) == metrics
    assert len(metrics) == 3 and all(len(row) == 2 for row in metrics)
    for i, sample in enumerate(samples):
        q = sample.queries[0]
        t, w = q.position, q.write_position
        for row, tr, block in zip(metrics[i], traces, model.blocks, strict=True):
            m = block.memory
            target, other = m.initial(1), m.initial(1)
            for pos in range(t + 1):
                target, other = m.advance(target), m.advance(other)
                if pos == w:
                    target += tr.writes[i, pos]
                else:
                    other += tr.writes[i, pos]
            query = model.key(sample.key[t : t + 1])
            args = query, torch.zeros(1, 3), torch.zeros(1, dtype=torch.long)
            a, b = m.read(target, *args), m.read(other, *args)
            torch.testing.assert_close(a + b, tr.reads[i, t][None], atol=1e-6, rtol=1e-5)
            assert row["target_write_rms"] == pytest.approx(_rms(tr.writes[i, w]))
            assert row["target_state_rms"] == pytest.approx(_rms(target), rel=5e-6)
            assert row["other_state_rms"] == pytest.approx(_rms(other), rel=5e-6)
            assert row["target_projected_norm"] == pytest.approx(float(a.norm()), rel=1e-5)
            assert row["other_projected_norm"] == pytest.approx(float(b.norm()), rel=1e-5)
            assert row["projected_rms"] == pytest.approx(_rms(tr.reads[i, t]), rel=1e-5)
            if i == 1:
                assert row["target_other_cosine"] == pytest.approx(
                    float(F.cosine_similarity(a, b)), abs=1e-5
                )
            else:
                assert row["target_other_cosine"] is None and row["other_projected_norm"] == 0
            before = m.unprojected(target, *args)
            if name == "M0":
                assert row["gate_effective_modes"] is None and "gated_rms" not in row
                assert row["target_matched_rms"] == pytest.approx(_rms(before))
            else:
                gate = m.W_gate(torch.cat((rmsnorm_fixed(query), args[1]), 1)).softmax(1)
                assert row["gate_effective_modes"] == pytest.approx(float(1 / gate.square().sum()))
                assert row["target_gated_rms"] == pytest.approx(_rms(before), rel=1e-5)
                assert row["target_hidden_rms"] == pytest.approx(_rms(m.W_read_a(before)), rel=1e-5)


@pytest.mark.parametrize("name", _ARMS[:3])
@torch.inference_mode()
def test_edits_against_independently_modified_synthetic_models(name):
    model = _model(name)
    traces, samples = _traces(model)
    scales = [2.25, 0.75]
    _, edits = analyze(model, traces, samples, scales)
    assert set(edits) == {"S", "U", "D", "SU"}
    index = torch.arange(len(samples)), torch.tensor([s.queries[0].position for s in samples])
    for key in ("U", "D"):
        alternate = deepcopy(model)
        for block in alternate.blocks:
            if key == "U":
                block.memory.W_gate.weight.zero_()
            else:
                block.memory.a.fill_(1)
        changed, _ = _traces(alternate)
        for j, (original, edited) in enumerate(zip(traces, changed, strict=True)):
            native = original.reads[index]
            expected = F.normalize(edited.reads[index]) * native.norm(dim=1, keepdim=True)
            actual = edits[key][j]
            assert actual.shape == (3, 256) and actual.dtype == torch.float32
            torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
            torch.testing.assert_close(actual.norm(dim=1), native.norm(dim=1), atol=0, rtol=1e-5)
            assert torch.equal(edits["S"][j], native * scales[j])
            assert torch.equal(edits["SU"][j], edits["U"][j] * scales[j])


@pytest.mark.parametrize("field", ["reads", "states", "writes"])
@torch.inference_mode()
def test_corrupt_native_trace(field):
    model = _model("Q4-0")
    traces, samples = _traces(model)
    getattr(traces[1], field)[1, 2 if field == "writes" else 194].add_(1)
    with pytest.raises(ValueError, match="reconstruction"):
        analyze(model, traces, samples, None)


@torch.inference_mode()
def test_undefined_directions_and_calibration():
    model = _model("D0")
    weight = model.blocks[0].memory.W_read_b.weight
    weight.zero_()
    traces, samples = _traces(model)
    with pytest.raises(ValueError, match="direction"):
        analyze(model, traces, samples, [1.0, 1.0])
    with pytest.raises(ValueError, match="zero calibration"):
        calibration(model)
    weight.fill_(float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        calibration(model)


@pytest.mark.parametrize(
    "name,scales", [("M0", [1, 1]), ("C2-0", [1, float("inf")]), ("D0", [0, 2])]
)
@torch.inference_mode()
def test_invalid_scales(name, scales):
    model = _model(name)
    with pytest.raises(ValueError, match="scales"):
        analyze(model, *_traces(model), scales)
