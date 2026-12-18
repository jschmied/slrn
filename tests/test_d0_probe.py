"""CPU checks using only hand-specified A-K events and untrained models."""

import json
from hashlib import sha256

import pytest
import torch

from data.manifests import Case, fingerprint
from data.synthetic import _events
from eval.d0_probe import _reads, _ridge, fit_probe
from eval.gain_diagnostics import target_only_writes
from slrn.model import ToyModel


def _model(variant):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(17)
        model = ToyModel(variant).eval()
    if variant == "D0":
        model.set_read_gains((170.5, 153.0), "a" * 64)
    return model


@pytest.mark.parametrize("variant", ["D0", "M0", "M0-d"])
@torch.inference_mode()
def test_reads_match_both_target_only_traces(variant):
    model = _model(variant)
    # First target has a distractor before and after it and a write after the query.
    samples = [
        _events(
            512,
            {1: (5, 8), 6: (9, 0), 30: (42, 3), 140: (7, 2)},
            {134: 6, 195: 1, 200: 30, 310: 140},
            "far",
        ),
        _events(512, {11: (1, 255)}, {266: 11}, "far"),
    ]
    cases = [Case("short", samples[0]), Case("long", samples[1])]
    public = {key: torch.stack([s.public()[key] for s in samples]) for key in samples[0].public()}
    traces = []
    with target_only_writes(model, public["kind"], samples):
        model(**public, traces=traces)
    assert len(traces) == 2
    expected = torch.cat([trace.reads[[0, 1], [134, 266]] for trace in traces], dim=1)
    actual = _reads(model, cases)
    assert actual.dtype == torch.float32 and actual.shape == (2, 512)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_ridge_matches_augmented_least_squares():
    # Unequal scales, a constant column, an absent label and unequal class frequencies.
    x = torch.tensor([[2, 1, 7], [5, 2, 7], [3, 10, 7], [4, -10, 7]], dtype=torch.float32)
    labels = torch.tensor([2, 2, 0, 3])
    center, rms, weights, intercept = _ridge(x, labels, 4)
    centered = x.double() - x.double().mean(0)
    scale = centered.norm() / x.numel() ** 0.5
    torch.testing.assert_close(center, x.double().mean(0))
    torch.testing.assert_close(rms, scale)
    design = torch.column_stack((centered / scale, torch.ones(len(x))))
    penalty = torch.eye(4, dtype=torch.double)[:3] * (len(x) * 0.001) ** 0.5
    response = torch.eye(4, dtype=torch.double)[labels]
    reference = torch.linalg.lstsq(
        torch.vstack((design, penalty)), torch.vstack((response, torch.zeros(3, 4)))
    ).solution
    torch.testing.assert_close(
        torch.vstack((weights, intercept)), reference, atol=1e-12, rtol=1e-12
    )


def test_fit_probe_first_labels_ties_and_manifest():
    model = _model("M0")
    # Odd value projection gives opposite reads, so a zero eval read ties 7 and 255.
    with torch.no_grad():
        model.value.weight[255].copy_(-model.value.weight[7])
    cases = [
        Case("a", _events(512, {0: (2, 255), 20: (5, 6)}, {130: 0, 190: 20}, "far")),
        Case("b", _events(512, {9: (2, 7)}, {145: 9}, "far")),
    ]
    rows = torch.zeros(3, 512)
    labels = torch.tensor([255, 7, 0])
    with torch.autocast("cpu"):
        correct, summary = fit_probe(model, cases, rows, labels, batch_size=1)
    assert correct == [0, 1, 0]
    assert summary["fit_label_counts"] == [int(i in (7, 255)) for i in range(256)]
    assert summary["fit_hits"] == summary["fit_rows"] == 2
    assert summary["eval_hits"] == 1 and summary["eval_rows"] == 3
    assert summary["accuracy"] == 1 / 3
    assert summary["fit_sha256"] == sha256(b"".join(map(fingerprint, cases))).hexdigest()
    assert summary["eval_features_sha256"] == sha256(rows.numpy().tobytes()).hexdigest()
    assert len(summary["coefficients_sha256"]) == len(summary["fit_features_sha256"]) == 64
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert not model.training and all(p.grad is None for p in model.parameters())
    assert fit_probe(model, cases, rows, labels, 1) == (correct, summary)


def test_invalid_inputs_stop():
    model = _model("M0-d")
    cases = [Case("single", _events(512, {0: (2, 7)}, {140: 0}, "far"))]
    rows = torch.zeros(1, 512)
    labels = torch.tensor([7])
    with pytest.raises(ValueError, match="pooled fit RMS"):
        fit_probe(model, cases, rows, labels, 1)
    with pytest.raises(ValueError, match="eval"):
        fit_probe(model, cases, rows, torch.tensor([256]), 1)
    with pytest.raises(ValueError, match="eval"):
        fit_probe(model, cases, rows.fill_(float("nan")), labels, 1)
    with torch.no_grad():
        model.value.weight[7].fill_(float("nan"))
    with pytest.raises(ValueError, match="single"):
        fit_probe(model, cases, rows.zero_(), labels, 1)


def test_eval_order_and_fit_independence():
    model = _model("M0-d")
    cases = [
        Case("a", _events(512, {1: (1, 13)}, {129: 1}, "far")),
        Case("b", _events(512, {7: (2, 0)}, {240: 7}, "far")),
        Case("c", _events(512, {2: (3, 83)}, {179: 2}, "far")),
    ]
    # Same bindings and lags as c, a and b at different positions.
    evaluation = [
        Case("x", _events(512, {6: (3, 83)}, {183: 6}, "far")),
        Case("y", _events(512, {0: (1, 13)}, {128: 0}, "far")),
        Case("z", _events(512, {9: (2, 0)}, {242: 9}, "far")),
    ]
    with torch.inference_mode():
        rows = _reads(model, evaluation)
    labels = torch.tensor([83, 0, 0])
    correct, summary = fit_probe(model, cases, rows, labels, 2)
    assert correct == [1, 0, 1]
    # Changing a held-out row and label must leave the other scores and fit untouched.
    shifted = rows.clone()
    shifted[1] += 1000
    other, changed = fit_probe(model, cases, shifted, torch.tensor([83, 7, 0]), 2)
    assert other[::2] == [1, 1]
    for key in ("pooled_rms", "fit_features_sha256", "coefficients_sha256"):
        assert changed[key] == summary[key]
    assert changed["eval_features_sha256"] != summary["eval_features_sha256"]
