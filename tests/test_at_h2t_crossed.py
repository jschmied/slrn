"""Synthetic quartet counterexamples and receipt checks. No checkpoint reuse."""

import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from data import at_h2t_crossed as inputs
from data.manifests import Case
from data.synthetic import TIME, _events
from eval import at_h2t_crossed as score
from slrn import at_h2t_crossed as job
from slrn import at_h2t_crossed_run as worker
from slrn.at_h2t import H2TModel
from slrn.train import digest


def sample(lag=160, x=42, y=255):
    return _events(512, {272: (TIME, x), 240: (TIME, y)}, {400: 400 - lag}, "seen", (128, 160))


@pytest.mark.parametrize("lag", [128, 160])
def test_counterfactual(lag):
    s = sample(lag)
    original = {k: v.clone() for k, v in s.public().items()}
    rows = score.quartet(s)
    assert [int(r.targets[400]) for r in rows] == [42, 255, 255, 42]
    assert [int(r.lag[400]) for r in rows] == [128, 160, 128, 160]
    for r in rows:
        assert torch.equal(r.kind, s.kind) and torch.equal(r.key, s.key)
        assert r.value.count_nonzero() == 2
    assert all(torch.equal(v, original[k]) for k, v in s.public().items())


@pytest.mark.parametrize(
    ("choices", "outcome"),
    [
        ([42, 255, 255, 42], "correct"),
        ([255, 42, 42, 255], "reversed"),
        ([42, 42, 255, 255], "same_lag"),
        ([255, 255, 42, 42], "same_lag"),
        ([42] * 4, "same_byte"),
        ([255] * 4, "same_byte"),
        ([42, 42, 255, 42], "other"),
    ],
)
def test_two_label_patterns_are_not_recall(choices, outcome):
    scores = torch.zeros(4, 256)
    scores[:, 0] = 2
    scores[range(4), choices] = 1
    m = score.margins(scores, [42, 255, 255, 42])
    assert score.classify(m, True)[::2] == (outcome, 0)
    assert m["minimum_full"] < 0


def test_controls_and_envelope():
    labels = [42, 255, 255, 42]
    x = torch.zeros(4, 256)
    x[range(4), labels] = 0.00005
    m = score.observation("M0", x, labels)
    assert score.classify(m, False) == ("correct", 4, 4)
    assert score.classify(m, True) == ("other", 0, 0)
    with pytest.raises(ValueError, match="T0"):
        score.observation("T0", x, labels)
    with pytest.raises(ValueError, match="equal-byte"):
        score.observation("D0-L", x, [1] * 4)
    assert score.observation("T0", x * 0, [1] * 4) is None
    with pytest.raises(ValueError, match="M0"):
        score.observation("M0", x * 10, labels)
    x[0, 0] = torch.inf
    with pytest.raises(ValueError, match="finite"):
        score.observation("T0", x, labels)


def test_ties_and_full_vocabulary_band():
    y = [42, 255, 255, 42]
    x = torch.zeros(4, 256)
    x[range(4), y] = 100.0
    x[0, 3] = 99.998
    m = score.margins(x, y)
    assert score.classify(m, False) == ("correct", 4, 4)
    assert score.classify(m, True) == ("correct", 4, 3)
    x[0, 255] = 100.0
    assert score.classify(score.margins(x, y), False) == ("other", 3, 3)


def test_matched_slots_and_unchanged_source(tmp_path, monkeypatch):
    cases = [Case(str(i), sample(x=i)) for i in range(8)]

    def predict(model, samples, values, check, parity):
        assert parity and values is None
        y = [int(s.targets[400]) for s in samples]
        x = torch.zeros(8, 256)
        x[range(8), y] = 1
        return x, x

    monkeypatch.setattr(score, "summarize", lambda rs, settings: rs)
    rows = score.crossed(None, "T0", cases, tmp_path / "rows", predict, Mock())
    assert [r["labels"] for r in rows] == [[i, 255, 255, i] for i in range(8)]
    assert all(r["native"]["minimum_full"] == 1 for r in rows)


def test_observer_counts_and_decision():
    labels = [42, 255, 255, 42]
    x = torch.zeros(4, 256)
    miss = score.margins(x, labels)
    x[range(4), labels] = 1
    hit = score.margins(x, labels)

    def model(signal):
        rows = [
            {
                "lags": p,
                "split": "primary" if i < 2 else "replay",
                "equal": i % 2,
                "unity": miss,
                "amplified": hit if signal else miss,
            }
            for p, ns in score.GRID.items()
            for i, n in enumerate(ns)
            for _ in range(n)
        ]
        return {
            "crossed": score.summarize(rows, score.SETTINGS),
            "near": {"by_load": {"1": {"gains": 0, "losses": 0}}},
        }

    models = {n: model(n.startswith("D1")) for n in job.HYBRIDS}
    p = models["D1-L-P2"]
    assert p["crossed"]["primary"]["robust"]["total"]["gained"] == 870
    assert p["crossed"]["replay"]["raw"]["total"]["count"] == 127
    assert score.decide(models)["flag_followup"]
    p["near"]["by_load"]["1"]["losses"] = 1
    assert not score.decide(models)["flag_followup"]
    p["crossed"]["primary"]["robust"]["by_pair"]["128-160"]["amplified"]["correct"] = 0
    assert not score.decide(models)["consistent"]["amplified"]
    with pytest.raises(ValueError, match="grid"):
        score.summarize([], score.SETTINGS)


def test_t0_roundtrip(tmp_path, monkeypatch):
    check = Mock()
    path = tmp_path / "T0"
    path.mkdir()
    report = {
        "config": {"models": {"T0": ["T0", "P1"]}},
        "manifest_sha256": "a",
        "commit": "c",
        "attempt": {},
        "config_sha256": "b",
    }
    registry = {"digests": {"train": "d"}}
    ident = {"namespace": "at-h2t-v1", "seed": 13, "family": "T0", "permutation": "P1"}
    binding = {
        **ident,
        "manifest_sha256": "a",
        "commit": "c",
        "config_sha256": "b",
        "train_sha256": "d",
        "attempt_sha256": digest({}),
    }
    final = {"updates": 977, "cursor": 7816, "positions": 4001792, "binding": binding}
    saved = {
        **final,
        "identity": ("A-T", "at-h2t-v1/T0", "P1"),
        "model": H2TModel("T0").state_dict(),
    }
    torch.save(saved, path / "checkpoint.pt")
    training = {
        **ident,
        **final,
        "train_sha256": "d",
        "checkpoint_sha256": sha256((path / "checkpoint.pt").read_bytes()).hexdigest(),
    }
    raw = json.dumps(training).encode()
    (path / "training.json").write_bytes(raw)
    report["models"] = {"T0": {"training": training, "training_sha256": sha256(raw).hexdigest()}}
    monkeypatch.setattr(inputs.frozen, "_receipts", lambda *a: (report, registry))
    model = inputs.load_t0(tmp_path, report, check)
    assert not model.training
    assert torch.equal(model.key.weight, saved["model"]["key.weight"])
    with torch.inference_mode():
        pred = worker.Native()
        a, b = pred(model, [sample()], None, check, True)
        assert a is b and pred.sequences == {"native": 1}
    (path / "checkpoint.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        inputs.load_t0(tmp_path, report, check)


@pytest.mark.parametrize("name", job.HYBRIDS)
def test_prior_counts_pinned(name):
    result = worker.prior(name, Mock())["near"]
    worker.check_near(name, result, Mock())
    result["by_load"]["16"]["by_offset"]["8"]["amplified_correct"] += 1
    with pytest.raises(ValueError, match="mismatch"):
        worker.check_near(name, result, Mock())


def test_preflight_and_limits(tmp_path, monkeypatch):
    assert sum(sum(job.counts(name).values()) for name in job.MODELS) == 124128
    p = tmp_path / "receipt"
    p.write_text("{}")
    with pytest.raises(ValueError, match="preflight"):
        job.forecast(p)
    monkeypatch.setattr(job, "forecast", lambda path: {"T0": 13})
    out = tmp_path / "denied"
    (tmp_path / "matrix").mkdir()
    with pytest.raises(TimeoutError):
        job.main(
            [
                "--matrix-root",
                str(tmp_path / "matrix"),
                "--root",
                str(out),
                "--preflight",
                str(Path("report")),
                "--dispatcher-id",
                "test",
                "--remaining-seconds",
                "500",
            ]
        )
    assert not out.exists()
