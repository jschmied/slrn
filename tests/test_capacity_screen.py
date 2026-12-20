"""Hand-built histories only. The confirmatory seed is never generated here."""

import json
from hashlib import sha256

import numpy as np
import pytest
import torch
from test_retention_screen import cases
from test_wide_screen import _Fixture

from eval import capacity_control as ctrl
from eval import capacity_screen as screen
from eval import frozen_natural as natural
from eval import wide_screen as wide
from slrn import capacity_run as job
from slrn import sweep_model, wide_run


def check():
    pass


@pytest.fixture
def sample(tmp_path, monkeypatch):
    def generate(seed, *, count):
        assert seed == 99113 and count == 8
        yield from cases(seed)

    monkeypatch.setattr(natural, "_cases", generate)
    monkeypatch.setattr(job, "DATA", 99113)
    monkeypatch.setattr(job, "COUNT", 8)
    monkeypatch.setattr(job, "DRAWS", 211)
    monkeypatch.setattr(ctrl, "_SEED", 99113)
    monkeypatch.setattr(ctrl, "_COUNT", 8)
    (tmp_path / "attempt.json").write_text("{}")
    return tmp_path


class Fixture(_Fixture):
    def __init__(self, s):
        super().__init__(s)
        for block in self.blocks:
            block.memory.state_shape = (s.key_dim, 16)

    def forward(self, **kwargs):
        logits, cache = super().forward(**kwargs)
        if kwargs.get("valid") is None:
            for c in cache:
                c.state = torch.zeros(len(logits), *self.blocks[0].memory.state_shape)
        return logits, cache


@pytest.mark.parametrize("win,verdict", [(True, "stop"), (False, "hybrid_trigger"), (None, "hold")])
def test_screen(sample, win, verdict):
    arms = {s.name: Fixture(s) for s in screen._SPECS}
    for s in screen._SPECS:
        arms[s.name].perfect = win is None or s.family == "matrix" or (win and s.key_dim == 64)
    r = screen.evaluate(arms, sample, check)
    assert r["decision"] == verdict and len(r["models"]) == 12
    assert r["slot_counts"] == [1] * 8
    for a in arms.values():
        assert [x[0] for x in a.calls] == [False, False, True, True]
    age = r["effects"]["interaction"]["average"]["oldest_accuracy"]
    assert age["count"] == 12 and age["ci95"] == ([100.0, 100.0] if win else [0.0, 0.0])
    assert screen.validate(sample, r, check) == r
    if win:
        data = r["effects"]
        data["candidate"]["average"]["oldest_accuracy"]["ci95"] = [-0.5, 0.2]
        assert screen._decision(data)["decision"] == "hold"
        data["b10_change"]["average"]["joint_switch"]["ci95"] = [-3.0, -1.0]
        assert screen._decision(data)["decision"] == "hybrid_trigger"
        data["baseline"]["average"]["oldest_nll"]["ci95"] = [0.0, 0.03]
        assert screen._decision(data)["decision"] == "hold"
    r["decision"] = "tampered"
    with pytest.raises(ValueError, match="unmatched"):
        screen.validate(sample, r, check)
    with pytest.raises(ValueError, match="unused"):
        screen.evaluate(arms, sample, check)


def test_paired_resampling(monkeypatch):
    monkeypatch.setattr(job, "DRAWS", 211)
    mask = np.array([[1, 1], [1, 0], [1, 1], [0, 1]], dtype=bool)
    rng = np.random.default_rng(42)
    source = [{"oldest_nll": rng.random(mask.shape) * mask} for _ in range(12)]
    r = screen.effects(source[:6], source[6:], {"oldest_nll": mask}, check)
    indices = np.random.Generator(np.random.PCG64(job.BOOT)).integers(4, size=(211, 4))
    means = [s["oldest_nll"][indices].sum((1, 2)) / mask[indices].sum((1, 2)) for s in source]
    diffs = [means[i + 7] - means[i + 6] - means[i + 1] + means[i] for i in (0, 2, 4)]
    expected = np.percentile(np.mean(diffs, axis=0), [2.5, 97.5])
    np.testing.assert_allclose(r["interaction"]["average"]["oldest_nll"]["ci95"], expected)


def test_trace():
    k = torch.eye(32)
    k[1] = k[0]
    q = k[:8]
    trace = ctrl._trace([k, q], torch.zeros(32, 1), [list(range(1, 9))])
    assert trace[0, 0].tolist() == [0.25, 1.0, 0.5]
    assert trace[0, 1:].eq(1).all()


def test_control(sample, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(8)
        gain = {"gains": [1.0, 1.0], "fp32_bits": ["3f800000"] * 2}
        arms = {
            s.name: sweep_model.make(s, calibration=gain if s.calibrated else None)
            .eval()
            .requires_grad_(False)
            for s in wide_run.SPECS
        }
    batch = tuple(enumerate(cases(99113)))
    slots = natural._slots(3664, count=8)
    baseline = sha256()
    wrapped = wide._wrap(arms, check)
    with torch.inference_mode():
        for row in wide._score_batch(batch, slots, wrapped, "cpu", check, seed=99113):
            scores = {k: [v["predictions"], v["nll"]] for k, v in row["scores"].items()}
            baseline.update(wide._json([row["case_id"], row["fingerprint"], scores]) + b"\n")
    monkeypatch.setattr(job, "BASELINE", baseline.hexdigest())
    r = ctrl.evaluate(arms, sample, check)
    assert ctrl.validate(sample, r, check) == r
    path = sample / "control.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(rows) == 8 and len(r["trace_by_block"]) == 3
    for row in rows:
        queried, skip = ctrl._selection(row)
        assert not set(skip).intersection(queried) and min(skip) > 8 and len(skip) == 16
        assert row["reduced"] != row["scores"]
    assert all(
        not b.memory._forward_pre_hooks and not b.memory.W_key._forward_hooks
        for a in arms.values()
        for b in a.blocks
    )
    rows[0]["suppressed"][0] = 1
    path.write_bytes(b"".join(wide._json(row) + b"\n" for row in rows))
    with pytest.raises(ValueError, match="suppression"):
        ctrl.validate(sample, r, check)
