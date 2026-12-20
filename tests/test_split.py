"""Handmade events and random CPU fixtures. No study histories or trained weights."""

import json
import subprocess
import sys
from hashlib import sha256

import numpy as np
import pytest
import torch
from test_load64 import generate

from eval import capacity_screen as paired
from eval import frozen_natural as natural
from eval import split_memory as mem
from eval import split_screen as screen
from eval import wide_screen as wide
from slrn import capacity_run as cap
from slrn import split_run as job
from slrn import sweep_model


def check():
    pass


@pytest.fixture(scope="module")
def arms():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(2310)
        gain = {"gains": [1.25, 0.75], "fp32_bits": ["3fa00000", "3f400000"]}
        return {
            s.name: sweep_model.make(s, calibration=gain if s.calibrated else None)
            .eval()
            .requires_grad_(False)
            for s in paired._SPECS
        }


@torch.inference_mode()
def test_parity_and_cleanup(arms):
    for spec in job.SPECS:
        model = arms[spec.name]
        assert all(mem.parity(b.memory, check) for b in model.blocks)
        with pytest.raises(ValueError, match="incomplete"), mem.splice(model, 32):
            pass
        assert all("forward" not in vars(b.memory) for b in model.blocks)


@pytest.mark.parametrize("load,seed", [(32, 99113), (64, 99114)])
@torch.inference_mode()
def test_replay(arms, load, seed, tmp_path, monkeypatch):
    monkeypatch.setattr(natural, "_cases", generate)
    monkeypatch.setattr(cap, "DRAWS", 211)
    batch = tuple(enumerate(generate(seed, count=8, load=load)))
    slots = natural._slots(123, count=8)
    wrapped = wide._wrap(arms, check, specs=paired._SPECS)
    rows = wide._score_batch(batch, slots, wrapped, "cpu", check, seed=seed, load=load)
    source = tmp_path / "prior.jsonl"
    source.write_bytes(b"".join(wide._json(x) + b"\n" for x in rows))
    digest = sha256(source.read_bytes()).hexdigest()
    monkeypatch.setitem(job.CELLS, load, (seed, 8, 123, digest))
    report = screen.evaluate(arms, tmp_path, source, load, check)
    assert report == screen.rebuild(tmp_path, source, load, check)
    assert report["histories"] == 8 and len(report["models"]) == 36
    assert ("first8_accuracy" in report["counts"]) == (load == 64)
    assert report["counts"]["oldest_accuracy"] == [12 if load == 32 else 24, 8]
    path = tmp_path / f"split-{load}.jsonl"
    outputs = [json.loads(line) for line in path.read_bytes().splitlines()]
    # Native endpoint forwards on original and edited inputs including both read gains.
    for scale, mode in ((0.0, "add"), (0.5, "half")):
        for s in job.SPECS[::3]:
            model = arms[s.name]
            try:
                for block in model.blocks:
                    block.memory.prediction_scale = scale
                native = wide._score_batch(
                    batch, slots, {s.name: wrapped[s.name]}, "cpu", check, seed=seed, load=load
                )
                for (cid, scores), row in zip(outputs, native, strict=True):
                    assert row["case_id"] == cid
                    assert scores[s.name + "/" + mode] == row["scores"][s.name]
            finally:
                for block in model.blocks:
                    del block.memory.prediction_scale
    with pytest.raises(FileExistsError):
        screen.evaluate(arms, tmp_path, source, load, check)
    outputs[0][1].pop(job.SPECS[0].name + "/left")
    path.write_bytes(b"".join(wide._json(x) + b"\n" for x in outputs))
    with pytest.raises(ValueError, match="unmatched"):
        screen.rebuild(tmp_path, source, load, check)


@torch.inference_mode()
def test_same_input_both_masks(arms):
    spec = job.SPECS[-1]
    model = arms[spec.name]
    batch = tuple(enumerate(generate(99114, count=8, load=64)))
    _, x, edited, _ = wide._inputs(batch, [0] * 8, "cpu", seed=99114, load=64)
    # Independent reference uses a vector-valued subtraction at every write.
    from unittest.mock import patch

    import slrn.delta_model as delta

    def serial(state, key, value, beta, *, prediction_scale):
        pred = torch.bmm(key[:, None, :], state).squeeze(1)
        return (beta * key)[:, :, None] * (value - pred * mask)[:, None, :]

    with mem.splice(model, 64):
        saved = {}
        for mode in job.MODES:
            for i, input_data in enumerate((x, edited)):
                logits, cache = model(**input_data)
                if mode in ("left", "right"):
                    saved[mode, i] = logits, cache
    for mode in ("left", "right"):
        mask = (torch.arange(16) >= 8) if mode == "left" else (torch.arange(16) < 8)
        with patch.object(delta, "_delta", serial):
            for i, input_data in enumerate((x, edited)):
                ref, states = model(**input_data)
                actual, cache = saved[mode, i]
                assert torch.equal(actual, ref)
                assert all(
                    torch.equal(a.state, b.state) for a, b in zip(cache, states, strict=True)
                )
    assert not torch.equal(saved["left", 0][0], saved["right", 0][0])


def test_plan():
    assert (
        job.functional_run._digest(job.plan())
        == "004051b6b5b7d54cec0ddd0b31d37b941fba7f86d29ec2fdb91e4d7f42ba94c0"
    )
    assert job.STAGES == ("preflight", "screen") and all(v[2] == 0 for v in job.LIMITS.values())
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['torch']=None; from slrn import split_run; from eval import split_screen",
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="forecast"):
        job.forecast("screen", dict.fromkeys((s.name for s in job.SPECS), np.inf))


def test_paired_history_ratios(monkeypatch):
    monkeypatch.setattr(cap, "DRAWS", 211)
    rng = np.random.default_rng(42)
    specs = job.SPECS[:3]
    mask = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 0]], bool)
    values = {}
    for s in specs:
        for name in (s.name, s.reference, *(s.name + "/" + m for m in job.MODES[1:])):
            values[name] = {"oldest_accuracy": rng.integers(2, size=mask.shape) * mask}
    result = screen._effects(values, specs, {"oldest_accuracy": mask}, check)["right_minus_half"]
    ids = np.random.default_rng(cap.BOOT).integers(4, size=(211, 4))
    diffs = []
    for spec in specs:
        right, half = (values[spec.name + "/" + m]["oldest_accuracy"] for m in ("right", "half"))
        delta = right - half
        diffs.append(100 * delta[ids].sum((1, 2)) / mask[ids].sum((1, 2)))
        assert result["pairs"][str(spec.seed)]["transitions"]["oldest_accuracy"] == {
            "gain": int((delta > 0).sum()),
            "loss": int((delta < 0).sum()),
        }
    np.testing.assert_allclose(
        result["average"]["oldest_accuracy"][1:],
        np.percentile(np.mean(diffs, axis=0), [2.5, 97.5]),
        atol=1e-12,
    )


def test_archive_rejection(tmp_path, monkeypatch):
    roots = [tmp_path / d for d in ("wide", "cap", "load")]
    for p in roots:
        p.mkdir()
    with pytest.raises(ValueError, match="wide"):
        job.authenticate(roots, check)
    monkeypatch.setattr(job.frozen_run, "authenticate", lambda *_: {})
    monkeypatch.setattr(job.load64_run, "authenticate", lambda *_: {})
    p = roots[2] / "preflight"
    p.mkdir()
    (p / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="load digest"):
        job.authenticate(roots, check)
