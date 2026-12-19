"""One standard sweep over handcrafted CPU histories and two disposable prior screens."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import test_aspect_screen as aspect
import torch
from test_shared_final import _cases, _check

from eval import c2_screen as job
from slrn import aspect_run, sweep_config
from slrn.sweep_config import Spec
from slrn.sweep_model import make

audit, fits, models, prior = aspect.audit, aspect.fits, aspect.models, aspect.prior
CALIBRATION = {"gains": [2.0, 4.0], "fp32_bits": ["40000000", "40800000"]}


def _model(spec):
    calibration = CALIBRATION if spec.calibrated or spec.family in sweep_config.SPECTRAL else None
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(spec.seed)
        return make(spec, calibration=calibration, check=_check)


def test_sweep(tmp_path, prior, fits, audit, monkeypatch):
    folder = tmp_path / "aspect"
    folder.mkdir()
    history = job._run(fits, folder, audit, _check, _cases, 2, prior_screen=prior)
    previous = folder / "screen"
    specs = (
        Spec("scaled", "delta", beta=0.03, calibrated=True, reference="Delta-lowbeta"),
        Spec("gated", "delta", alpha=0.99, reference="Delta"),
        Spec("global", "d0_l2", reference="D0"),
        Spec("paired", "d0_pair", reference="D0"),
        Spec("repeat", "delta", seed=23, reference="matched"),
        Spec("matched", "matrix", seed=23),
        Spec("wide", "matrix", key_dim=32, value_dim=16),
    )
    arms = {s.name: _model(s) for s in specs}
    with torch.no_grad():
        arms["gated"].blocks[1].memory.alpha_logit.zero_()
    seen, opened = Counter(), Counter()
    original = Path.open

    def track(path, *args, **kwargs):
        if path.name == "paired.jsonl" and path.parent.parent in (prior, previous):
            opened[path.parent.name] += 1
        return original(path, *args, **kwargs)

    def cases(name, check):
        seen[name] += 1
        return _cases(name, check)

    monkeypatch.setattr(Path, "open", track)
    result = job._run(
        arms,
        tmp_path,
        audit,
        _check,
        cases,
        2,
        specs=specs,
        prior_screen=prior,
        aspect_screen=previous,
    )
    assert seen == dict.fromkeys(audit["manifests"], 1)
    assert opened == dict.fromkeys(aspect_run.ARMS, 1)
    assert result["valid"] and result["namespace"] == sweep_config.NAMESPACE
    assert tuple(result["models"]) == (*arms, *aspect_run.ARMS)
    for name in aspect_run.ARMS:
        assert result["models"][name] == history["models"][name]
    root = tmp_path / "screen"
    assert set(json.loads((root / "validation.json").read_bytes())) == set(arms)
    files = aspect._files(root)
    assert files.pop("decision.json") == result.pop("decision_sha256")
    assert result == json.loads((root / "decision.json").read_bytes())
    assert result["files_sha256"] == files
    assert set(files) == {"validation.json"} | {
        f"{a}/{f}" for a in arms for f in ("paired.jsonl", "report.json")
    }
    for s in specs:
        summary = result["models"][s.name]
        assert summary["state_bytes_per_block"] == [s.state_bytes] * 2
        assert summary["kv_and_position_bytes_per_block"] == [33024, 33024]
        assert summary["padding_ok"]
    assert result["models"]["wide"]["state_bytes_per_block"] == [2048, 2048]
    assert result["models"]["gated"]["alpha"] == pytest.approx([0.99, 0.5])
    assert "alpha" not in result["models"]["scaled"]
    assert "beta" not in result["models"]["matched"]
    for row in result["models"]["scaled"]["beta"]:
        assert row["mean"] == pytest.approx(0.03)
    assert len(result["models"]["scaled"]["read_local_rms"]) == 8

    pairs = job._sweep_pairs(specs)
    assert pairs["repeat_vs_matched"] == ("repeat", "matched")
    assert pairs["repeat_vs_M0"] == ("repeat", "M0")
    assert len(pairs) == 12 and pairs.keys() == result["paired_changes"].keys()
    for label, (a, b) in pairs.items():
        lhs, rhs = [result["models"][k] for k in (a, b)]
        changes = result["paired_changes"][label]
        assert len(changes) == 46
        for row, x, y in zip(changes, lhs["cells"], rhs["cells"], strict=True):
            assert row["gained"] - row["lost"] == x["correct"] - y["correct"]
            assert row["nll_change"] == x["nll"] - y["nll"]
            if row["name"] == "A1" and row["n"] in job.LOADS:
                u, v = [m["first_query"][str(row["n"])] for m in (lhs, rhs)]
                assert row["switch_gained"] - row["switch_lost"] == u["joint"] - v["joint"]
    base, _ = job._prior(prior, audit, _check)
    base["models"]["Delta"]["cells"][0]["correct"] += 1
    with pytest.raises(ValueError, match="historical summaries"):
        job._prior(previous, audit, _check, base)


@pytest.mark.parametrize("family", ["delta", "d0_l2", "d0_pair"])
def test_gain_validation(family):
    spec = Spec("scaled", family, calibrated=family == "delta")
    model = _model(spec)
    job._validate_sweep(spec, model)
    if family == "delta":
        with pytest.raises(ValueError, match="unexpected gain"):
            job._validate_sweep(replace(spec, calibrated=False), model)
    model.blocks[1].read_gain.zero_()
    with pytest.raises(ValueError, match="gain"):
        job._validate_sweep(spec, model)


def test_wrong_specs_and_receipts(tmp_path, audit):
    spec = Spec("wide", "matrix", key_dim=32, value_dim=16)
    model = _model(spec)
    job._validate_sweep(spec, model)
    with pytest.raises(ValueError, match="memory"):
        job._validate_sweep(replace(spec, key_dim=8, value_dim=32), model)
    with pytest.raises(ValueError, match="comparison"):
        job._sweep_pairs((replace(spec, reference="absent"),))
    with pytest.raises(ValueError, match="distinct"):
        job._sweep_pairs((spec, spec))
    with pytest.raises(ValueError, match="audit digest"):
        job.sweep({}, tmp_path, audit, _check, (spec,), tmp_path, tmp_path)


@torch.inference_mode()
def test_sweep_rejects_mismatched_live_bytes():
    spec = Spec("wide", "matrix", key_dim=32, value_dim=16)
    model = _model(replace(spec, key_dim=16)).eval()
    arm = job._SweepArm(spec, model, _check)
    sample = next(_cases("validation", _check)).sample
    with pytest.raises(ValueError, match="cache bytes"):
        arm(memory_off=False, **{k: v[None] for k, v in sample.public().items()})
    assert not arm.cost["padding_ok"]
