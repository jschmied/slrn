"""CPU checks for the one-candidate plan and its authenticated stage boundary."""

import json
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from slrn import retention_run as job


def test_plan():
    assert (
        job.functional_run._digest(job.plan())
        == "bc028fc6f6998d4a06196219f720b6af200d201598a3e9448855e7172084d9d1"
    )
    assert job._reserved("screen") == 12066816
    assert job.AVAILABLE - job._reserved("screen") == 234368
    assert job.DATA == 195 and job.SLOT_SEED == 3665
    for s, src in zip(job.SPECS, job.wide_run.REUSE, strict=True):
        assert s.reference == src and s.prediction_scale == 0.5
        with pytest.raises(ValueError):
            replace(s, prediction_scale=0.25)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, slrn.retention_run, eval.retention_screen; assert 'torch' not in sys.modules",
        ],
        check=True,
    )


def test_pilot_pin(monkeypatch):
    src = {
        s.reference: {"calibration": {"init_seed": 11, "arm": s.reference, "gains": [1.0, 2.0]}}
        for s in job.SPECS
    }
    wide = {
        "preflight": {"probe": {"arms": src}},
        "fit": {"fit": {k: {"binding": json.loads(json.dumps(v))} for k, v in src.items()}},
    }
    monkeypatch.setattr(
        job,
        "CALIBRATIONS",
        tuple(job.functional_run._digest(v["calibration"]) for v in src.values()),
    )
    assert [r["arm"] for r in job.reused(wide).values()] == list(job.NAMES)
    key = job.SPECS[0].reference
    wide["fit"]["fit"][key]["binding"]["calibration"]["gains"][1] = 3.0
    with pytest.raises(ValueError, match="gains"):
        job.reused(wide)
    src[key]["calibration"]["gains"][1] = 3.0
    with pytest.raises(ValueError, match="gains"):
        job.reused(wide)


def test_admission(tmp_path, monkeypatch):
    src = tmp_path / "wide"
    src.mkdir()
    dest = tmp_path / "new"
    args = SimpleNamespace(
        wide_root=src,
        root=dest,
        stage="preflight",
        remaining_seconds=900,
        dispatcher_id="test",
        prior_sha256=None,
    )
    with pytest.raises(ValueError, match="wide preflight"):
        job.dispatch(args)
    monkeypatch.setattr(job.frozen_run, "reports", lambda *_: {})
    monkeypatch.setattr(job, "reused", lambda *_: {})
    args.remaining_seconds = 330
    with pytest.raises(TimeoutError):
        job.dispatch(args)
    args.remaining_seconds = 900
    args.prior_sha256 = "a" * 64
    with pytest.raises(ValueError, match="prior"):
        job.dispatch(args)
    assert not dest.exists()
    args.root = src / "sub"
    with pytest.raises(ValueError, match="separate"):
        job.dispatch(args)


def test_forecast():
    rates = {
        s.name: {"eval_forward": {"seconds": 0.01}, "training": {"seconds": 0.1}}
        for s in job.wide_run.SPECS
    }
    wide = {"preflight": {"probe": {"arms": rates}}}
    probe = {"arms": {s.name: rates[s.reference] for s in job.SPECS}}
    assert set(job.forecast("fit", probe, wide=wide)) == set(job.NAMES)
    costs = job.forecast("screen", probe, wide=wide)
    assert len(costs) == 9 and set(costs.values()) == {20.48}
    rates[job.wide_run.SPECS[0].name]["eval_forward"]["seconds"] = float("nan")
    with pytest.raises(ValueError, match="rates"):
        job.forecast("screen", probe, wide=wide)


def test_changed_stream_stops_before_fit(tmp_path, monkeypatch):
    from slrn import retention_stage as stage

    train = stage.wide_train
    monkeypatch.setattr(train, "batches", lambda seed, check: seed)
    monkeypatch.setattr(train, "metadata", lambda seed: {"data_seed": seed + 1})
    wide = {"fit": {"streams": {"125": {"data_seed": 125}}}}
    with pytest.raises(ValueError, match="stream"):
        stage._fit(tmp_path, {}, {}, wide, lambda: None)
    assert not list(tmp_path.iterdir())
