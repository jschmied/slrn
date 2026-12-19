"""Bounded wide study orchestration with synthetic receipts and no device."""

import hashlib
import json
import subprocess
import sys
from copy import deepcopy

import pytest

from slrn import wide_run as job


def test_frozen_plan():
    from eval import wide_screen
    from slrn import wide_train

    assert (
        job.functional_run._digest(job.plan())
        == "274c50a1ee3f689b31fab01bd6282a0f2baefea46219458c8a4d79a3fc3f8c47"
    )
    assert (
        wide_screen._COUNT,
        wide_screen._DATA,
        wide_screen._SLOT_SEED,
        wide_screen._BOOT_SEED,
        wide_screen._DRAWS,
    ) == (1000, 192, 3644, 3645, 10000)
    assert job.plan()["reservations"] == {"preflight": 122880, "fit": 24010752, "screen": 0}
    assert job.plan()["positions_available"] - sum(job.plan()["reservations"].values()) == 301184
    assert len(job.PAIRS) == 3
    for i, seed in enumerate((25, 26, 27)):
        ref, test = wide_train._pair(seed + 100)
        assert (ref, test) == job.SPECS[i * 2 : i * 2 + 2]
        assert (test.name, ref.name) in job.PAIRS.values()
        assert test.beta == 0.1 and test.calibrated and ref.family == "matrix"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, slrn.wide_run, eval.wide_screen; assert 'torch' not in sys.modules",
        ],
        check=True,
    )


def test_pilot_dependency(tmp_path, monkeypatch):
    pilot = {"arm": "Delta-b10-32x16", "init_seed": 11, "gains": [10, 11]}
    probe = {"probe": {"arms": {pilot["arm"]: {"calibration": pilot}}}}
    for stage, source, pin in (("preflight", probe, "PROBE"), ("screen", {}, "SCREEN")):
        folder = tmp_path / stage
        folder.mkdir()
        raw = json.dumps(source).encode()
        (folder / "report.json").write_bytes(raw)
        monkeypatch.setattr(job, pin, hashlib.sha256(raw).hexdigest())
    assert job.pilots(tmp_path) == {name: dict(pilot, arm=name) for name in job.REUSE}
    (tmp_path / "preflight/report.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        job.pilots(tmp_path)


def test_guarded_fit(tmp_path, monkeypatch):
    from slrn import wide_stage as stage

    def stream(seed):
        return {
            "train_sha256": {"977": f"{seed:064x}"},
            "ordered_ids_sha256": {"train": f"{seed + 10:064x}"},
            "train_queries": 45800 + seed,
            "data_seed": seed,
        }

    arms = {
        s.name: {
            "calibration": None,
            "initial_state_sha256": s.name,
            "backbone_sha256": str(s.seed),
            "variant": f"{job.NAMESPACE}/{s.name}",
            "parameters_trainable": 2919168 + 514 * s.calibrated,
        }
        for s in job.SPECS
    }
    probe = {"arms": arms}
    pre = tmp_path / "preflight"
    pre.mkdir()
    (pre / "report.json").write_text(json.dumps({"probe": probe}))
    folder = tmp_path / "fit"
    folder.mkdir()
    (folder / "attempt.json").write_text("{}")
    report = {
        "commit": "test",
        "cpu_sha256": "a" * 64,
        "previous_screen_sha256": job.SCREEN,
        "attempt": {
            "config_sha256": job.functional_run._digest(job.plan()),
            "prior_sha256": "b" * 64,
        },
    }
    seen = []

    def prepare(seed, check):
        seen.append(seed)
        return stream(seed)

    def fake_fit(path, binding, check, *, spec, prepared):
        assert prepared is report["streams"][str(spec.seed + 100)]
        assert binding["data_seed"] == spec.seed + 100
        stem = path / "checkpoint-0977"
        for ext in (".pt", ".started"):
            stem.with_suffix(ext).write_text(spec.name)
        digest = job.guard.checksum
        record = {
            "binding": binding,
            "name": spec.name,
            "variant": arms[spec.name]["variant"],
            "seed": spec.seed,
            "data_seed": spec.seed + 100,
            "updates": 977,
            "positions": 4001792,
            "train_sequences": 7816,
            "train_queries": prepared["train_queries"],
            "training_hashes": prepared["train_sha256"],
            "train_data_hash": prepared["train_sha256"]["977"],
            "stream_sha256": prepared["train_sha256"]["977"],
            "ordered_train_ids_sha256": prepared["ordered_ids_sha256"]["train"],
            "initial_state_sha256": spec.name,
            "parameters_trainable": arms[spec.name]["parameters_trainable"],
            "state_bytes_per_block": [2048, 2048],
            "checkpoint_sha256": digest(stem.with_suffix(".pt")),
            "started_sha256": digest(stem.with_suffix(".started")),
            "steps": [{}] * 977,
        }
        stem.with_suffix(".json").write_text(json.dumps(record))
        stem.with_suffix(".sha256").write_text(digest(stem.with_suffix(".json")))
        return record

    monkeypatch.setattr(stage.wide_train, "batches", prepare)
    monkeypatch.setattr(stage.wide_train, "metadata", lambda prepared: prepared)
    monkeypatch.setattr(stage.wide_train, "fit", fake_fit)
    assert stage._fit(folder, report, probe, lambda: None)
    assert seen == [125, 126, 127]
    report["files"] = job.guard.inventory(folder)
    assert job._fit(folder, report)
    for change in (
        {"train_queries": 1},
        {"train_sha256": stream(126)["train_sha256"]},
        {"data_seed": 126},
        {"ordered_ids_sha256": {"train": "e" * 64}},
    ):
        broken = deepcopy(report)
        broken["streams"]["125"].update(change)
        with pytest.raises(ValueError, match="stream|checkpoint"):
            job._fit(folder, broken)
    report["files"]["junk"] = "invalid"
    with pytest.raises(ValueError, match="inventory"):
        job._fit(folder, report)
