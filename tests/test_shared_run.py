"""No device required. Exercise the archive boundary, stage receipts and all stop paths."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from eval.shared_signal_decision import CELLS, decide
from slrn import shared_run as job
from slrn import shared_stage as worker
from slrn.cg_k_run import checksum, inventory
from slrn.train import write_json


def _probe():
    return {
        "passed": True,
        "init_seed": 61,
        "data_seed": 62,
        "reserved_positions": 81920,
        "max_total_positions": 10076160,
        "arms": {
            name: {
                "variant": f"{job.NAMESPACE}/{name}",
                "fixture_positions": 20480,
                "training": {"seconds": 0.1, "exact_resume": True},
                "eval_forward": {"seconds": 0.01},
            }
            for name in (*job.MEMORY, *job.CONTROLS)
        },
    }


def test_parent_and_charges():
    subprocess.run(
        [sys.executable, "-c", "import sys, slrn.shared_run; assert 'torch' not in sys.modules"],
        check=True,
    )
    assert [job.reserved(s) for s in job.STAGES] == [81920, 81920, 2088960, 10076160]
    assert 17709568 - job.reserved("final") == 7633408
    probe = _probe()
    assert job.forecast("controls", probe) == {"T0": 57.5, "T1": 61.25}
    assert job.forecast("signal", probe)["M0"] == pytest.approx(24.5 + 2304 * 0.01 / 8)
    assert set(job.forecast("final", probe)) == {"S32", "M0"}
    probe["arms"]["M0"]["training"]["exact_resume"] = False
    with pytest.raises(ValueError, match="fixture"):
        job._probe(probe, True)
    probe["arms"]["T0"]["training"]["seconds"] = float("nan")
    with pytest.raises(ValueError, match="timing"):
        job.forecast("controls", probe)


def test_refuse_overlap_and_short_allocation(tmp_path):
    old = tmp_path / "v2"
    old.mkdir()
    args = SimpleNamespace(
        v2_root=old,
        stage="preflight",
        remaining_seconds=1,
        dispatcher_id="fixture",
        prior_sha256=None,
    )
    link = tmp_path / "linked"
    link.symlink_to(old, target_is_directory=True)
    for args.root in (old, tmp_path, old / "new", link):
        with pytest.raises(ValueError, match="separate"):
            job.dispatch(args)
    args.root = tmp_path / "fresh"
    with pytest.raises(TimeoutError):
        job.dispatch(args)
    assert not args.root.exists()


def _base(root, stage, prior):
    folder = root / stage
    folder.mkdir()
    attempt = {
        "stage": stage,
        "dispatcher": stage,
        "prior_sha256": prior,
        "reserved_positions": job.LIMITS[stage][2],
    }
    write_json(folder / "attempt.json", attempt)
    return folder, {
        "attempt": attempt,
        "passed": True,
        "audit_sha256": job.AUDIT,
        "commit": "source",
        "reserved_total": job.reserved(stage),
        "namespace": job.NAMESPACE,
        "environment": {},
        "archive": {
            "reports": job._REPORTS,
            "environment": {},
            "train_sha256": dict.fromkeys(("245", "971", "1220"), "hash"),
        },
    }


def _control(folder, r, good):
    path = folder / "controls"
    path.mkdir()
    validation = {
        "T0": {"split": "far", "n": 16, "accuracy": 0.9 if good else 0.89, "passed": good},
        "T1": {"split": "near", "n": 16, "accuracy": 1.0, "passed": True},
    }
    write_json(path / "validation.json", {"validation": validation, "passed": good})
    result = {
        "passed": good,
        "validation": validation,
        "validation_sha256": checksum(path / "validation.json"),
    }
    if good:
        result.update(controls={"issues": []}, report_sha256={})
        for name in job.CONTROLS:
            (path / name).mkdir()
            write_json(path / name / "report.json", {})
            result["report_sha256"][name] = checksum(path / name / "report.json")
    write_json(path / "decision.json", result)
    r.update(controls=dict(result, archive=r["archive"]), passed=good)


def _screen(folder, r):
    path = folder / "screen"
    path.mkdir()
    write_json(path / "validation.json", {})
    for arm in job.MEMORY:
        (path / arm).mkdir()
        for file in ("report.json", "paired.jsonl", "probe.json"):
            (path / arm / file).write_bytes(b"{}")
    screen = {
        "files_sha256": inventory(path),
        "gates": {
            "leakage": True,
            "isolated": True,
            "primary": False,
            "exchange": True,
            "near": True,
        },
        "flag_followup": False,
    }
    write_json(path / "decision.json", screen)
    r["screen"] = dict(screen, decision_sha256=checksum(path / "decision.json"))


def _memory(folder, r, good):
    r.update(fits={}, signals={})
    final = folder.name == "final"
    for arm in job.MEMORY:
        path = folder / arm
        path.mkdir()
        for target in [971, 1220] if final else [245]:
            prefix = path / f"checkpoint-{target:04d}"
            prefix.with_suffix(".pt").write_bytes(b"fixture")
            record = {
                "name": arm,
                "variant": job.NAMESPACE + "/" + arm,
                "updates": target,
                "positions": 4096 * target,
                "binding": {"audit_sha256": job.AUDIT, "commit": r["commit"]},
                "train_data_hash": "hash",
                "checkpoint_sha256": checksum(prefix.with_suffix(".pt")),
                "state_bytes_per_block": [1536, 0] if arm == "S32" else [1024, 1024],
                "kv_and_position_bytes_per_block": [33024, 33024],
            }
            write_json(prefix.with_suffix(".json"), record)
        r["fits"][arm] = record
        (path / "signal.jsonl").write_bytes(b"{}")
        r["signals"][arm] = {
            "name": arm,
            "rows_file": "signal.jsonl",
            "rows": 768,
            "rows_sha256": checksum(path / "signal.jsonl"),
            "cells": {
                c: {
                    "histories": 128,
                    "input_sha256": "a" * 64,
                    "mean_rank": 4.0,
                    "rank_sum": 512,
                    "strict_hits": 32 if good or arm == "M0" else 31,
                    "full_hits": 55,
                    "blocks": [{"read_rms_median": 0.1, "local_rms_median": 1.0}] * 2,
                }
                for c in CELLS
            },
        }
    if final:
        _screen(folder, r)
    else:
        r.update(decision=decide(r["signals"]), passed=good)


def _receipt(root, stage, prior=None, good=True):
    folder, r = _base(root, stage, prior)
    if stage == "preflight":
        r["probe"] = _probe()
    elif stage == "controls":
        _control(folder, r, good)
    else:
        _memory(folder, r, good)
    r["files"] = inventory(folder)
    job.validate(folder, r, r["attempt"])
    write_json(folder / "report.json", r)
    return checksum(folder / "report.json"), r


def test_chain_and_negative_scientific_result(tmp_path):
    prior = None
    for stage in job.STAGES:
        records = job.prior(tmp_path, stage, prior)
        assert len(records) == job.STAGES.index(stage)
        prior, r = _receipt(tmp_path, stage, prior)
    assert r["passed"] and not r["screen"]["flag_followup"]
    r["screen"]["flag_followup"] = True
    with pytest.raises(ValueError, match="final screen"):
        job.validate(tmp_path / "final", r, r["attempt"])
    (tmp_path / "signal/S32/checkpoint-0245.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="evidence"):
        job.prior(tmp_path, "final", r["attempt"]["prior_sha256"])


@pytest.mark.parametrize("stage", ["controls", "signal"])
def test_failed_gate_cannot_be_promoted(tmp_path, stage):
    prior = None
    for earlier in job.STAGES[: job.STAGES.index(stage)]:
        prior, _ = _receipt(tmp_path, earlier, prior)
    prior, r = _receipt(tmp_path, stage, prior, good=False)
    assert r["passed"] is False
    next_stage = job.STAGES[job.STAGES.index(stage) + 1]
    with pytest.raises(ValueError, match="did not pass"):
        job.prior(tmp_path, next_stage, prior)
    r["passed"] = True
    with pytest.raises(ValueError, match="inconsistent"):
        job.validate(tmp_path / stage, r, r["attempt"])


def test_signal_binding_survives_continuation(tmp_path, monkeypatch):
    folder, r = _base(tmp_path, "final", "signal report digest")
    r["attempt"]["device_forecast"] = dict.fromkeys(job.MEMORY, 200)
    audit = {"train_sha256": {}, "ordered_ids_sha256": {}}
    signal = {
        "attempt": {"stage": "signal", "prior_sha256": "control report digest"},
        "signals": {},
    }
    records = {"signal": signal, "preflight": {"probe": _probe()}}
    monkeypatch.setattr(worker, "signal_inputs", lambda *a, **k: [])
    monkeypatch.setattr(worker.training, "prepare_batches", lambda *a: {971: None, 1220: None})
    monkeypatch.setattr(worker, "_state_hash", lambda model: "same")

    def fit(name, path, report, binding, batches, check):
        assert binding["attempt_sha256"] == worker.digest(signal["attempt"])
        assert binding["controls_sha256"] == "control report digest"
        report["fits"][name] = {"state_sha256": "same"}
        return name

    monkeypatch.setattr(worker, "_fit", fit)
    for name in job.MEMORY:
        signal["signals"][name] = {"cells": {"far/1": {"input_sha256": "first"}}}
    monkeypatch.setattr(
        worker.shared_signal,
        "measure",
        lambda *a: {"cells": {"far/1": {"input_sha256": "different"}}},
    )
    with pytest.raises(ValueError, match="inputs changed"):
        worker._memory(folder, r, audit, records, lambda *a: None)
    assert not (folder / "screen").exists()
