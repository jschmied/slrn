"""Exercise the guarded v2 chain on synthetic receipts without training or CUDA."""

import json
from unittest.mock import Mock

import pytest

from slrn import cg_k_v2_run as job
from slrn import cg_k_v2_stage as worker
from slrn.cg_k_run import checksum, inventory
from slrn.train import write_json
from slrn.training import checkpoint_paths


def _probe():
    return {
        "passed": True,
        "init_seed": 61,
        "data_seed": 62,
        "reserved_positions": 122880,
        "max_total_positions": 30105600,
        "arms": {
            n: {
                "variant": "cg-k-v2/" + n,
                "fixture_positions": 20480,
                "training": {"seconds": 0.01, "exact_resume": True},
                "eval_forward": {"seconds": 0.001},
            }
            for n in job.MEMORY + job.CONTROLS
        },
    }


def test_budget_and_forecast():
    assert [job.reserved(s) for s in job.STAGES] == [122880, 10117120, 14131200, 30105600]
    probe = _probe()
    assert job.forecast("controls", probe)["T0"] == pytest.approx(12.2 + 46384 * 0.001 / 8)
    assert job.forecast("final", probe)["M0"] == pytest.approx(9.75 + 58304 * 0.001 / 8)
    probe["arms"]["M0"]["fixture_positions"] += 1
    with pytest.raises(ValueError, match="fixture"):
        job._probe(probe, True)
    probe["arms"]["T0"]["training"]["seconds"] = float("nan")
    with pytest.raises(ValueError, match="timing"):
        job.forecast("controls", probe)


@pytest.fixture
def chain(tmp_path, monkeypatch):
    root = tmp_path / "private"
    audit = {
        "train_sha256": {str(k): str(k) for k in (245, 971, 1220)},
        "manifests": {"validation": "paired"},
        "ordered_ids_sha256": {"validation": "same"},
    }
    settings = {"accuracy": 0.9, "weak": False, "leakage": True}
    calls = []

    def fit(name, path, binding, target, check, *, prepared, signal_root=None):
        stage = path.parent.name
        assert prepared == target
        if stage == "final":
            assert signal_root == root / "signal" / name
            assert binding["attempt_sha256"] == worker.digest(
                json.loads((root / "signal" / "attempt.json").read_bytes())
            )
        else:
            assert signal_root is None
        calls.append((stage, name, target))
        weights, meta = checkpoint_paths(path, target)
        weights.write_text(name + str(target))
        record = dict.fromkeys(worker._FIELDS, 0)
        record.update(
            updates=target,
            positions=target * 4096,
            train_data_hash=str(target),
            checkpoint_sha256=checksum(weights),
        )
        write_json(meta, record)
        return Mock(name=name), record

    def attention(model, target, path, check):
        f = path / f"attention-{target}.jsonl"
        f.write_text("row")
        return {
            "step": target,
            "histories": 128,
            "all": {"queries": 1024},
            "unique": {"all_heads_top1_ge_90": True},
            "input_sha256": "same",
            "rows_sha256": checksum(f),
        }

    def control(models, folder, check):
        d = folder / "controls"
        d.mkdir()
        acc = settings["accuracy"]
        lock = d / "validation.json"
        lock.write_text("locked")
        result = {
            "passed": acc >= 0.9,
            "validation_sha256": checksum(lock),
            "validation": {
                k: {"n": 16, "split": s, "accuracy": acc, "passed": acc >= 0.9}
                for k, s in zip(job.CONTROLS, ("far", "near"), strict=True)
            },
            "manifests": audit["manifests"],
            "ordered_ids_sha256": audit["ordered_ids_sha256"],
        }
        if result["passed"]:
            result.update(controls={"issues": []}, report_sha256={})
            for name in job.CONTROLS:
                (d / name).mkdir()
                f = d / name / "report.json"
                f.write_text(name)
                result["report_sha256"][name] = checksum(f)
        return result

    def measure(model, selected, path, check):
        f = path / "signal.jsonl"
        f.write_text("row")
        value = 1 if path.name == "M0" else (0.009 if settings["weak"] else 0.01)
        cell = {
            "input_sha256": "same",
            "histories": 128,
            "gains": 1,
            "unity": {"blocks": [{"median": value}] * 2},
        }
        return {
            "name": path.name,
            "rows_sha256": checksum(f),
            "cells": {f"{s}/{n}": cell for s in ("far", "near") for n in (1, 4, 16)},
        }

    def screen(models, folder, audit, check):
        d = folder / "screen"
        d.mkdir()
        (d / "validation.json").write_text("locked")
        for arm in models:
            (d / arm).mkdir()
            (d / arm / "report.json").write_text(arm)
            (d / arm / "paired.jsonl").write_text("rows")
        files = inventory(d)
        f = d / "decision.json"
        f.write_text("negative")
        return {
            "decision_sha256": checksum(f),
            "files_sha256": files,
            "flag_followup": False,
            "gates": {
                "primary": False,
                "isolated": True,
                "near": True,
                "exchange": True,
                "leakage": settings["leakage"],
            },
        }

    monkeypatch.setattr(worker.training, "fit", fit)
    monkeypatch.setattr(worker.training, "_state_hash", lambda m: 0)
    monkeypatch.setattr(
        worker.training, "prepare_batches", lambda t, c: {k: k for k in (245, 971, 1220) if k <= t}
    )
    monkeypatch.setattr(worker.attention, "measure", attention)
    monkeypatch.setattr(worker, "signal_inputs", lambda *a, **kw: [])
    monkeypatch.setattr(worker, "controls", control)
    monkeypatch.setattr(worker.signal, "measure", measure)
    monkeypatch.setattr(worker.final, "evaluate", screen)
    root.mkdir()

    def run(stage, sha=None):
        records = job.prior(root, stage, sha)
        folder = root / stage
        folder.mkdir()
        attempt = {
            "stage": stage,
            "prior_sha256": sha,
            "reserved_positions": job.LIMITS[stage][2],
            "device_forecast": job.forecast(stage, _probe()) if records else {},
        }
        write_json(folder / "attempt.json", attempt)
        r = {
            "commit": "abc",
            "audit_sha256": job.AUDIT,
            "namespace": "cg-k-v2",
            "attempt": attempt,
            "reserved_total": job.reserved(stage),
            "passed": True,
        }
        if records:
            r["passed"] = worker._stage_fit(folder, r, audit, records, lambda cost=0: None)
        else:
            r["probe"] = _probe()
        r["files"] = inventory(folder)
        job.validate(folder, r, attempt)
        write_json(folder / "report.json", r)
        return checksum(folder / "report.json"), r

    return root, run, settings, calls


@pytest.mark.parametrize("leakage_ok", [True, False])
def test_guarded_chain(chain, leakage_ok):
    root, run, settings, calls = chain
    settings["leakage"] = leakage_ok
    sha = None
    for stage in job.STAGES:
        sha, r = run(stage, sha)
    assert r["passed"] is leakage_ok and not r["screen"]["flag_followup"]
    assert calls == [
        (stage, n, t)
        for stage, names, steps in (
            ("controls", job.CONTROLS, (245, 971, 1220)),
            ("signal", job.MEMORY, (245,)),
            ("final", job.MEMORY, (971, 1220)),
        )
        for n in names
        for t in steps
    ]
    r["screen"]["decision_sha256"] = "altered"
    with pytest.raises(ValueError, match="screen"):
        job.validate(root / "final", r, r["attempt"])


def test_control_miss_and_prior_chain(chain):
    root, run, settings, _ = chain
    settings["accuracy"] = 0.899
    p, _ = run("preflight")
    with pytest.raises(ValueError, match="checksum"):
        run("controls", "wrong")
    c, r = run("controls", p)
    assert not r["passed"] and r["attention"]["1220"]["rank_alone_insufficient"]
    with pytest.raises(ValueError, match="did not pass"):
        run("signal", c)
    r["controls"]["validation"]["T0"]["passed"] = True
    with pytest.raises(ValueError, match="validation"):
        job.validate(root / "controls", r, r["attempt"])


def test_signal_stop_and_tamper(chain):
    root, run, settings, _ = chain
    p, _ = run("preflight")
    c, _ = run("controls", p)
    settings["weak"] = True
    s, r = run("signal", c)
    assert not r["passed"]
    with pytest.raises(ValueError, match="did not pass"):
        run("final", s)
    r["decision"]["weak"]["Q4-0"] = False
    with pytest.raises(ValueError, match="weak"):
        job.validate(root / "signal", r, r["attempt"])
    (root / "controls" / "T0" / "attention-971.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="evidence"):
        job.prior(root, "signal", c)
