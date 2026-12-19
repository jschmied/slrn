"""Synthetic archives only. No optimizer, device, timing or original evidence."""

import json
from dataclasses import asdict
from io import BytesIO

import pytest
import torch

from eval import cg_k_v2_signal
from eval import shared_controls as controls
from eval.cg_path_inputs import SOURCE
from slrn import budget, checkpoint
from slrn import cg_k_v2_run as job
from slrn.cg_k_run import checksum, inventory
from slrn.cg_k_train import _json, _state_hash
from slrn.cg_k_v2 import CGModel
from slrn.train import digest, write_json
from slrn.training import checkpoint_paths

_ENV = {"host": "synthetic"}
_HASHES = {str(n): digest(n) for n in (245, 971, 1220)}
_ORDER = digest("order")


def check():
    pass


def _checkpoints(folder, name, binding):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(61)
        model = CGModel(name).eval().requires_grad_(False)
    identity = {
        "name": name,
        "variant": model.variant,
        "task": "A-K",
        "permutation": "P1",
        "seed": 61,
        "data_seed": 62,
        "device": "cuda:0",
        "binding": binding,
        "initial_state_sha256": _state_hash(model),
        "parameters_trainable": 2886400,
        "ordered_train_ids_sha256": _ORDER,
        "training_hashes": _HASHES,
    }
    folder.mkdir()
    parent = None
    for start, n in ((0, 245), (245, 971), (971, 1220)):
        state = checkpoint.ResumeState("A-K", 62, n)
        path, meta = checkpoint_paths(folder, n)
        model.key.weight[0, 0] = n / 1000  # distinct snapshots without any fitting
        torch.save(
            {
                "version": "v0.11",
                "state": asdict(state),
                "cursor": state.cursor,
                "positions": state.positions,
                "identity": checkpoint._identity(model, state),
                "model": model.state_dict(),
                "scheduler": {"last_epoch": n},
                "optimizer": {"param_groups": [{"lr": budget.lr_for_update(n + 1)}]},
            },
            path,
        )
        started = meta.with_suffix(".started")
        started.write_bytes(
            _json(dict(identity, start=start, target=n, reserved_positions=(n - start) * 4096))
        )
        fit = {
            "checkpoint_sha256": checksum(path),
            "updates": n,
            "positions": state.positions,
            "state_sha256": _state_hash(model),
            "train_data_hash": _HASHES[str(n)],
        }
        receipt = dict(
            identity,
            **fit,
            cursor=state.cursor,
            train_sequences=state.cursor,
            stream_sha256=_HASHES["1220"],
            steps=list(range(n)),
            started_sha256=checksum(started),
            parent_checkpoint_sha256=parent,
        )
        meta.write_bytes(_json(receipt))
        meta.with_suffix(".sha256").write_text(checksum(meta))
        parent = checksum(path)
    return fit


def _controls(folder, attempt, audit):
    binding = dict(
        audit,
        namespace="cg-k-v2",
        audit_sha256=digest(audit),
        commit=SOURCE,
        attempt_sha256=digest(attempt),
    )
    fits = {n: _checkpoints(folder / n, n, binding) for n in job.CONTROLS}
    attention = {}
    for step in (245, 971, 1220):
        path = folder / "T0" / f"attention-{step}.jsonl"
        path.write_text("row")
        attention[str(step)] = {
            "step": step,
            "histories": 128,
            "all": {"queries": 1024},
            "input_sha256": "same",
            "rows_sha256": checksum(path),
        }
    locked = folder / "controls" / "validation.json"
    locked.parent.mkdir()
    locked.write_text("lock")
    reports = {}
    for n in job.CONTROLS:
        path = locked.parent / n / "report.json"
        path.parent.mkdir()
        path.write_text(n)
        reports[n] = checksum(path)
    result = {
        "validation": {
            n: {"split": s, "n": 16, "accuracy": 0.9, "passed": True}
            for n, s in (("T0", "far"), ("T1", "near"))
        },
        "validation_sha256": checksum(locked),
        "report_sha256": reports,
        "controls": {"issues": []},
        "passed": True,
    }
    return {"fits": fits, "attention": attention, "controls": result}


def _signal(folder):
    signals, fits = {}, {}
    for name in job.MEMORY:
        d = folder / name
        d.mkdir()
        path, _ = checkpoint_paths(d, 245)
        path.write_text("fixture")
        fits[name] = {"updates": 245, "positions": 245 * 4096, "checkpoint_sha256": checksum(path)}
        rows = d / "signal.jsonl"
        rows.write_text("rows")
        cell = {
            "histories": 128,
            "input_sha256": "paired",
            "gains": 0,
            "unity": {"blocks": [{"median": 1 if name == "M0" else 0.001}] * 2},
        }
        signals[name] = {
            "name": name,
            "rows_sha256": checksum(rows),
            "cells": {f"{s}/{n}": cell for s in ("near", "far") for n in (1, 4, 16)},
        }
    return {"signals": signals, "decision": cg_k_v2_signal.decide(signals), "fits": fits}


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    root = tmp_path_factory.mktemp("v2")
    audit = {"train_sha256": _HASHES, "ordered_ids_sha256": {"train": _ORDER}}
    pins = {}
    prior = None
    for stage in ("preflight", "controls", "signal"):
        d = root / stage
        d.mkdir()
        attempt = {
            "stage": stage,
            "reserved_positions": job.LIMITS[stage][2],
            "prior_sha256": prior,
        }
        write_json(d / "attempt.json", attempt)
        if stage == "preflight":
            write_json(d / "audit.json", audit)
            fields = {
                "probe": {
                    "passed": True,
                    "init_seed": 61,
                    "data_seed": 62,
                    "reserved_positions": 122880,
                    "max_total_positions": 30105600,
                    "arms": {
                        n: {
                            "variant": f"cg-k-v2/{n}",
                            "fixture_positions": 1,
                            "training": {"exact_resume": True},
                        }
                        for n in job.MEMORY + job.CONTROLS
                    },
                }
            }
        elif stage == "controls":
            fields = _controls(d, attempt, audit)
        else:
            fields = _signal(d)
        record = dict(
            fields,
            attempt=attempt,
            audit_sha256=digest(audit),
            namespace="cg-k-v2",
            environment=_ENV,
            commit=SOURCE,
            reserved_total=job.reserved(stage),
            passed=stage != "signal",
            files=inventory(d),
        )
        write_json(d / "candidate.json", record)
        write_json(d / "report.json", dict(record, elapsed_s=1))
        pins[stage] = prior = checksum(d / "report.json")
    return root, pins, audit


@pytest.fixture
def cpu(archive, monkeypatch):
    root, pins, audit = archive
    monkeypatch.setattr(controls, "_REPORTS", dict(pins))
    monkeypatch.setattr(controls, "_DEVICE", "cpu")
    monkeypatch.setattr(controls, "_environment", lambda: _ENV)
    monkeypatch.setattr(job, "AUDIT", digest(audit))
    return root


def test_archive_all_six_authenticated_without_rng_restore(cpu, monkeypatch):
    load = torch.load
    calls = []

    def checked(data, *, weights_only, map_location):
        assert weights_only and map_location == "cpu" and isinstance(data, BytesIO)
        saved = load(data, weights_only=True, map_location="cpu")
        calls.append((saved["identity"][1], saved["state"]["updates"]))
        return saved

    monkeypatch.setattr(torch, "load", checked)
    before = torch.get_rng_state()
    summary = controls.verify_archive(cpu, check)
    assert torch.equal(before, torch.get_rng_state())
    assert summary["reports"] == controls._REPORTS
    assert calls == [(f"cg-k-v2/{n}", s) for n in job.CONTROLS for s in (245, 971, 1220)]
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary


@pytest.mark.parametrize("fault", ["pin", "environment", "old", "signal", "candidate", "symlink"])
def test_inventory_before_decode(cpu, monkeypatch, fault):
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("decoded before verification"))
    if fault == "pin":
        monkeypatch.setitem(controls._REPORTS, "controls", "wrong")
    if fault == "environment":
        monkeypatch.setattr(controls, "_environment", lambda: {"host": "wrong"})
    if fault == "symlink":
        link = cpu / "controls" / "extra"
        link.symlink_to(cpu / "controls" / "T0")
    paths = {
        "old": "controls/T1/checkpoint-0245.pt",
        "signal": "signal/D0/checkpoint-0245.pt",
        "candidate": "controls/candidate.json",
    }
    if fault in paths:
        path = cpu / paths[fault]
        original = path.read_bytes()
        path.write_bytes(b"tampered")
    try:
        with pytest.raises(ValueError):
            controls.verify_archive(cpu, check)
    finally:
        if fault in paths:
            path.write_bytes(original)
        if fault == "symlink":
            link.unlink()


@pytest.mark.parametrize("fault", ["identity", "progress", "dtype", "nonfinite", "state"])
def test_payload_rejected(cpu, fault):
    path, meta = checkpoint_paths(cpu / "controls" / "T0", 1220)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    record = json.loads(meta.read_bytes())
    if fault == "identity":
        saved["identity"] = ("A-K", "cg-k-v2/T1", "P1")
    if fault == "progress":
        saved["scheduler"]["last_epoch"] -= 1
    if fault == "dtype":
        saved["model"]["key.weight"] = saved["model"]["key.weight"].double()
    if fault == "nonfinite":
        saved["model"]["key.weight"][0, 0] = float("nan")
    if fault == "state":
        saved["model"]["key.weight"][0, 0] += 1
    buf = BytesIO()
    torch.save(saved, buf)
    with pytest.raises(ValueError):
        controls._load(
            CGModel("T0"), buf.getvalue(), checkpoint.ResumeState("A-K", 62, 1220), record
        )


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    from hashlib import sha256
    from itertools import product

    from data import manifests
    from data.synthetic import LOADS, _events
    from eval.frozen import recipes

    inputs, records = {}, {}
    ordered = {"train": _ORDER}
    for recipe in recipes("A-K", 82, 1):
        name = recipe["name"]
        key = "validation" if name == "A-K" else name
        grid = (LOADS, ("near", "far")) if name == "A-K" else manifests.AK_CELLS[name]
        inputs[key] = cases = []
        for n, split in product(*grid):
            lag = {"near": 8, "far": 128, "boundary1": 32, "boundary2": 64}[split]
            writes = {i: (i, 7) for i in range(n)}
            questions = {i + lag: i for i in range(max(n - 8, 0), n)}
            cases.append(
                manifests.Case(
                    f"{name}/{split}/{n}",
                    _events(512, writes, questions, split),
                    source=name,
                    phase=recipe["phase"],
                )
            )
        records[key] = {
            "recipe": recipe,
            "histories": len(cases),
            "sha256": sha256(b"".join(map(manifests.fingerprint, cases))).hexdigest(),
        }
        ordered[key] = sha256("".join(c.case_id for c in cases).encode()).hexdigest()

    def fixture(name, *, seed, count, phase):
        assert (seed, count) == (82, 1000)
        if phase == "screening":
            lock = json.loads((tmp_path / "controls/validation.json").read_bytes())
            assert lock["passed"] and set(lock["reports"]) == {"T0", "T1"}
        return iter(inputs["validation" if name == "A-K" else name])

    monkeypatch.setattr(controls, "_COUNT", 1)
    monkeypatch.setattr(manifests, "iter_cases", fixture)
    return {
        "namespace": "ak-shared-32x12-v1",
        "data_seed": 82,
        "train_sha256": dict(_HASHES),
        "prior_receipt_sha256": {"62": job.AUDIT},
        "ordered_ids_sha256": ordered,
        "manifests": records,
    }


@pytest.mark.parametrize("screen", [False, True])
def test_rescore_locks_validation_and_keeps_v2_gates(cpu, fresh, tmp_path, monkeypatch, screen):
    from eval import decision
    from slrn.cg_k_stage import check_streams

    if screen:
        # Exercise the locked screening branch on tiny untrained fixtures.
        monkeypatch.setattr(decision, "CONTROL_TARGET", 0.0)
    result = controls.rescore(cpu, tmp_path, fresh, check)
    assert ("controls" in result) is screen
    assert not result["passed"]
    assert result["archive"] == controls.verify_archive(cpu, check)
    check_streams(result, fresh)
    lock = json.loads((tmp_path / "controls/validation.json").read_bytes())
    for name in job.CONTROLS:
        assert lock["reports"][name]["variant"] == f"cg-k-v2/{name}"
        assert (tmp_path / "controls" / name / "paired.jsonl").exists() is screen
    if screen:
        assert "fewer than 1000 paired queries per screening bin" in result["controls"]["issues"]
    assert not list(tmp_path.rglob("attention-*"))


@pytest.mark.parametrize("fault", ["seed", "order", "prefix", "prior"])
def test_audit_before_decode(cpu, fresh, tmp_path, monkeypatch, fault):
    if fault == "seed":
        fresh["data_seed"] = 62
    if fault == "order":
        fresh["ordered_ids_sha256"]["train"] = "reversed"
    if fault == "prefix":
        fresh["train_sha256"]["971"] = "changed"
    if fault == "prior":
        fresh["prior_receipt_sha256"]["62"] = "changed"
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("decoded before audit"))
    with pytest.raises(ValueError, match="audit|training stream"):
        controls.rescore(cpu, tmp_path, fresh, check)


@pytest.mark.parametrize("fault", ["model", "archive"])
def test_recheck_at_exit(cpu, fresh, tmp_path, monkeypatch, fault):
    from eval import cg_k_controls

    extra = cpu / "signal" / "changed"

    def change(models, *args, **kwargs):
        assert all(
            not m.training and not any(p.requires_grad for p in m.parameters())
            for m in models.values()
        )
        if fault == "archive":
            extra.write_text("changed")
        else:
            models["T1"].key.weight[0, 0] += 1
        return {
            "passed": False,
            **{
                k: {"validation": fresh[k]["validation"]}
                for k in ("manifests", "ordered_ids_sha256")
            },
        }

    monkeypatch.setattr(cg_k_controls, "_run", change)
    try:
        with pytest.raises(ValueError, match="stage evidence|frozen control"):
            controls.rescore(cpu, tmp_path, fresh, check)
    finally:
        extra.unlink(missing_ok=True)
