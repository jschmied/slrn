"""Handcrafted CPU fixtures only. Replace the entire device measurement boundary."""

import json
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256

import pytest
import torch

from data.manifests import Case
from data.synthetic import _events
from eval import cg_k_signal as signal_v1
from eval import cg_k_v2_signal as signal
from slrn import cg_k
from slrn import cg_k_preflight as shared
from slrn import cg_k_v2_preflight as probe
from slrn.cg_k_v2 import ARMS, NAMESPACE, CGModel


def _check():
    pass


@pytest.fixture
def cpu(monkeypatch):
    def measure(fn):
        return fn(), {"seconds": 0.5, "peak_allocated_bytes": 100, "peak_reserved_bytes": 128}

    monkeypatch.setattr(shared, "_DEVICE", "cpu")
    monkeypatch.setattr(shared, "_measure", measure)
    monkeypatch.setattr(shared.cg_k_train, "_batches", lambda *_: pytest.fail("training stream"))


def test_six_matched_arms(tmp_path, cpu, monkeypatch):
    assert NAMESPACE == "cg-k-v2" and ARMS == ("C2-0", "Q4-0", "D0", "M0", "T0", "T1")
    assert issubclass(CGModel, cg_k.CGModel)
    save = shared.save_checkpoint
    checkpoints = []

    def record(stream, model, opt, scheduler, state):
        checkpoints.append((model.variant, state.seed, state.cursor))
        assert not any(hasattr(b, "read_gain") for b in model.blocks)
        save(stream, model, opt, scheduler, state)

    monkeypatch.setattr(shared, "save_checkpoint", record)
    report = probe.preflight(tmp_path, _check)
    assert report["passed"], report.get("error")
    assert not list(tmp_path.iterdir())
    assert tuple(report["arms"]) == ARMS
    assert (report["init_seed"], report["data_seed"]) == (61, 62)
    assert report["position_limit_per_arm"] == 5 * 4096
    assert report["reserved_positions"] == 122_880
    assert report["fitting_positions"] == 6 * 1220 * 4096
    assert report["max_total_positions"] == 30_105_600
    assert checkpoints == [(f"cg-k-v2/{name}", 62, 8) for name in ARMS]
    for name, row in report["arms"].items():
        assert row["variant"] == f"cg-k-v2/{name}"
        assert row["fixture_positions"] == 4 * 4096 + 1024 + 85 + (34 if name in ARMS[:2] else 0)
        assert row["fixture_positions"] <= report["position_limit_per_arm"]
        train = row["training"]
        assert train["exact_resume"] and row["parity"]["gradients"]
        for n in (245, 971, 1220):
            assert train[f"projected_{n}_seconds"] == n * 0.5
        if name in ("C2-0", "Q4-0", "D0"):
            assert row["theta"] == [0] * 16


@pytest.mark.parametrize("name", sorted(set(cg_k.ARMS) - set(ARMS)))
def test_excluded_arms(name):
    with pytest.raises(ValueError, match=name):
        CGModel(name)


@pytest.mark.parametrize("fault", ["namespace", "parameter"])
def test_preflight_rejects_drift_before_forward(tmp_path, cpu, monkeypatch, fault):
    def drift(name, check):
        assert torch.initial_seed() == 61
        if fault == "namespace":
            return cg_k.CGModel(name, check=check)
        model = CGModel(name, check=check)
        with torch.no_grad():
            model.blocks[1].memory.U_k2.weight[0, 0].add_(1e-7)
        return model

    monkeypatch.setattr(probe, "CGModel", drift)
    monkeypatch.setattr(shared, "_parity", lambda *_: pytest.fail("ran parity after drift"))
    report = probe.preflight(tmp_path, _check)
    assert not report["passed"] and report["failed_arm"] == "C2-0" and report["error"]


def test_preflight_rejects_arm_reordering(tmp_path, cpu, monkeypatch):
    monkeypatch.setattr(probe, "ARMS", ARMS[::-1])
    with pytest.raises(ValueError, match="budget"):
        probe.preflight(tmp_path, _check)


def _cases():
    for split in ("near", "far"):
        for n in (1, 4, 16):
            writes = {i: (i + 1, i + 17) for i in range(n)}
            t = n + (1 if split == "near" else 128)
            sample = _events(t + 1, writes, {t: n - 1}, split)
            yield Case(f"{split}/{n}", sample, source="A-K", phase="validation")


def test_selection_order_and_validation_only():
    cases = list(_cases())
    source = (replace(c, case_id=f"{c.case_id}/{i}") for i in range(129) for c in cases)
    groups = signal._select(source, _check)
    assert list(groups) == [c.case_id for c in cases]
    for cell, group in groups.items():
        assert [c.case_id for c in group] == [f"{cell}/{i}" for i in range(128)]
    with pytest.raises(ValueError, match="duplicate"):
        signal._select([cases[0], cases[0]], _check)
    with pytest.raises(ValueError, match="validation"):
        signal._select([replace(cases[0], phase="screening")], _check)


@pytest.mark.parametrize("name", ARMS[:4])
def test_unity_and_eval_only_replay(tmp_path, monkeypatch, name):
    monkeypatch.setattr(signal_v1, "_COUNT", 1)
    torch.manual_seed(61)
    model = CGModel(name)
    selected = list(_cases())
    before = deepcopy(model.state_dict())
    summaries = []
    for milestone in (245, 1220):
        path = tmp_path / str(milestone)
        path.mkdir()
        summary = signal.measure(model, selected, path, _check)
        summaries.append(summary)
        data = (path / "signal.jsonl").read_bytes()
        assert sha256(data).hexdigest() == summary["rows_sha256"]
        rows = [json.loads(line) for line in data.splitlines()]
        assert [r["case_id"] for r in rows] == [c.case_id for c in selected]
        for row in rows:
            for i, block in enumerate(row["unity"]["blocks"]):
                assert row["amplified"]["blocks"][i]["read_rms"] == 256 * block["read_rms"]
        assert model.training and not any(hasattr(b, "read_gain") for b in model.blocks)
        torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)
        with pytest.raises(FileExistsError):
            signal.measure(model, selected, path, _check)
    assert summaries[0] == summaries[1]


def test_interrupted_amplification_restores_ungained_training(tmp_path, monkeypatch):
    monkeypatch.setattr(signal_v1, "_COUNT", 1)
    model = CGModel("Q4-0")

    def check():
        if getattr(model.blocks[0], "read_gain", None) == 256:
            assert not model.training and not torch.is_grad_enabled()
            raise TimeoutError("interrupted replay")

    with pytest.raises(TimeoutError, match="interrupted replay"):
        signal.measure(model, _cases(), tmp_path, check)
    assert model.training and not any(hasattr(b, "read_gain") for b in model.blocks)


def test_signal_rejects_wrong_protocol_or_control(tmp_path):
    for model in (cg_k.CGModel("D0"), CGModel("T1"), CGModel("T0")):
        with pytest.raises(ValueError, match="memory arm"):
            signal.measure(model, [], tmp_path, _check)
    assert not list(tmp_path.iterdir())


def test_stop_requires_both_primary_arms_weak_in_both_blocks():
    def cell(name, key):
        weak = name in ("C2-0", "Q4-0") and key == "far/1"
        return {
            "histories": 128,
            "input_sha256": key,
            "unity": {"blocks": [{"median": x} for x in ((0.009, 0.019) if weak else (1, 2))]},
            "gains": 1,
        }

    summaries = {
        name: {"name": name, "cells": {c.case_id: cell(name, c.case_id) for c in _cases()}}
        for name in ARMS[:4]
    }
    result = signal.decide(summaries)
    assert result["stop"] and all(result["isolated_rescue"].values())
    assert result["weak"] == {"C2-0": True, "Q4-0": True, "D0": False, "M0": False}
    for name in ("C2-0", "Q4-0"):
        for i in (0, 1):
            changed = deepcopy(summaries)
            changed[name]["cells"]["far/1"]["unity"]["blocks"][i]["median"] = 0.01 * (i + 1)
            assert not signal.decide(changed)["stop"]
    with pytest.raises(ValueError, match="four"):
        signal.decide({**summaries, "M0-d": {}})
    reference = summaries["M0"]["cells"]["far/1"]
    reference["unity"]["blocks"][0]["median"] = 0
    with pytest.raises(ValueError, match="zero M0"):
        signal.decide(summaries)
    reference["input_sha256"] = "changed"
    with pytest.raises(ValueError, match="unmatched"):
        signal.decide(summaries)
