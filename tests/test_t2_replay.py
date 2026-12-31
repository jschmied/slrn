import json
from copy import deepcopy

import pytest
import torch

from slrn import frozen_study as fs
from slrn import i035d as d
from slrn import orth_validation as val
from slrn import t2_inference as engine
from slrn import t2_replay as replay


def test_receipt_requires_full_grid_and_live_pins(tmp_path):
    original = json.loads(engine.ARCHIVE.read_bytes())
    sig = original["identity"]
    cells = {
        key: {
            "passed": c["pass"]["structured"],
            "paths": c["paths"],
            "maxima": c["maxima"],
            "distinguishability": c["distinguishability"],
            "metrics": {str(i): c["metrics"][str(i)]["structured"] for i in engine.DEPTHS},
        }
        for key, c in original["cells"].items()
        if key.startswith(val.T2 + "/")
    }
    receipt = {
        "schema": engine.SCHEMA,
        "mode": "formal",
        "complete": True,
        "passed": True,
        "dispatcher": "unit",
        "controls_passed": True,
        "accuracy_sha256": engine.DIGEST,
        "identity": sig,
        "cells": cells,
    }
    path = tmp_path / "fixture.json"

    def accept(r):
        path.write_text(json.dumps(r))
        return engine.accepted(path, fs.sha(path), sig)

    assert len(cells) == 120 and accept(receipt)
    assert not engine.accepted(path, "0" * 64, sig)
    assert not engine.accepted(path, fs.sha(path), dict(sig, pins={}))
    for field, value in (
        ("mode", "smoke"),
        ("complete", False),
        ("passed", False),
        ("dispatcher", ""),
        ("controls_passed", False),
        ("accuracy_sha256", ""),
    ):
        assert not accept(dict(receipt, **{field: value}))
    key = f"{val.T2}/{d.o.FIT_SEEDS[0]}/128/fresh"
    assert not accept(dict(receipt, cells={k: c for k, c in cells.items() if k != key}))
    for keys, value in [
        (("paths",), 128),
        (("maxima", "instrument"), 1e-8),
        (("maxima", "structured_gap"), 1.1e-5),
        (("maxima", "structured_orth"), 1.1e-4),
        (("distinguishability", "structured", "collapsed"), 1),
        (("metrics", "256", "vs_native_p95", "SU2"), 0.11),
        (("metrics", "64", "truth_p95", "SO3"), 180),
        (("metrics", "16", "zeros"), 1),
        (("metrics", "1", "quality"), False),
        (("metrics", "256", "parity"), False),
    ]:
        cell = deepcopy(cells[key])
        target = cell
        for k in keys[:-1]:
            target = target[k]
        target[keys[-1]] = value
        assert not accept(dict(receipt, cells={**cells, key: cell}))
    path.write_text("{")
    assert not engine.accepted(path, fs.sha(path), sig)


def test_native_fallback_and_structured_decode(monkeypatch):
    d.setup(True, True)
    sd = d.o.FIT_SEEDS[0]
    models = {val.T1: {sd: d.o.exact_t1()}, val.T2: {sd: d.o.exact_t2()}}
    monkeypatch.setattr(val, "pinned", lambda tasks: (models, {}))
    for task in models:
        runner = engine.load_runner(task, sd, "cpu")
        assert runner.path(16, 256) == "native"
    candidate = engine._Runner(models[val.T2][sd], "cpu", True)
    assert candidate.path(16, 256) == "structured"
    assert candidate.path(16, 257) == candidate.path(2, 1) == "native"
    data = replay.archived(engine.identity({}, "cpu"), True)
    for b in (1, 16):
        s, actions = data["s"][:b], data["mixed"][:b, :64]
        torch.testing.assert_close(candidate(s, actions), runner(s, actions), rtol=0, atol=5e-5)


def test_planted_smoke_is_never_a_receipt(tmp_path, monkeypatch):
    out = tmp_path / "smoke.json"
    monkeypatch.setattr(d.o, "LEDGER", tmp_path / "missing")
    with pytest.raises(ValueError, match="CPU is smoke only"):
        replay.run(out, cpu_smoke=True)
    with pytest.raises(ValueError, match="dispatcher ID"):
        replay.run(out)
    replay.run(out, smoke=True, cpu_smoke=True)
    report = json.loads(out.read_bytes())
    assert report["complete"] and report["passed"] and report["draws"] == 0
    assert len(report["cells"]) == 10
    assert not engine.accepted(out, fs.sha(out), report["identity"])
    with pytest.raises(FileExistsError):
        replay.run(out, smoke=True, cpu_smoke=True)
