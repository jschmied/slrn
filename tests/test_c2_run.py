"""One synthetic chain across both fits, with CPU custody from a different revision."""

import subprocess
import sys
from functools import partial

import pytest
from test_functional_run import chain  # noqa: F401

from slrn import c2_run as job
from slrn import c2_stage as worker
from slrn.cg_k_run import checksum
from slrn.train import write_json


def test_limits():
    subprocess.run(
        [sys.executable, "-c", "import sys, slrn.c2_run; assert 'torch' not in sys.modules"],
        check=True,
    )
    assert job.STAGES == ("preflight", "fit", "screen")
    assert [job.reserved(s) for s in job.STAGES] == [40960, 8044544, 8044544]
    assert 11536896 - job.reserved("screen") == 3492352


def _probe(*args):
    arms = {
        n: {
            "variant": f"{job.NAMESPACE}/{n}",
            "fixture_positions": 20480,
            "training": {"exact_resume": True, "seconds": 0.1},
            "eval_forward": {"seconds": 0.01},
            "parity": {"gradients": True, "masks": True, "cache": True, "memory_off": True},
            "initial_state_sha256": "init",
        }
        for n in job.FITS
    }
    arms["Delta"]["initial_read_local_rms"] = {"Delta": [1, 1], "M0": [2, 2]}
    return {
        "arms": arms,
        "init_seed": 21,
        "data_seed": 22,
        "passed": True,
        "reserved_positions": 40960,
        "max_total_positions": 8044544,
    }


class _Model:
    def to(self, device):
        assert device == "cuda"
        return self


def _fit(path, binding, check, *, name, prepared):
    assert prepared == "shared"
    assert name == path.name and binding["commit"] == "new"
    stem = path / "checkpoint-0977"
    for suffix in (".pt", ".started"):
        stem.with_suffix(suffix).write_text(name)
    rec = {
        "variant": f"{binding['namespace']}/{name}",
        "initial_state_sha256": "init",
        "state_sha256": "trained",
        "binding": binding,
        "positions": 4001792,
        "updates": 977,
        "train_queries": 45923,
        "key_channels": int(name == "C2-0"),
        "checkpoint_sha256": checksum(stem.with_suffix(".pt")),
        "started_sha256": checksum(stem.with_suffix(".started")),
        "train_data_hash": "prefix",
        "steps": [],
    }
    write_json(stem.with_suffix(".json"), rec)
    stem.with_suffix(".sha256").write_text(checksum(stem.with_suffix(".json")))
    return rec


def _restore(path, binding, check, *, name):
    rec = job._read(path / "checkpoint-0977.json")
    assert rec["binding"] == binding and name == path.name
    return _Model(), rec


def _screen(arms, folder, audit, check, *, protocol=job):
    assert tuple(arms) == (job.ARMS if protocol is job else protocol.FITS)
    root = folder / "screen"
    for a in arms:
        (root / a).mkdir(parents=True)
        for f in ("paired.jsonl", "report.json"):
            (root / a / f).write_text(a)
    (root / "validation.json").write_text("{}")
    result = {
        "namespace": protocol.NAMESPACE,
        "data_seed": 92,
        "models": dict.fromkeys(protocol.ARMS),
        "manifests": {},
        "ordered_ids_sha256": {},
        "audit_sha256": job.shared.AUDIT,
        "payload_4": {"count": 1000},
        "valid": True,
        "leakage_failures": [],
        "files_sha256": job.guard.inventory(root),
    }
    write_json(root / "decision.json", result)
    return dict(result, decision_sha256=checksum(root / "decision.json"))


def _chain(chain, monkeypatch):  # noqa: F811
    cpu = chain.cpu_root
    receipt = job._read(cpu / "receipt.json")
    receipt["archive"]["arms"]["M0"]["state_sha256"] = "native"
    write_json(cpu / "receipt.json", receipt)
    sha = checksum(cpu / "receipt.json")
    verify = partial(job.validate, cpu=cpu, sha=sha)
    summary = {
        "arms": {"D0": {}, "M0": {"state_sha256": "native"}},
        "train_sha256": "prefix",
        "backbone_sha256": "base",
    }
    monkeypatch.setattr(
        worker.c2_archive, "load", lambda *_: (summary, {"D0": _Model(), "M0": _Model()})
    )
    monkeypatch.setattr(worker.c2_archive, "recheck", lambda *_: None)
    monkeypatch.setattr(worker.at_shift, "source", lambda: "new")
    monkeypatch.setattr(worker.at_shift, "Budget", lambda _: lambda *_: None)
    monkeypatch.setattr(worker, "prepare", lambda *_: None)
    monkeypatch.setattr(worker, "_state_hash", lambda _: "trained")
    monkeypatch.setattr(worker.functional_stage, "_environment", dict)
    monkeypatch.setattr(worker.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(worker.torch.cuda, "get_device_name", lambda: "NVIDIA GB10")
    monkeypatch.setattr(worker.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(worker.c2_preflight, "preflight", _probe)
    monkeypatch.setattr(worker.c2_train, "batches", lambda *_: "shared")
    monkeypatch.setattr(worker.c2_train, "fit", _fit)
    monkeypatch.setattr(worker.c2_train, "restore", _restore)
    monkeypatch.setattr(worker.c2_screen, "evaluate", _screen)
    previous = None
    for stage in job.STAGES:
        records = job.prior(chain.root, stage, previous, verify=verify)
        folder = chain.root / stage
        folder.mkdir(parents=True)
        attempt = {
            "stage": stage,
            "prior_sha256": previous,
            "cleanup_s": 30,
            "max_seconds": job.LIMITS[stage][0],
            "reserved_positions": job.LIMITS[stage][2],
            "device_forecast": job.forecast(stage, _probe()) if records else {},
        }
        write_json(folder / "attempt.json", attempt)
        worker.run(folder, 1e12, attempt, records, archive=chain.archive, cpu=cpu, sha=sha)
        r = job._read(folder / "candidate.json")
        verify(folder, r, attempt)
        assert r["passed"] and r["commit"] != receipt["commit"]
        write_json(folder / "report.json", r)
        previous = checksum(folder / "report.json")
    return folder, r, attempt, verify, previous


def test_chain(chain, monkeypatch):  # noqa: F811
    folder, r, attempt, verify, _ = _chain(chain, monkeypatch)
    r["screen"]["valid"] = False
    with pytest.raises(ValueError):
        verify(folder, r, attempt)
    (chain.root / "fit/Delta/checkpoint-0977.pt").write_text("changed")
    with pytest.raises(ValueError):
        job.prior(chain.root, "screen", attempt["prior_sha256"], verify=verify)
    with pytest.raises(ValueError):
        job.prior(chain.root, "fit", "stale", verify=verify)
