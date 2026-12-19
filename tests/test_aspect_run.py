"""Exercise the aspect follow-up without a device, stream or timed run."""

import subprocess
import sys
from functools import partial

import pytest
import test_c2_run as prior_job
from test_cg_k_preflight import cpu as cpu_fixture  # noqa: F401
from test_functional_run import chain  # noqa: F401

from slrn import aspect_preflight
from slrn import aspect_run as job
from slrn import aspect_stage as worker
from slrn.cg_k_run import checksum
from slrn.train import write_json


@pytest.mark.usefixtures("cpu_fixture")
def test_preflight(tmp_path):
    p = aspect_preflight.preflight(tmp_path, lambda: None)
    assert p["passed"], (p.get("failed_arm"), p.get("error"))
    assert [a["parameters_trainable"] for a in p["arms"].values()] == [2911490, 2910976]
    for name, a in p["arms"].items():
        assert a["fixture_positions"] == 20053
        assert set(a["initial_read_local_rms"]) == {name, "M0"}
        assert a["training"]["exact_resume"]
    assert job.reserved("screen") == p["max_total_positions"] == 8044544


def test_parent():
    subprocess.run(
        [sys.executable, "-c", "import sys, slrn.aspect_run; assert 'torch' not in sys.modules"],
        check=True,
    )
    assert 23451392 - job.reserved("screen") == 15406848


def _probe(*args):
    p = prior_job._probe()
    p["arms"] = {
        a: dict(
            p["arms"]["Delta"],
            variant=f"{job.NAMESPACE}/{a}",
            initial_read_local_rms={a: [1, 1], "M0": [2, 2]},
        )
        for a in job.FITS
    }
    return p


def _grid(arms, folder, audit, check, standard):
    assert set(arms) == set(job.ARMS)
    path = folder / "grid/paired.jsonl"
    path.parent.mkdir()
    path.write_text("fixture")
    return {
        "namespace": job.NAMESPACE,
        "audit_sha256": job.shared.AUDIT,
        "data_seed": 92,
        "standard_sha256": standard["decision_sha256"],
        "files_sha256": {"grid/paired.jsonl": checksum(path)},
        "cells": [
            {
                "name": a,
                "split": s,
                "n": n,
                "sequences": 1000,
                "queries": 8000,
                "models": dict.fromkeys(arms),
            }
            for a, s in (("A1", "far"), ("A-Near", "near"))
            for n in (16, 20, 24, 28, 32)
        ],
    }


def _chain(chain, monkeypatch):  # noqa: F811
    _, _, _, _, anchor = prior_job._chain(chain, monkeypatch)
    cpu = chain.cpu_root
    sha = checksum(cpu / "receipt.json")
    with pytest.raises(ValueError, match="checksum"):
        job.previous(chain.root, sha)
    monkeypatch.setattr(job, "PREVIOUS", anchor)
    monkeypatch.setattr(worker, "PREVIOUS", anchor)
    with pytest.raises(ValueError, match="unmatched C2"):
        job.previous(chain.root, "wrong")
    root = chain.root.parent / "new"

    def standard(arms, folder, audit, check, old):
        assert old == chain.root / "screen/screen"
        return prior_job._screen(arms, folder, audit, check, protocol=job)

    monkeypatch.setattr(worker.aspect_preflight, "preflight", _probe)
    monkeypatch.setattr(worker.c2_screen, "aspect", standard)
    monkeypatch.setattr(worker.aspect_grid, "evaluate", _grid)
    monkeypatch.setattr(
        worker.aspect_diagnostics,
        "evaluate",
        lambda *_: {
            "rank": {a: {"blocks": [{}, {}]} for a in job.ARMS},
            "reversal": {
                "loads": [16, 32],
                "histories_per_load": 128,
                "arms": dict.fromkeys(("Delta", "Delta-lowbeta", "M0")),
                "m0_control": {"passed": True, "failures": []},
            },
        },
    )
    verify = partial(job.validate, cpu=cpu, sha=sha)
    previous = None
    for stage in job.STAGES:
        records = job.prior(root, stage, previous, verify=verify)
        folder = root / stage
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
        worker.run(
            folder,
            1e12,
            attempt,
            records,
            archive=chain.archive,
            cpu=cpu,
            sha=sha,
            c2_root=chain.root,
        )
        r = job.base._read(folder / "candidate.json")
        verify(folder, r, attempt)
        assert r["passed"] and r["previous_screen_sha256"] == anchor
        write_json(folder / "report.json", r)
        previous = checksum(folder / "report.json")
    assert set(attempt["device_forecast"]) == set(job.ARMS)
    return root, sha, previous, verify, folder, r, attempt


def test_archive_chain(chain, monkeypatch):  # noqa: F811
    _, sha, _, verify, folder, r, attempt = _chain(chain, monkeypatch)
    cpu = chain.cpu_root
    r["grid"]["cells"].pop()
    with pytest.raises(ValueError, match="grid"):
        verify(folder, r, attempt)
    (chain.root / "screen/screen/M0/paired.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="stage evidence"):
        job.previous(chain.root, sha, cpu=cpu, full=True)
