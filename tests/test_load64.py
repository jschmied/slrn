"""Hand-built histories and inert arms only. Neither study seed is sampled."""

import json
import subprocess
import sys

import numpy as np
import pytest
from test_capacity_screen import Fixture, check
from test_retention_screen import cases

from data import manifests, synthetic
from eval import capacity_screen as paired
from eval import frozen_natural as natural
from eval import load64_screen as screen
from slrn import capacity_run as cap
from slrn import load64_run as job
from slrn import load64_stage as stage


def generate(seed, *, count, load=32):
    assert count == 8
    if load == 32:
        yield from cases(seed)
        return
    assert (seed, load) == (99114, 64)
    for i in range(count):
        writes = {j: (j + 1, 10 * i + j) for j in range(64)}
        chosen = [63, 0, 15, 16, 24, 32, 49, 7 if i % 2 else 8]
        x = synthetic._events(512, writes, {200 + j: k for j, k in enumerate(chosen)}, "far")
        cid = manifests._id(seed, "screening", "A1", 64, "far", i)
        yield manifests.Case(cid, x, source="A1", phase="screening")


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(natural, "_cases", generate)
    for module, seed in ((cap, 99113), (job, 99114)):
        monkeypatch.setattr(module, "COUNT", 8)
        monkeypatch.setattr(module, "DATA", seed)
    monkeypatch.setattr(cap, "DRAWS", 211)
    archive = tmp_path / "archive"
    folder = tmp_path / "screen"
    for path in (archive / "screen", folder):
        path.mkdir(parents=True)
        (path / "attempt.json").write_text("{}")
    arms = {s.name: Fixture(s) for s in paired._SPECS}
    for model in arms.values():
        model.perfect = True
    report = paired.evaluate(arms, archive / "screen", check)
    digest = report["files_sha256"]["natural.jsonl"]
    monkeypatch.setattr(job, "REFERENCE", digest)
    monkeypatch.setattr(job, "PREFIX", digest)
    return arms, folder, archive


def test_replay_and_comparisons(study, monkeypatch):
    arms, folder, archive = study
    assert stage._prefix(arms, check) == job.PREFIX
    for s in cap.SPECS:
        arms[s.name].perfect = s.family == "matrix"
    with pytest.raises(ValueError, match="prefix"):
        stage._prefix(arms, check)
    r = screen.evaluate(arms, folder, check, archive)
    assert r["decision"]["deficit_detected"] and r["decision"]["clearly_outside"]
    assert not r["decision"]["within_margin"]
    assert r["slot_counts"] == [1] * 8
    assert len(r["models"]) == 12
    assert all([c[0] for c in m.calls[-4:]] == [False, False, True, True] for m in arms.values())
    for name, key, n in (("quarter", "oldest", 24), ("absolute", "first8", 12)):
        section = r["cross_load"][name]
        balance = section["balance"]
        assert balance["load32"]["queries"] == 12
        assert balance["load64"]["queries"] == n
        assert sum(balance["load64"]["by_slot"]) == n
        assert balance["standardized"] is None
        assert section["changes"]["matched_ratio"]["average"]["ci95"][0] == [-100.0, -100.0]
        assert section["changes"]["fixed_K32"]["average"]["difference"] == [0.0, 0.0]
        assert r["effects"]["candidate"]["average"][key + "_accuracy"]["count"] == n
    assert screen.validate(folder, json.loads(json.dumps(r)), check, archive) == r
    with pytest.raises(ValueError, match="unused"):
        screen.evaluate(arms, folder, check, archive)
    r["decision"]["within_margin"] = True
    with pytest.raises(ValueError, match="differs"):
        screen.validate(folder, r, check, archive)
    monkeypatch.setattr(job, "REFERENCE", "0" * 64)
    with pytest.raises(ValueError, match="reference"):
        screen.validate(folder, r, check, archive)


def test_leakage(study):
    arms, folder, archive = study
    next(iter(arms.values())).leak = True
    with pytest.raises(ValueError, match="leakage"):
        screen.evaluate(arms, folder, check, archive)


def test_independent_loads_and_shared_cuts(monkeypatch):
    monkeypatch.setattr(cap, "DRAWS", 211)
    monkeypatch.setattr(job, "MIN_CELL", 1)
    rng = np.random.default_rng(42)

    def sample(n):
        rank = rng.integers(2, 32, size=(n, 8))
        rank[:, 0] = 1
        lag = np.full_like(rank, 160)
        return rank, lag, rng.normal(size=(n, 8, 3, 2)), rng.normal(size=(n, 8, 3, 2))

    a, b = sample(4), sample(6)
    result = screen._cross(a, b, check)

    def draw(data, cut, key, seed):
        mask = data[0] <= cut
        ids = np.random.default_rng(seed).integers(len(mask), size=(211, len(mask)))
        totals = (data[key] * mask[:, :, None, None]).sum(axis=1)
        return totals[ids].sum(axis=1).mean(axis=1) / mask[ids].sum((1, 2))[:, None]

    for label, cut in (("quarter", 16), ("absolute", 8)):
        left, right = np.random.SeedSequence(job.CROSS_SEED).spawn(2)
        expected = draw(b, cut, 3, right) - draw(a, 8, 2, left)
        np.testing.assert_allclose(
            result[label]["matched_ratio"]["average"]["ci95"],
            np.percentile(expected, [2.5, 97.5], axis=0).T,
        )
        balance = screen._balance(a, a, 8)
        assert balance["joint_total_variation"] == 0 and balance["coverage"] == [1.0, 1.0]
        np.testing.assert_allclose(
            balance["standardized"]["change"], (a[3] - a[2])[a[0] <= 8].mean((0, 1))
        )


def test_plan_and_guard(tmp_path):
    assert (
        job.functional_run._digest(job.plan())
        == "9534d70f1382fa9d24e93cef624b2f3317e4f15c49758c70e6ef05ca60733d35"
    )
    assert job.STAGES == ("preflight", "screen") and all(v[2] == 0 for v in job.LIMITS.values())
    assert len(job.forecast("screen", dict.fromkeys(paired._NAMES, 1))) == 12
    with pytest.raises(ValueError, match="forecast"):
        job.forecast("screen", {})
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['torch']=None; from slrn import load64_run; from eval import load64_screen",
        ],
        check=True,
    )
    (tmp_path / "preflight").mkdir()
    (tmp_path / "preflight/report.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        job.authenticate(tmp_path, check)


def test_preflight_chain(tmp_path, monkeypatch):
    folder = tmp_path / "preflight"
    folder.mkdir()
    attempt = {
        "stage": "preflight",
        "max_seconds": 900,
        "cleanup_s": 30,
        "prior_sha256": None,
        "device_forecast": {},
        "reserved_positions": 0,
        "config_sha256": job.functional_run._digest(job.plan()),
    }
    (folder / "attempt.json").write_text(json.dumps(attempt))
    rates = dict.fromkeys(paired._NAMES, 1.0)
    monkeypatch.setattr(job, "rates", lambda *_: rates)
    source = {"fit": {"environment": {}}}
    r = {
        "attempt": attempt,
        "commit": "a" * 40,
        "environment": {},
        "plan": job.plan(),
        "passed": True,
        "files": job.guard.inventory(folder),
        "reserved_total": 0,
        "prefix_sha256": job.PREFIX,
        "probe": rates,
    }

    def verify(path, record, ticket):
        job.validate(
            path, record, ticket, wide=source, archive=source, source=tmp_path, check=check
        )

    prior = folder / "report.json"
    prior.write_text(json.dumps(r))
    digest = job.guard.checksum(prior)
    assert job.frozen_run.prior(tmp_path, "screen", digest, verify=verify) == {"preflight": r}
    r["prefix_sha256"] = "0" * 64
    prior.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="checksum"):
        job.frozen_run.prior(tmp_path, "screen", digest, verify=verify)
    with pytest.raises(ValueError, match="preflight"):
        job.frozen_run.prior(tmp_path, "screen", job.guard.checksum(prior), verify=verify)


def test_tiny_deficit_can_be_within_margin():
    gap = {
        "average": {
            "oldest_accuracy": {"ci95": [-0.4, -0.1]},
            "oldest_nll": {"ci95": [0.001, 0.01]},
        },
        "pairs": {
            str(i): {"oldest_accuracy": {"difference": -0.1}, "oldest_nll": {"difference": 0.005}}
            for i in range(3)
        },
    }
    d = screen._decision(gap)
    assert d["deficit_detected"] and d["within_margin"] and not d["clearly_outside"]
    for i in ("0", "1"):
        gap["pairs"][i]["oldest_accuracy"]["difference"] = 0
    assert not screen._decision(gap)["deficit_detected"]
