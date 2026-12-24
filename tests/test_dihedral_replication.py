"""Exercise the selector on disposable CPU data only."""

import json
from pathlib import Path

import pytest
import torch

from slrn import dihedral_replication as rep
from slrn import dihedral_run as frozen
from slrn.track_b_run import sha, write


def test_only_screen_seed_changes():
    assert frozen.pin() == rep.SOURCE
    assert len(rep.pin()) == 64
    r1, r2 = rep.runner("R1"), rep.runner("R2")
    for task, first in (("D4", 831400), ("S3", 832400)):
        for mode in ("probe", "smoke", "screen"):
            original = frozen.protocol(mode, task)
            for run, seed in ((r1, first), (r2, first + 100)):
                expected = dict(original, seed=seed) if mode == "screen" else original
                assert run.protocol(mode, task) == expected
            assert frozen.protocol(mode, task) == original
        assert original["seed"] == first - 100
    with pytest.raises(ValueError, match="block"):
        rep.runner("R3")


def test_pins_and_probe(tmp_path, monkeypatch):
    selector = rep.pin()
    write(tmp_path / "report.json", {})
    out = tmp_path / "cell"
    for digest, cause in (("bad", "selector"), (selector, "probe")):
        with pytest.raises(ValueError, match=cause):
            rep.screen("R1", "D4", out, tmp_path, digest)
    assert not out.exists()
    monkeypatch.setattr(rep, "FILES", rep.FILES[:-1])
    assert rep.pin() != selector
    monkeypatch.setattr(frozen, "pin", lambda: "bad")
    with pytest.raises(ValueError, match="source"):
        rep.pin()


def test_disposable_closed_cell_and_corruption(tmp_path, monkeypatch):
    # Keep the actual module.run/verify, including sealed probe verification.
    # Substitute a tiny CPU schedule and force the diagnostic stop.
    torch.set_num_threads(1)
    original = rep.runner

    def disposable(block):
        module = original(block)
        protocol = module.protocol

        def short(mode, task):
            plan = protocol(mode, task)
            plan.update(
                device="cpu",
                seed=231 if mode == "probe" else 241,
                cycles=1 if mode == "probe" else 25,
                warm_cycles=1 if mode == "probe" else 125,
                overfit=5,
                test=288,
                repeats=1,
                draws=100,
            )
            return plan

        module.protocol = short
        return module

    monkeypatch.setattr(rep, "runner", disposable)
    monkeypatch.setitem(rep.SEEDS["R1"], "D4", 241)
    probe = tmp_path / "probe"
    digest = disposable("R1").run(probe, "probe", "D4", rep.SOURCE)
    monkeypatch.setitem(rep.PROBES, "D4", digest)
    monkeypatch.setattr("slrn.dihedral_fit.update", lambda *args: torch.zeros(2))
    out = tmp_path / "cell"
    pin = rep.pin()
    seal = rep.screen("R1", "D4", out, probe, pin)

    def verify(d=seal):
        return rep.verify("R1", "D4", out, d, pin)

    row = verify()
    assert row["verdict"] == "diagnose_positive_control" and row["primary"] is None
    with pytest.raises(ValueError, match="seal"):
        verify("bad")
    for block, task in (("R1", "S3"), ("R2", "D4")):
        with pytest.raises(ValueError, match="linkage"):
            rep.verify(block, task, out, seal, pin)
    idx = out / "index.json"
    data = json.loads(idx.read_text())
    for key in data:
        write(idx, {**data, key: "changed"})
        with pytest.raises(ValueError, match="linkage"):
            verify(sha(idx))
    write(idx, data)
    plan = out / "screen/plan.json"
    receipt = json.loads(plan.read_text())
    for key, value in (("seed", 831300), ("cycles", 26)):
        write(plan, {**receipt, "protocol": {**receipt["protocol"], key: value}})
        with pytest.raises(ValueError, match="protocol"):
            verify()
    write(plan, {**receipt, "probe": {**receipt["probe"], "sha256": rep.PROBES["S3"]}})
    with pytest.raises(ValueError, match="probe"):
        verify()
    write(plan, receipt)
    assert verify() == row
    write(out / "screen/scores.json", {})
    with pytest.raises(ValueError, match="file seal"):
        verify()


def test_aggregation(monkeypatch):
    cells = [(b, t, b + t, "digest") for b in rep.SEEDS for t in rep.PROBES]

    def check(block, task, path, digest, selector):
        assert path == Path(block + task) and digest == "digest" and selector == "pin"
        return {"primary": "SO4", "family": "SO4"}

    monkeypatch.setattr(rep, "verify", check)
    for wrong in (
        cells[:-1],
        cells + cells[:1],
        cells[:3] + cells[:1],
        cells[:3] + [("R3", "S3", "x", "y")],
    ):
        with pytest.raises(ValueError, match="cell"):
            rep.summarize(wrong, "pin")
    with pytest.raises(ValueError, match="cell"):
        rep.summarize([cells[0], cells[3]], "pin", "R1")
    one = rep.summarize(cells[:2], "pin", "R1")
    assert one["compare"]["R1"]["replication_direction"] == "SO4"
    assert "primary_replicated" not in one
    both = rep.summarize(cells[::-1], "pin")
    assert both["primary_replicated"] and both["family_replicated"]
    for primary in ("SO4", None, "Q", "shared_pass", "inconclusive_control", "no_separation"):

        def mixed(*args, primary=primary):
            if args[:2] == ("R2", "S3"):
                return {"primary": primary, "family": None}
            return check(*args)

        monkeypatch.setattr(rep, "verify", mixed)
        result = rep.summarize(cells, "pin")
        assert result["primary_replicated"] == (primary == "SO4")
        assert result["task_replicated"] == {"D4": True, "S3": primary == "SO4"}
        assert not result["family_replicated"]
        assert result["compare"]["R2"]["replication_direction"] is None
