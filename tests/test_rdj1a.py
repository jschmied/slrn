import base64
import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from slrn import rdj1a as j
from slrn import rdj1a_fit as fit
from slrn import rdj1a_score as score
from slrn import rdj1a_world as world


def test_full_smoke_and_private_replay(tmp_path):
    smoke = tmp_path / "smoke"
    side = tmp_path / "smoke.sealed"
    run = subprocess.run(
        [sys.executable, "-m", "slrn.rdj1a", "--smoke", "--out", str(smoke)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert run.stdout.strip() == "SMOKE"
    report = json.loads(smoke.read_bytes())
    assert j.FORMAL_SEED == 891846 and report["seed"] == 891823
    assert report["complete"] and report["fits"] == 192 and report["refits"] == 48
    assert not set(report).intersection(
        {"champion", "winners", "scores", "256", "1024", "programs"}
    )
    assert not side.stat().st_mode & 0o077
    assert j.preflight(smoke, j.pins()) == j.fs.sha(smoke)
    sealed = json.loads(side.read_bytes())
    assert len(sealed["programs"]) == 48
    for name in ("256", "1024"):
        b = sealed[name]
        assert b.pop("sufficient") == j.verdict(b["champion"], b["scores"])
        assert j.selection(b["trials"], sealed["worlds"]) == (b["winners"], b["champion"])
        for key, audit in sealed["worlds"].items():
            assert audit["finite"]["alias"] == "ambiguous"
            assert set(audit["leakage"].values()) == {"contradiction"}
            for c in ("exact", "inverse", "random_frame"):
                assert b["ceilings"][key][c]["pass"]
            assert set(b["scores"][key]) == set(fit.GRID)
            for family, trial in b["winners"].items():
                trials = b["trials"][key][family]
                assert len(trials) == 4
                for mode in ("original", "relabel"):
                    result = b["scores"][key][family][mode]
                    assert len(result["panels"]) == 16
                    assert set(result["goals"]) == {"ab", "ba", "unreachable"}
                pair = sealed["programs"][f"{name}/{key}/{family}"]
                for encoded, row in zip(
                    pair, (trials[trial], b["refits"][key][family]), strict=True
                ):
                    blob = base64.b64decode(encoded)
                    assert len(blob) == row["bytes"] <= 16384
                    assert hashlib.sha256(blob).hexdigest() == row["sha256"]
                    assert row["state_bytes"] in (32, 64)
                    assert fit.dump(fit.load(blob)) == blob
        b["scores"].clear()
        b["diagnostics"].clear()
    frozen = tmp_path / "before_scores"
    j.fs.save(frozen, sealed)
    assert j.fs.sha(frozen) == report["frozen_sha256"]
    out = tmp_path / "unclaimed"
    ledger = tmp_path / "ledger"
    ledger.write_text("")
    with pytest.raises(ValueError, match="new output"):
        j.run(smoke, True)
    with pytest.raises(ValueError, match="smoke required"):
        j.run(out, exposure_log=ledger)
    with pytest.raises(ValueError, match="no reservation"):
        j.run(out, exposure_log=ledger, smoke_report=smoke)
    assert not out.exists() and ledger.read_text() == ""
    with pytest.raises(ValueError, match="invalid smoke"):
        j.preflight(smoke, {**j.pins(), "runner": "changed"})
    side.write_text("{}")
    with pytest.raises(ValueError, match="invalid smoke"):
        j.preflight(smoke, j.pins())


def test_calibration_and_held_splits():
    worlds = world.generate(j.SMOKE_SEED, 0)
    a, b = worlds.values()
    assert a.rows.shape == (256, 4, 18)
    assert np.array_equal(a.rows[:, 0, :10], b.rows[:, 0, :10])
    assert np.array_equal(a.rows[:, :, 8:10], b.rows[:, :, 8:10])
    assert np.array_equal(a.rows[:, 1:, :8], a.rows[:, :-1, 10:])
    assert a.dev[1].shape == (64, 4, 2)
    for block in np.split(a.rows[:, :, 8:10], 8):
        for op in block.transpose(1, 0, 2):
            assert len(np.unique(op, axis=0)) == 32
        assert all(len(np.unique(np.abs(s), axis=0)) == 4 for s in block)
    for depth in world.DEPTHS:
        assert (np.abs(a.panels[f"outside/{depth}"][1][:, 0]).max(1) > 0.8).all()
        assert np.abs(a.panels[f"fresh/{depth}"][1]).max() <= 0.8
    for rows in (a.rows, a.rows[:63].astype(np.float32)):
        with pytest.raises(ValueError, match="snippets"):
            fit.fit(rows, "dmdc", 0)
    for expanded in (False, True):
        assert len(set(fit.grammar(expanded))) == 512


def test_worst_cell_selection_and_relabel_veto():
    cells = [f"{i}/{law}" for i in (0, 1) for law in world.w.LAWS]
    logs = {
        k: {family: [{"dev": 9, "fit_s": 1, "bytes": 100} for _ in range(4)] for family in fit.GRID}
        for k in cells
    }
    for v in logs.values():
        v["dmdc"][0]["dev"] = 0
        v["kernel"][2]["dev"] = 1
        v["poly"][1]["dev"] = 1
        v["poly"][1]["bytes"] = 99
    logs[cells[0]]["dmdc"][0]["dev"] = None
    winners, best = j.selection(logs, cells)
    assert best == "poly" and winners["dmdc"] != 0 and winners["kernel"] == 2
    result = {
        k: {family: {s: {"pass": True} for s in ("original", "relabel")} for family in fit.GRID}
        for k in cells
    }
    assert j.verdict(best, result)
    result[cells[-1]][best]["relabel"]["pass"] = False
    assert not j.verdict(best, result) and j.verdict("kernel", result)
    del result[cells[-1]]
    with pytest.raises(ValueError, match="paired"):
        j.verdict(best, result)


def test_unconditional_p95_and_complete_goal_sets():
    x = np.zeros(128)
    x[:6] = np.inf
    assert score.summary(x, 0.01)["pass"]
    x[6] = np.nan
    assert not score.summary(x, 0.01)["pass"] and score.summary(x, 0.01)["p95"] is None
    truth = {"ab": np.zeros((128, 8)), "ba": np.zeros((128, 8))}
    impossible = np.ones((128, 8))
    results = score.goals({"ab": truth["ab"], "ba": impossible}, truth, 1, impossible)
    assert results["ab"]["both_acceptable"] == 128 and not any(v["pass"] for v in results.values())


def test_abort_preserved(tmp_path, monkeypatch):
    def fail(*args):
        raise ValueError("fixture failure")

    monkeypatch.setattr(world, "generate", fail)
    out = tmp_path / "abort"
    with pytest.raises(ValueError, match="fixture failure"):
        j.run(out, True)
    assert json.loads(out.read_bytes())["outcome"] == "INCOMPLETE"
    with pytest.raises(ValueError, match="invalid smoke"):
        j.preflight(out, j.pins())
