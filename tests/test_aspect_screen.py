"""Join disposable native CPU screens on handcrafted histories only."""

import json
from hashlib import sha256

import pytest
import test_c2_screen
import torch
from test_shared_final import _cases, _check

from eval import aspect_grid
from eval import c2_screen as job
from slrn.aspect_model import AspectModel
from slrn.aspect_run import ARMS, FITS, NAMESPACE

audit = test_c2_screen.audit
models = test_c2_screen.models


@pytest.fixture
def fits():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(101)
        return {name: AspectModel(name, check=_check) for name in FITS}


@pytest.fixture
def prior(tmp_path, models, audit):
    folder = tmp_path / "old"
    folder.mkdir()
    job._run(models, folder, audit, _check, _cases, 2)
    return folder / "screen"


def _files(root):
    return {
        str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }


def test_join(tmp_path, prior, fits, audit, monkeypatch):
    before = _files(prior)
    old = json.loads((prior / "decision.json").read_bytes())
    root = tmp_path / "screen"
    score = job._Arm.score

    def new_only(arm, *args):
        assert arm.variant in FITS
        return score(arm, *args)

    def cases(name, check):
        if name != "validation":
            assert set(json.loads((root / "validation.json").read_bytes())) == set(FITS)
        return _cases(name, check)

    monkeypatch.setattr(job._Arm, "score", new_only)
    fits["M0-32x8"].eval()
    result = job._run(fits, tmp_path, audit, _check, cases, 2, prior_screen=prior)
    assert fits["Delta-lowbeta"].training and not fits["M0-32x8"].training
    assert _files(prior) == before
    assert result["namespace"] == NAMESPACE and tuple(result["models"]) == ARMS
    assert result["valid"] and result["payload_4"] == old["payload_4"]
    assert len(list(aspect_grid._endpoints(result, audit, 2))) == 4
    files = _files(root)
    assert files.pop("decision.json") == result.pop("decision_sha256")
    assert result == json.loads((root / "decision.json").read_bytes())
    assert result["files_sha256"] == files
    assert set(files) == {"validation.json"} | {
        f"{a}/{file}" for a in FITS for file in ("paired.jsonl", "report.json")
    }
    for a, summary in old["models"].items():
        assert result["models"][a] == summary
    for a in FITS:
        model = result["models"][a]
        assert model["variant"] == f"{NAMESPACE}/{a}"
        assert len(model["read_local_rms"]) == 8
        assert model["replays"] == {"memory_off": 12, "payload": 8}
        assert len(model["write_order"]) == 4
        assert model["state_bytes_per_block"] == [1024, 1024]
    assert "beta" not in result["models"]["M0-32x8"]
    beta = result["models"]["Delta-lowbeta"]["beta"]
    assert len(beta) == 8
    for r in beta:
        assert r["min"] == r["mean"] == r["max"] == pytest.approx(0.1)
        assert r["writes"] == 2 * r["n"]

    pairs = (("Delta-lowbeta", "Delta"), ("Delta-lowbeta", "M0"), ("M0-32x8", "M0"))
    for left, right in pairs:
        a, b = result["models"][left], result["models"][right]
        changes = result["paired_changes"][f"{left}_vs_{right}"]
        assert len(changes) == 46
        for row, x, y in zip(changes, a["cells"], b["cells"], strict=True):
            assert row["gained"] - row["lost"] == x["correct"] - y["correct"]
            assert row["nll_change"] == x["nll"] - y["nll"]
            if row["name"] == "A1" and row["n"] in job.LOADS:
                u, v = [m["first_query"][str(row["n"])] for m in (a, b)]
                assert row["switch_gained"] - row["switch_lost"] == u["joint"] - v["joint"]
                for side in ("old", "new"):
                    assert row[side + "_nll_change"] == u[side]["nll"] - v[side]["nll"]


def test_changed_prior(tmp_path, prior, fits, audit):
    path = prior / "decision.json"
    old = json.loads(path.read_bytes())
    old["payload_4"]["public_sha256"] = "wrong"
    path.write_text(json.dumps(old))
    with pytest.raises(ValueError, match="far/4 payload"):
        job._run(fits, tmp_path, audit, _check, _cases, 2, prior_screen=prior)
    assert not (tmp_path / "screen" / "decision.json").exists()
    (prior / "D0" / "report.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed prior report"):
        job._prior(prior, audit, _check)


def test_wrong_audit_or_arms(tmp_path, fits, audit):
    with pytest.raises(ValueError, match="audit digest"):
        job.aspect(fits, tmp_path, audit, _check, tmp_path)
    with pytest.raises(ValueError, match="wrong arms"):
        job._run({}, tmp_path, audit, _check, _cases, 2, prior_screen=tmp_path)
