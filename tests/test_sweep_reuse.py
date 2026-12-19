"""Archived sweep joins on disposable, handcrafted CPU histories."""

import json
from collections import Counter
from pathlib import Path

import pytest
import test_sweep_screen as fixture
from test_shared_final import _cases, _check

from eval import c2_screen as job
from slrn import aspect_run, sweep_config
from slrn.sweep_config import Spec

audit, fits, models, prior = fixture.audit, fixture.fits, fixture.models, fixture.prior
_OLD = (
    Spec("old", "delta", alpha=0.99, reference="other0"),
    *(Spec(f"other{i}", "matrix", seed=50 + i) for i in range(11)),
)
_NEW = (Spec("wide", "delta", key_dim=32, value_dim=16, reference="old"),)
_EXTRA = {"historical": ("old", "Delta-lowbeta"), "two_old": ("other1", "other0")}


def test_reuse(tmp_path, prior, fits, audit, monkeypatch):
    aspect = tmp_path / "aspect"
    aspect.mkdir()
    job._run(fits, aspect, audit, _check, _cases, 2, prior_screen=prior)
    screens = {"prior_screen": prior, "aspect_screen": aspect / "screen"}
    folder = tmp_path / "previous"
    folder.mkdir()
    archived = job._run(
        {s.name: fixture._model(s) for s in _OLD},
        folder,
        audit,
        _check,
        _cases,
        2,
        specs=_OLD,
        **screens,
    )
    previous = folder / "screen"
    roots = (previous, aspect / "screen", prior)
    before = [fixture.aspect._files(root) for root in roots]
    current = {"wide": fixture._model(_NEW[0])}

    def run(folder, capture=None):
        return job._run(
            current,
            folder,
            audit,
            _check,
            _cases,
            2,
            specs=_NEW,
            **screens,
            sweep_screen=previous,
            prior_specs=_OLD,
            extra_pairs=_EXTRA,
            capture=capture,
        )

    opened = Counter()
    original = Path.open

    def track(path, *args, **kwargs):
        if path.name == "paired.jsonl" and path.parent.parent in roots:
            opened[path.parent.name] += 1
        return original(path, *args, **kwargs)

    capture = {a: [] for a in ("wide", "other1", "old", "Delta-lowbeta", "M0")}
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", track)
        result = run(tmp_path, capture)
    assert opened == dict.fromkeys(archived["models"], 1)
    assert [fixture.aspect._files(root) for root in roots] == before
    assert result["valid"] and result["namespace"] == sweep_config.NAMESPACE
    assert tuple(result["models"]) == ("wide", *(s.name for s in _OLD), *aspect_run.ARMS)
    assert result["models"]["wide"]["state_bytes_per_block"] == [2048, 2048]
    assert "beta" in result["models"]["wide"]
    for name, summary in archived["models"].items():
        assert result["models"][name] == summary
    root = tmp_path / "screen"
    files = fixture.aspect._files(root)
    assert files.pop("decision.json") == result.pop("decision_sha256")
    assert result == json.loads((root / "decision.json").read_bytes())
    assert files == result["files_sha256"]
    assert files.keys() == {"wide/paired.jsonl", "wide/report.json", "validation.json"}
    assert json.loads((root / "validation.json").read_bytes()).keys() == {"wide"}
    assert set(capture) == {"wide", "other1", "old", "Delta-lowbeta", "M0"}
    for name, rows in capture.items():
        source = next(p / name for p in (root, *roots) if (p / name).is_dir())
        with (source / "paired.jsonl").open("rb") as stream:
            assert rows == [
                row
                for row in map(json.loads, stream)
                if job.decision._key(row) == ("A1", "far", 32)
            ]
        assert len(rows) == 2 and all(len(row["query_metadata"]) == 8 for row in rows)
    pairs = {"wide_vs_old": ("wide", "old"), "wide_vs_M0": ("wide", "M0"), **_EXTRA}
    assert result["paired_changes"].keys() == pairs.keys()
    for label, (a, b) in pairs.items():
        changes = result["paired_changes"][label]
        left, right = (result["models"][name]["cells"] for name in (a, b))
        for row, x, y in zip(changes, left, right, strict=True):
            assert row["gained"] - row["lost"] == x["correct"] - y["correct"]
            assert row["nll_change"] == x["nll"] - y["nll"]

    decision = previous / "decision.json"
    original_decision = decision.read_bytes()
    archived["paired_changes"]["old_vs_other0"][0]["gained"] += 1
    decision.write_text(json.dumps({k: v for k, v in archived.items() if k != "decision_sha256"}))
    bad = tmp_path / "bad"
    bad.mkdir()
    with pytest.raises(ValueError, match="unmatched prior paired"):
        run(bad)
    assert not (bad / "screen/decision.json").exists()

    decision.write_bytes(original_decision)
    paired = previous / "old/paired.jsonl"
    paired.write_bytes(b" " + paired.read_bytes())
    damaged = tmp_path / "damaged"
    damaged.mkdir()
    with pytest.raises(ValueError, match="checksum"):
        run(damaged)
    assert not (damaged / "screen/decision.json").exists()


def test_pair_validation():
    with pytest.raises(ValueError, match="distinct"):
        job._sweep_pairs(_NEW, prior_specs=_NEW)
    with pytest.raises(ValueError, match="comparison"):
        job._sweep_pairs(_NEW)
    for extra in (
        {"missing": ("unknown", "old")},
        {"self": ("old", "old")},
        {"wide_vs_old": ("M0", "old")},
        {"old_vs_other0": ("old", "M0")},
        {"D0": ("old", "M0")},
    ):
        with pytest.raises(ValueError, match="comparison"):
            job._sweep_pairs(_NEW, prior_specs=_OLD, extra_pairs=extra)


def test_missing_inputs(tmp_path, audit):
    for kwargs in ({"prior_specs": _OLD}, {"sweep_screen": tmp_path}):
        with pytest.raises(ValueError, match="supplied together"):
            job._run({}, tmp_path, audit, _check, _cases, 2, specs=_NEW, **kwargs)
    with pytest.raises(ValueError, match="capture"):
        job._read({}, 2, _check, capture={"unknown": []})
