"""Fixed CPU fixtures for a second sweep over an 18-arm grid."""

import json
from hashlib import sha256

import pytest
import test_aspect_diagnostics
import test_aspect_grid
from test_sweep_screen import _model

from eval import aspect_grid as grid
from eval import c2_screen, cg_k_controls, decision
from slrn import functional_run, sweep_config
from slrn.cg_k import _noop
from slrn.sweep_config import Spec
from slrn.train import digest

models = test_aspect_diagnostics.models
_OLD = tuple(Spec(f"old{i}", "matrix", seed=40 + i) for i in range(12))
_NEW = (Spec("fresh", "delta", seed=61, reference="old11"),)
_EXTRA = {"old0_vs_old1": ("old0", "old1")}
_PAIRS = {"fresh_vs_old11": ("fresh", "old11"), "fresh_vs_M0": ("fresh", "M0"), **_EXTRA}
_PATH = "grid/paired.jsonl"


def _standard(root, arms, audit, pairs=None):
    standard = test_aspect_grid._standard(arms, audit, 1)
    if pairs is not None:
        standard["namespace"] = sweep_config.NAMESPACE
        changes = next(iter(standard["paired_changes"].values()))
        standard["paired_changes"] = dict.fromkeys(pairs, changes)
    standard["decision_sha256"] = cg_k_controls._write(root / "decision.json", standard)
    return standard


@pytest.fixture(scope="module")
def archive(tmp_path_factory, models):
    audit = {"data_seed": test_aspect_grid._SEED, "manifests": {}}
    prior = None
    arms = dict(models)
    for specs in ((), _OLD):
        root = tmp_path_factory.mktemp("grid") / "screen"
        root.mkdir()
        arms.update({s.name: _model(s) for s in specs})
        pairs = c2_screen._sweep_pairs(specs) if specs else None
        screen = _standard(root, arms, audit, pairs)
        result = grid._run(arms, root, audit, _noop, screen, 1, specs=specs, prior_grid=prior)
        report = {"passed": True, "screen": screen, "grid": result, "files": result["files_sha256"]}
        cg_k_controls._write(root / "report.json", report)
        prior = root
    fresh = {s.name: _model(s) for s in _NEW}
    standard = _standard(tmp_path_factory.mktemp("new"), {**arms, **fresh}, audit, _PAIRS)
    return prior, audit, standard, fresh


def test_reuse_full_grid(archive, tmp_path, monkeypatch):
    prior, audit, standard, fresh = archive
    monkeypatch.setattr(grid, "_COUNT", 1)
    monkeypatch.setattr(functional_run, "AUDIT", digest(audit))
    saved = (prior / _PATH).read_bytes()
    batches = []
    original = grid.screen._batch

    def observe(arm, batch, *args):
        batches.append((arm.model.name, batch[0].sample.n_writes))
        return original(arm, batch, *args)

    monkeypatch.setattr(grid.screen, "_batch", observe)
    result = grid.sweep(
        fresh, tmp_path, audit, _noop, standard, _NEW, prior, prior_specs=_OLD, extra_pairs=_EXTRA
    )
    assert batches == [("fresh", n) for n in (20, 24, 28) * 2]
    assert (prior / _PATH).read_bytes() == saved
    raw = (tmp_path / _PATH).read_bytes()
    assert result["files_sha256"] == {_PATH: sha256(raw).hexdigest()}
    rows = {decision._key(r): r for r in map(json.loads, raw.splitlines())}
    assert len(rows) == 6
    for old in map(json.loads, saved.splitlines()):
        row = rows[decision._key(old)]
        for field in ("predictions", "nll"):
            assert len(old[field]) == 18
            assert row[field].keys() == standard["models"].keys()
            assert {a: row[field][a] for a in old[field]} == old[field]
    cells = json.loads((prior / "report.json").read_bytes())["grid"]["cells"]
    assert len(result["cells"]) == 10
    for cell, old in zip(result["cells"], cells, strict=True):
        assert decision._key(cell) == decision._key(old)
        assert {a: cell["models"][a] for a in old["models"]} == old["models"]
        assert cell["paired_changes"].keys() == _PAIRS.keys()
        if cell["n"] in (16, 32):
            continue
        row = rows[decision._key(cell)]
        for label, (a, b) in _PAIRS.items():
            diff = [
                (x == t) - (y == t)
                for x, y, t in zip(
                    row["predictions"][a], row["predictions"][b], row["targets"], strict=True
                )
            ]
            change = cell["paired_changes"][label]
            assert (change["gained"], change["lost"]) == (diff.count(1), diff.count(-1))
            assert change["nll_change"] == cell["models"][a]["nll"] - cell["models"][b]["nll"]


@pytest.mark.parametrize("fault", ["receipt", "endpoint", "pair", "missing", "score", "loss"])
def test_rejects_changed_sweep(archive, tmp_path, fault):
    prior, audit, standard, fresh = archive
    report = json.loads((prior / "report.json").read_bytes())
    lines = (prior / _PATH).read_bytes().splitlines(keepends=True)
    cells = report["grid"]["cells"]
    if fault == "receipt":
        report["screen"]["models"]["old11"]["variant"] = "changed"
    elif fault == "endpoint":
        next(c for c in cells if c["n"] == 16)["models"]["old11"]["correct"] += 1
    elif fault == "pair":
        next(c for c in cells if c["n"] == 20)["paired_changes"]["old11_vs_M0"]["lost"] += 1
    else:
        row = json.loads(lines[0])
        if fault == "missing":
            del row["predictions"]["old11"]
        elif fault == "score":
            row["predictions"]["old11"][0] = 256
        else:
            row["nll"]["old11"][0] += 1
        lines[0] = (json.dumps(row) + "\n").encode()
    raw = b"".join(lines)
    report["files"][_PATH] = report["grid"]["files_sha256"][_PATH] = sha256(raw).hexdigest()
    root = tmp_path / "prior"
    (root / _PATH).parent.mkdir(parents=True)
    (root / _PATH).write_bytes(raw)
    cg_k_controls._write(root / "report.json", report)
    with pytest.raises(ValueError, match="prior grid"):
        grid._run(
            fresh,
            tmp_path,
            audit,
            _noop,
            standard,
            1,
            specs=_NEW,
            prior_grid=root,
            prior_specs=_OLD,
            extra_pairs=_EXTRA,
        )


def test_rejects_old_models(archive, tmp_path):
    prior, audit, standard, fresh = archive
    with pytest.raises(ValueError, match="only distinct new"):
        grid._run(
            {**fresh, "old0": fresh["fresh"]},
            tmp_path,
            audit,
            _noop,
            standard,
            1,
            specs=_NEW,
            prior_grid=prior,
            prior_specs=_OLD,
            extra_pairs=_EXTRA,
        )
