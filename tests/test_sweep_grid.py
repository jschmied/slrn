"""Small CPU-only grid joins and handcrafted first-query histories."""

import json
from hashlib import sha256

import pytest
import test_aspect_diagnostics
import test_aspect_grid
from test_sweep_screen import _model

from eval import aspect_diagnostics as diag
from eval import aspect_grid as grid
from eval import c2_screen, cg_k_controls, decision
from eval.state_memory import cache_bytes
from slrn import functional_run
from slrn.cg_k import _noop
from slrn.sweep_config import NAMESPACE, SPECTRAL, Spec
from slrn.train import digest

models = test_aspect_diagnostics.models
audit = test_aspect_diagnostics.audit
_SPECS = (
    Spec("retain", "delta", alpha=0.99, reference="Delta"),
    Spec("scaled", "delta", beta=0.03, calibrated=True, reference="retain"),
    Spec("wide", "matrix", key_dim=32, value_dim=16, seed=23, reference="other"),
    Spec("other", "matrix", seed=23),
    Spec("global", "d0_l2", reference="D0"),
    Spec("pairs", "d0_pair", reference="C2-0"),
)
_COUNT = 2
_PATH = "grid/paired.jsonl"


@pytest.fixture(scope="module")
def all_models(models):
    return {**models, **{s.name: _model(s) for s in _SPECS}}


@pytest.fixture(scope="module")
def archive(tmp_path_factory, models, all_models):
    root = tmp_path_factory.mktemp("prior")
    receipt = {"data_seed": test_aspect_grid._SEED, "manifests": {}}
    old = test_aspect_grid._standard(models, receipt, _COUNT)
    old["decision_sha256"] = cg_k_controls._write(root / "decision.json", old)
    prior = grid._run(models, root, receipt, _noop, old, _COUNT)
    report = {"screen": old, "grid": prior, "passed": True, "files": prior["files_sha256"]}
    cg_k_controls._write(root / "report.json", report)
    standard = test_aspect_grid._standard(all_models, receipt, _COUNT)
    standard["namespace"] = NAMESPACE
    changes = next(iter(standard["paired_changes"].values()))
    standard["paired_changes"] = dict.fromkeys(c2_screen._sweep_pairs(_SPECS), changes)
    standard["decision_sha256"] = cg_k_controls._write(root / "new.json", standard)
    return root, receipt, standard


def test_only_new_forwards_and_exact_pairs(tmp_path, archive, all_models, monkeypatch):
    prior, receipt, standard = archive
    before = {name: m.training for name, m in all_models.items()}
    for name in grid.ARMS:
        monkeypatch.setattr(
            all_models[name], "forward", lambda **kw: pytest.fail("archived forward")
        )
    old = (prior / _PATH).read_bytes()
    monkeypatch.setattr(grid, "_COUNT", _COUNT)
    monkeypatch.setattr(functional_run, "AUDIT", digest(receipt))
    states = []

    def observe(module, args, output):
        logits, cache = output
        states.append(cache_bytes(cache, logits.size(0))[0])

    wide = next(s for s in _SPECS if s.name == "wide")
    assert wide.state_bytes == 2048
    with all_models[wide.name].register_forward_hook(observe):
        result = grid.sweep(all_models, tmp_path, receipt, _noop, standard, _SPECS, prior)
    assert states and all(s == [wide.state_bytes] * 2 for s in states)
    assert before == {name: m.training for name, m in all_models.items()}
    assert (prior / _PATH).read_bytes() == old
    assert result["namespace"] == NAMESPACE
    assert result["standard_sha256"] == standard["decision_sha256"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    raw = (tmp_path / _PATH).read_bytes()
    assert result["files_sha256"] == {_PATH: sha256(raw).hexdigest()}
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 6 * _COUNT
    for row, saved in zip(rows, map(json.loads, old.splitlines()), strict=True):
        for k in ("predictions", "nll"):
            assert set(row[k]) == set(all_models)
            assert {a: row[k][a] for a in grid.ARMS} == saved[k]
        assert row["fingerprint"] == saved["fingerprint"]
    assert len(result["cells"]) == 10
    for cell in result["cells"]:
        assert cell["models"].keys() == all_models.keys()
        pairs = c2_screen._sweep_pairs(_SPECS)
        assert cell["paired_changes"].keys() == pairs.keys()
        if cell["n"] in (16, 32):
            assert all(m["nll"] == cell["n"] for m in cell["models"].values())
            continue
        group = [r for r in rows if decision._key(r) == decision._key(cell)]
        assert len(group) == _COUNT
        for label, (a, b) in pairs.items():
            hits = [
                (x == t) - (y == t)
                for r in group
                for x, y, t in zip(
                    r["predictions"][a], r["predictions"][b], r["targets"], strict=True
                )
            ]
            change = cell["paired_changes"][label]
            assert (change["gained"], change["lost"]) == (hits.count(1), hits.count(-1))
            assert change["nll_change"] == cell["models"][a]["nll"] - cell["models"][b]["nll"]


@pytest.mark.parametrize(
    "fault",
    ["hash", "cell", "target", "case_id", "fingerprint", "prediction", "nll", "extra", "short"],
)
def test_rejects_bad_archive(tmp_path, archive, all_models, fault):
    root, receipt, standard = archive
    report = json.loads((root / "report.json").read_bytes())
    lines = (root / _PATH).read_bytes().splitlines(keepends=True)
    row = json.loads(lines[0])
    if fault == "hash":
        lines[0] += b" "
    elif fault == "cell":
        cell = next(c for c in report["grid"]["cells"] if c["n"] == 20)
        cell["models"]["M0"]["nll"] += 1
    elif fault == "short":
        lines.clear()
    elif fault == "extra":
        lines.append(lines[-1])
    else:
        if fault == "target":
            row["targets"][0] ^= 1
        elif fault == "prediction":
            row["predictions"]["Delta"][0] = 256
        elif fault == "nll":
            row["nll"]["M0"][0] += 1
        else:
            row[fault] = "0" * 64
        lines[0] = (json.dumps(row) + "\n").encode()
    raw = b"".join(lines)
    if fault != "hash":
        report["grid"]["files_sha256"][_PATH] = report["files"][_PATH] = sha256(raw).hexdigest()
    prior = tmp_path / "old"
    (prior / _PATH).parent.mkdir(parents=True)
    (prior / _PATH).write_bytes(raw)
    cg_k_controls._write(prior / "report.json", report)
    with pytest.raises(ValueError, match="prior grid"):
        grid._run(
            all_models, tmp_path, receipt, _noop, standard, _COUNT, specs=_SPECS, prior_grid=prior
        )


def test_diagnostics_by_family(tmp_path, all_models, audit):
    before = {a: m.training for a, m in all_models.items()}
    result = diag.sweep(all_models, tmp_path, audit, _noop, _SPECS)
    assert before == {a: m.training for a, m in all_models.items()}
    assert not list(tmp_path.iterdir())
    assert result["rank"].keys() == all_models.keys()
    for spec in _SPECS:
        rank = result["rank"][spec.name]
        spectral = spec.family in SPECTRAL
        assert ("proxy" in rank["kind"]) == spectral
        width = 256 if spectral else spec.key_dim
        assert [b["width"] for b in rank["blocks"]] == [width, width]
    reversal = result["reversal"]
    assert set(reversal["arms"]) == {*diag._REVERSE, "retain", "scaled"}
    assert reversal["m0_control"]["passed"]
    for a in ("retain", "scaled"):
        assert all(r["max_abs_logit_change"] > 0 for r in reversal["arms"][a])
    assert [b.read_gain.item() for b in all_models["scaled"].blocks] == [2, 4]
