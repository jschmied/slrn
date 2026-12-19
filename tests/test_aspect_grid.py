"""Small non-study seeds and disposable CPU arms, with synthetic endpoint receipts."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest
import test_c2_screen
import torch

from data import aspect, manifests, synthetic
from eval import aspect_grid as grid
from eval import cg_k_controls, decision
from slrn.aspect_model import AspectModel
from slrn.aspect_run import ARMS, FITS, NAMESPACE
from slrn.cg_k import _noop
from slrn.train import digest

models = test_c2_screen.models
_SEED = 7


@pytest.mark.parametrize("name,split", aspect.SPLITS.items())
def test_generator(name, split):
    for n in (16, 32):
        case_id = manifests._id(_SEED, "screening", name, n, split, 0)
        seed = int(case_id, 16)
        actual = aspect._sample(n, split, seed)
        expected = synthetic.generate_ak(n, seed=seed, lag_bin=split)
        assert manifests.fingerprint(manifests.Case(case_id, actual)) == manifests.fingerprint(
            manifests.Case(case_id, expected)
        )
        with pytest.raises(ValueError):
            next(aspect.cases(name, n, seed=_SEED))
    for n in (20, 24, 28):
        with pytest.raises(ValueError):
            synthetic.generate_ak(n, seed=_SEED)
        case = next(aspect.cases(name, n, seed=_SEED, count=1))
        aspect.validate(case, name, n, _SEED, 0)
        with pytest.raises(ValueError, match="history"):
            aspect.validate(case, name, n, _SEED, 1)
        queries = case.sample.queries
        bad = replace(case.sample, queries=(replace(queries[0], load_at_query=n - 1), *queries[1:]))
        with pytest.raises(ValueError, match="query"):
            aspect.validate(replace(case, sample=bad), name, n, _SEED, 0)


def _standard(models, audit, count):
    cells, changes = [], []
    for name, split, n in sorted(decision._grid("A-K")):
        key = {"name": name, "split": split, "n": n, "queries": count * min(n, 8)}
        cells.append(dict(key, sequences=count, correct=0, accuracy=0.0, nll=float(n)))
        changes.append(dict(key, gained=0, lost=0, difference_pp=0.0, nll_change=0.0))
    return {
        "namespace": NAMESPACE,
        "data_seed": _SEED,
        "audit_sha256": digest(audit),
        "manifests": audit["manifests"],
        "ordered_ids_sha256": {},
        "models": {a: {"variant": m.variant, "cells": cells} for a, m in models.items()},
        "paired_changes": dict.fromkeys(grid._PAIRS, changes),
    }


def test_native_grid(tmp_path, models):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(101)
        models.update({a: AspectModel(a) for a in FITS})
    before = {a: m.training for a, m in models.items()}
    audit = {"data_seed": _SEED, "manifests": {}}
    standard = _standard(models, audit, 2)
    standard["decision_sha256"] = cg_k_controls._write(tmp_path / "decision.json", standard)
    result = grid._run(models, tmp_path, audit, _noop, standard, 2)
    assert before == {a: m.training for a, m in models.items()}
    assert result == json.loads(json.dumps(result, allow_nan=False))
    raw = (tmp_path / "grid/paired.jsonl").read_bytes()
    assert result["files_sha256"] == {"grid/paired.jsonl": sha256(raw).hexdigest()}
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == len({row["case_id"] for row in rows}) == 12
    assert [(r["split"], r["n"]) for r in result["cells"]] == [
        (s, n) for s in ("far", "near") for n in (16, 20, 24, 28, 32)
    ]
    for cell in result["cells"]:
        n = cell["n"]
        assert cell["queries"] == 16 and set(cell["models"]) == set(ARMS)
        group = [r for r in rows if decision._key(r) == decision._key(cell)]
        if n in (16, 32):
            assert not group and all(m["nll"] == n for m in cell["models"].values())
            continue
        cases = list(aspect.cases(cell["name"], n, seed=_SEED, count=2))
        assert [r["case_id"] for r in group] == [c.case_id for c in cases]
        assert [r["fingerprint"] for r in group] == [manifests.fingerprint(c).hex() for c in cases]
        assert cell["sha256"] == sha256(b"".join(map(manifests.fingerprint, cases))).hexdigest()
        assert (
            cell["ordered_ids_sha256"]
            == sha256("".join(c.case_id for c in cases).encode()).hexdigest()
        )
        hits = {}
        for arm, metrics in cell["models"].items():
            hits[arm] = [
                p == t
                for r in group
                for p, t in zip(r["predictions"][arm], r["targets"], strict=True)
            ]
            assert metrics["correct"] == sum(hits[arm])
            assert metrics["nll"] == pytest.approx(sum(sum(r["nll"][arm]) for r in group) / 16)
        for label, (left, right) in grid._PAIRS.items():
            change = cell["paired_changes"][label]
            diff = [x - y for x, y in zip(hits[left], hits[right], strict=True)]
            assert (change["gained"], change["lost"]) == (diff.count(1), diff.count(-1))
            assert (
                change["nll_change"] == cell["models"][left]["nll"] - cell["models"][right]["nll"]
            )

    first = next(iter(standard["paired_changes"].values()))
    endpoint = next(r for r in first if r["name"] == "A1" and r["n"] == 16)
    endpoint["nll_change"] = 1.0
    standard.pop("decision_sha256")
    standard["decision_sha256"] = cg_k_controls._write(tmp_path / "inconsistent.json", standard)
    with pytest.raises(ValueError, match="standard comparison"):
        list(grid._endpoints(standard, audit, 2))

    standard["models"]["M0"]["cells"].pop()
    with pytest.raises(ValueError, match="unmatched standard"):
        list(grid._endpoints(standard, audit, 2))
    standard.pop("decision_sha256")
    standard["decision_sha256"] = cg_k_controls._write(tmp_path / "short.json", standard)
    with pytest.raises(ValueError, match="incomplete"):
        list(grid._endpoints(standard, audit, 2))


def test_invalid_audit(tmp_path):
    with pytest.raises(ValueError, match="audit digest"):
        grid.evaluate({}, tmp_path, {}, _noop, {})
    assert not (tmp_path / "grid").exists()
