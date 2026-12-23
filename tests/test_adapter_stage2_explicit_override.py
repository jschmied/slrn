"""Exercise A2 with synthetic logits and no checkpoint, GPU or previous run."""

import json
from time import monotonic

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from slrn.adapter.lm_read.inputs import receipt
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_explicit_override import experiment as ex
from slrn.adapter.stage2_explicit_override import inputs, metrics, runner
from slrn.adapter.stage2_joint_readout.seals import atomic
from slrn.adapter.stage2_override_routing.archive import Archive

CITY = np.arange(1, 37)
TARGETS = np.stack([np.roll(CITY.reshape(12, 3), -j, axis=1).ravel() for j in (1, 2)])


def test_fictional_exclusions():
    top = np.full((4, 36), 80)
    ties = np.ones_like(top)
    hits = np.ones((2, 2, 36), bool)
    top[3, 0] = TARGETS[1, 0]
    top[:, 1] = CITY[1]
    ties[0, 2] = 2
    hits[0, 0, 3] = False
    g = metrics.gate(top, ties, TARGETS, CITY, None, hits)
    assert g["baseline_count"] == 33 and g["eligible_count"] == 32
    assert g["reasons"][:4] == [["target_on_top"], ["consistent_city"], ["top_tie"], ["text_miss"]]
    assert g["repeated_outside_ids"] == {"80": 139}
    assert g["failed"] == []
    assert "baseline" in metrics.gate(top, ties, TARGETS, CITY, CITY, hits)["failed"]


def test_separate_numerical_boundaries():
    base = np.tile(CITY, (4, 1))
    ties = np.ones_like(base)
    hits = np.ones((2, 2, 36), bool)
    base[3, 24:] = 0
    hits[0, 0, [0, 3, 6, 9]] = False
    gate = metrics.gate(base, ties, TARGETS, CITY, CITY, hits)
    assert gate["eligible_count"] == 20 and gate["groups"] == 8 and not gate["failed"]
    hits[1, 1, 1] = False
    assert metrics.gate(base, ties, TARGETS, CITY, CITY, hits)["failed"] == ["eligible"]
    hits[:] = True
    hits[0, 1, :9] = False
    base[:] = CITY
    assert not metrics.gate(base, ties, TARGETS, CITY, CITY, hits)["failed"]
    hits[0, 1, 9] = False
    assert metrics.gate(base, ties, TARGETS, CITY, CITY, hits)["failed"] == ["text"]
    base[2, 24:] = 0
    hits[:] = True
    hits[0, 0, 20:24] = False
    assert metrics.gate(base, ties, TARGETS, CITY, CITY, hits)["failed"] == ["groups"]


def test_no_fictional_gold_or_restricted_rescue():
    y = torch.zeros((36, 100))
    y[:, 72:74] = 4
    d = metrics.record(y, CITY.tolist(), None)
    metrics.validate(d, CITY, None)
    assert (d["top"] == 72).all() and (d["runner"] == 73).all() and (d["ties"] == 2).all()
    assert "gold" not in d and "nll" not in d
    d["gold"] = CITY
    with pytest.raises(ValueError, match="invented"):
        metrics.validate(d, CITY, None)
    d = metrics.record(y, CITY.tolist(), CITY)
    metrics.validate(d, CITY, CITY)
    assert (d["margin"] == -4).all()
    d["nll"][0] = 9
    with pytest.raises(ValueError, match="gold mismatch"):
        metrics.validate(d, CITY, CITY)


def test_update_order():
    top = TARGETS[:, None].repeat(2, axis=1)
    top[1, 1, :8] = 0
    summary = metrics.summary(top, TARGETS, np.ones(36, bool))
    assert summary["hits_by_update"] == [72, 64]
    assert summary["both_questions_by_update"] == [36, 28]
    assert summary["correct_switch_by_question"] == [36, 28]
    assert summary["strict"] == 28 and summary["cross_strict"] == 0


def fake_panel(real_ok, fictional_ok):
    result = {"choices": CITY.tolist()}
    for name, ok in zip(inputs.PANELS, [real_ok, fictional_ok], strict=True):
        rows = []
        for i, c in enumerate(CITY.tolist()):
            goals = TARGETS[:, i].tolist()
            prior = c if name == "real" else None
            initial = c if prior else 77
            queries = []
            for q in range(2):
                n = [initial] + [0] * 49 + [0] + [q]
                queries.append(
                    {
                        "N": n,
                        "Q": n.copy(),
                        "wrongN": [initial, 9] + n[2:],
                        "T": [n[:50] + [g if ok else 0, q] for g in goals],
                    }
                )
            rows.append(
                {
                    "prior": prior,
                    "targets": goals,
                    "queries": queries,
                    "donors": [[0] * 8 + [g] for g in goals],
                }
            )
        result[name] = rows
    return result


def synthetic(monkeypatch, root):
    def prefix(model, ids, slot=None):
        return torch.tensor(ids, dtype=torch.bfloat16).unsqueeze(-1), None

    def finish(model, h, pos):
        winner = torch.where(h[:, 50, 0] > 0, h[:, 50, 0], h[:, 0, 0]).long()
        return torch.nn.functional.one_hot(winner, 100).float()

    def donors(model, ids):
        assert (root / "text.json").exists()
        return prefix(None, ids)[0][:, 8], None

    monkeypatch.setattr(ex, "prefix", prefix)
    monkeypatch.setattr(ex, "finish", finish)
    monkeypatch.setattr(ex, "donors", donors)
    return Archive(root, Progress(root), monotonic() + 600, {})


@pytest.mark.parametrize(
    "real,fictional", [(False, False), (False, True), (True, False), (True, True)]
)
def test_end_to_end_and_text_barrier(tmp_path, monkeypatch, real, fictional):
    start = monotonic()
    store = synthetic(monkeypatch, tmp_path)
    p = fake_panel(real, fictional)
    pin = atomic(tmp_path / "plan.json", {"test": True})
    (tmp_path / "worker-stack.log").touch()
    r = ex.run(None, p, store)
    text = json.loads((tmp_path / "text.json").read_text())
    assert len(text["inputs"]) == 16
    for name, ok in zip(inputs.PANELS, (real, fictional), strict=True):
        result = r["panels"][name]
        assert result["gate"] == text["result"][name]["gate"]
        assert result["interpretation"] == ("PASS" if ok else "INCONCLUSIVE")
        assert result["latent_run"] == ok and (tmp_path / f"{name}-donors.npz").exists() == ok
        assert result["T"]["all"]["hits_by_update"] == ([72, 72] if ok else [0, 0])
        if ok:
            assert result["verified_clears"] == 432 and result["paired_gain"] == 1.0
            assert result["unrelated"]["all"]["strict"] == 36
            assert result["direct"]["E"]["hits_by_update"] == [72, 72]
    atomic(tmp_path / "result.json", dict(r, files=store.files, plan_sha256=pin))
    runner.finish(tmp_path, start, 0)
    assert receipt(tmp_path, sha(tmp_path / "report.json"))[0]["panels"] == r["panels"]


def test_clearing_detects_nonwinning_logit_mutation(tmp_path, monkeypatch):
    store = synthetic(monkeypatch, tmp_path)
    old = ex.Panel.inject

    def poison(self, *args):
        old(self, *args)
        clean = ex.finish

        def stale(*a):
            y = clean(*a)
            y[:, 99] = -0.5
            return y

        monkeypatch.setattr(ex, "finish", stale)

    monkeypatch.setattr(ex.Panel, "inject", poison)
    with pytest.raises(ValueError, match="clear changed logits"):
        ex.run(None, fake_panel(True, True), store)
    assert (tmp_path / "text.json").exists() and not (tmp_path / "real-report.json").exists()


def test_source_and_name_pins():
    assert len(set(inputs.NAME_IDS)) == len(set(inputs.NAMES)) == 36
    assert runner.LIMIT == 600
    runner.admit(runner.digest(runner.sources()))
    with pytest.raises(ValueError, match="drift"):
        runner.admit("unexpected")
