import json

import numpy as np
import pytest
import torch

from slrn import i034g as g


def test_replay_and_history(monkeypatch, tmp_path):
    torch.set_num_threads(1)
    model = g.e.i034c.create_model(g.SMOKE_SEED, "11", "cpu").eval()
    monkeypatch.setattr(
        g.e, "pinned_paths", lambda: {(s, g.e.PRIMARY): ("mock", "mock") for s in g.e.SEEDS}
    )
    monkeypatch.setattr(g.e, "load_model", lambda p: model)
    monkeypatch.setattr(g.f, "historical_inputs", set)
    out = tmp_path / "smoke"
    r = g.run(out, True)
    assert r == json.loads(out.read_text())
    assert r["complete"] and r["hypothesis"] == g.UNRESOLVED and len(r["cells"]) == 4
    for v in r["cells"].values():
        assert v["parity_max"] < 1e-6
        for d in v["directions"].values():
            assert len(d["marginal"]["R"]) == 4
            report = d["readings"]
            probe = report["distinction_probe"]
            assert probe["patch_on_patch"] == probe["donor_on_patch"]
            assert len(probe["recipient_on_patch"]["per_pair"]) == 4
            assert report["interactions"]["SR"] == d["SR_interaction"]
            assert set(report["interactions"]) == {"SR", "SV", "VR", "SVR"}
            c = d["cells"]
            assert c["SVR"]["ok"] == c["state"]["ok"] == c["head0123"]["ok"]
            assert c["R"]["weights"] == c["V"]["weights"] == c["base"]["weights"]
            assert len(c["records"]["ok"]) == 4
    with pytest.raises(ValueError, match="new output"):
        g.run(out, True)
    monkeypatch.setattr(g, "FORMAL_SEED", None)
    with pytest.raises(ValueError, match="no formal"):
        g.run(tmp_path / "no", False, tmp_path / "ledger")


def test_direction_and_ranking():
    key = torch.tensor([[False, True, False, False]])
    valid = torch.tensor([[True, True, True, False]])
    a = g.blocking(key, valid, (), "incoming")
    b = g.blocking(key, valid, (1,), "outgoing")
    assert a.sum() == 4 and a[0, :, 1, 2].all()
    assert b.sum() == 5 and b[0, :, 2, 1].all() and b[0, 1, 0, 1]
    scores = torch.tensor([[[7.0, 3.0, 5.0, 9.0]]])
    r = g.ranking(scores, torch.tensor([[False, False, True, False]]), key, ~valid)
    assert r["best_word_rank"] == [3] and r["self_rank"] == [1]
    assert r["all_lines_beat_word"] == [1]


def test_orient():
    a = {"ok": [[0, 1], [1, 1]], "sides": [{"forced": 2}] * 2}
    b = {"ok": [[0, 0], [1, 1]], "sides": [{"forced": 1}] * 2}
    g.effect(a, b, -1, np.array([[0, 1]]))
    assert b["gain"] == b["harms"] == 0.5 and b["rescues"] == 0


@pytest.mark.parametrize("win,label", [("S", "SELECTION"), ("R", "RESIDUAL")])
def test_screen(win, label):
    def make(v):
        return {
            "gain": v,
            "forced_delta": [v, v],
            "rescues": v,
            "harms": 0,
            "line": [0.1],
            "conditional": [0.2],
        }

    c = {k: make(9 if win in k else 0) for k in g.FACTORS}
    c.update(base=make(0), head1=make(9), slot_all=make(9), control_all=make(0))
    for k in ["slot_incoming", "slot_outgoing"]:
        c[k] = make(0)
        c[k + "_direct"] = make(9)
    donor = {"line": [0.3], "conditional": [0.4]}
    c[win].update(donor)
    view = {"cells": c, "marginal": {"R": {}, win: {"base": 9, "V": 8}}}
    assert g.screen(view, donor, 891691) == label
    c["control_all"]["harms"] = 3
    assert g.screen(view, donor, 891691) == g.UNRESOLVED


def test_decision_parity():
    z = torch.zeros(2 * g.e.N_DRAW, 9)
    z[:, 8] = 20
    t = np.array([0])
    assert g.logits(z, z + 1e-5, t) > 1e-6
    with pytest.raises(ValueError, match="parity"):
        g.logits(z.double(), z.double() + 1e-5, t)
    w = z.clone()
    w[0, 1] = 1e-7
    with pytest.raises(ValueError, match="8-class"):
        g.logits(z, w, t)
    w = z.clone()
    w[0, 8] = -1
    with pytest.raises(ValueError, match="9-class"):
        g.logits(z, w, t)
