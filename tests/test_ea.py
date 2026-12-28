import json

import numpy as np
import pytest
import torch

from data.e1_floor import graphs
from slrn.e1_eval import tensors
from slrn.ea import FAMILIES, REFERENCE, TIER_COUNTS, TIERS, Executor
from slrn.ea_eval import CASES, CELLS, GRID, decisions, evaluation, recount, tier_verdict, verdict
from slrn.ea_run import DEV, STREAMS, plan_for, run, verify
from slrn.routing import Controller, store
from slrn.routing_eval import metrics
from slrn.routing_fit import batches, labels, train_step


def test_grid():
    assert set(CASES) == set(STREAMS)
    plans = [plan_for(i, "cuda", False) for i in range(len(CELLS))]
    assert len({p["name"] for p in plans}) == len(plans) == 80
    assert len(GRID) == 40
    for original, wide in zip(plans[:40], plans[40:], strict=True):
        assert original["tier"] == "scalar" and wide["tier"] == "width12"
        assert {k for k in original if original[k] != wide[k]} == {
            "tier",
            "index",
            "name",
            "parameters",
        }
    for p in plans:
        assert (p["steps"], p["size"], p["K"]) == (12000, 96, 12)
        assert p["seed"] != DEV and p["training_store"] == "slot"
        assert p["supervision"] == ("privileged" if p["regime"] == "B" else "answer-only")
        assert plan_for(p["index"], "cpu", True)["seed"] not in {s for _, s in CASES}


@pytest.mark.parametrize("law", ("D4", "S3"))
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("tier", TIERS)
def test_matching_and_supervision(law, family, tier):
    torch.set_num_threads(1)
    torch.manual_seed(DEV)
    model = Executor(law, family, tier)
    n = sum(p.numel() for p in model.parameters())
    ref = sum(p.numel() for p in Controller(law, "scalar").parameters())
    if tier == "scalar":
        assert ref == REFERENCE[law] and abs(n / ref - 1) <= 0.05
    else:
        assert model.width == 12 and model.decoder.in_features == 12
        if family in ("transformer", "ut"):
            assert model.core.layers[0].ff[0].out_features == 24
    assert n == TIER_COUNTS[tier][law][FAMILIES.index(family)]
    b = next(batches(DEV, law, 12000, 96, "mixed"))
    assert b.ids.shape == (96, 12)
    for regime in ("A", "B"):
        model.zero_grad(set_to_none=True)
        loss, p = train_step(model, b, law, regime, None, 2400, 12000, "cpu", DEV)
        assert torch.isfinite(loss) and p == 0
        loss.backward()
        for v in model.parameters():
            assert v.grad is not None and v.grad.isfinite().all()
    model.eval()
    x, q = tensors(b, "cpu")
    with pytest.raises(ValueError):
        model(store(x, "slot"), q, teacher={})


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("tier", TIERS)
@torch.no_grad()
def test_stop_and_recount_match_reference(family, tier):
    torch.manual_seed(DEV)
    m = Executor("D4", family, tier).eval()
    _, b, paired = next(evaluation(DEV, "D4", True))
    x, q = tensors(b, "cpu")
    bank = store(x, "slot")
    for bias in (0.0, -1.0):
        m.halt_head.weight.zero_()
        m.halt_head.bias.fill_(bias)
        tr = m(bank, q)
        raw = decisions(m, bank, q)
        local = recount(raw, b, paired, family == "ut")
        official, _ = metrics(tr, b, labels(b, "D4", "cpu"), paired)
        for k in (
            "joint",
            "answer",
            "route",
            "stop",
            "both",
            "pair_joint",
            "early",
            "late",
            "cap_miss",
        ):
            assert local[k] == official[k]
        if bias == 0.0:
            assert local["logical_reads"] == len(q)
            for v in (tr.raw_logits, tr.raw_h, tr.address):
                torch.testing.assert_close(v, v[:, :1].expand_as(v))
        else:
            assert local["cap_miss"] == len(q) and local["joint"] == 0


@pytest.mark.parametrize("tier", TIERS)
@torch.no_grad()
def test_act_per_token_remainder_and_depth(tier):
    m = Executor("D4", "ut", tier).eval()
    x = torch.eye(8)
    h = m.start.expand(8, -1)
    initial = torch.stack((h, m.core.embed(x)), 1)
    m.core.mass.weight.zero_()
    m.core.mass.bias.zero_()
    out, counts = m.core(x, h)
    one = m.core.layers[0](initial)
    two = m.core.layers[0](one)
    assert (counts == 2).all()
    torch.testing.assert_close(out, (one[:, 0] + two[:, 0]) / 2)
    for bias, want in [(10.0, 1), (-10.0, 4)]:
        m.core.mass.bias.fill_(bias)
        _, counts = m.core(x, h)
        assert (counts == want).all()


def test_fresh_layout():
    panels = {k: b for k, b, _ in evaluation(DEV, "D4", False)}
    assert len(panels) == 75
    a, b, c = (panels[p + "-16-d8"] for p in ("id", "novel", "fresh"))
    np.testing.assert_array_equal(a.ids + 512, b.ids)
    np.testing.assert_array_equal(a.fields, b.fields)
    assert not np.array_equal(c.fields, b.fields) and c.ids.min() >= 512
    expected = graphs([DEV + 900000, 716, 16, 8], "D4", 16, np.full(96, 8), True)
    np.testing.assert_array_equal(c.fields, expected.fields)


def test_primary_and_replication_must_share_seeds():
    values = {}
    for key in GRID:
        (_, seed), (family, regime) = key
        win = family == "gru" or regime == "A"
        values[key] = {
            "slot": {
                k: {"gate": {"pass": win and seed != fail}}
                for k, fail in (("novel", 891103), ("fresh", 891104))
            }
        }
    v = verdict(values)
    assert v["B_primary"] == ["gru-B"] and not v["B_replicated"]
    assert v["arms"]["gru-B"]["same_seeds"] == [891105, 891106]
    values[(("D4", 891104), ("gru", "B"))]["slot"]["fresh"]["gate"]["pass"] = True
    assert verdict(values)["B_replicated"] == ["gru-B"]
    del values[GRID[-1]]
    with pytest.raises(ValueError):
        verdict(values)


def test_seals_and_counts(tmp_path):
    p = plan_for(0, "cpu", True)
    out = tmp_path / p["name"]
    run(out, p)
    r = verify(out, p)
    assert r["results"]["scores"]["slot"]["novel"]["gate"] is None
    with pytest.raises(FileExistsError):
        run(out, p)
    r["results"]["panels"]["slot"]["novel-8-d1"]["joint"] = -1
    (out / "report.json").write_text(json.dumps(r))
    with pytest.raises(ValueError, match="recount"):
        verify(out, p)
    (out / "init.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="drift"):
        verify(out, p)


def test_no_pooling_between_tiers():
    scores = {}
    for tier, key in CELLS:
        (_, seed), arm = key
        win = arm == ("gru", "B") and (seed <= 891104) == (tier == "scalar")
        scores[tier, key] = {
            "slot": {suite: {"gate": {"pass": win}} for suite in ("novel", "fresh")}
        }
    assert not any(v["B_primary"] for v in tier_verdict(scores).values())
    third = ("width12", (("D4", 891104), ("gru", "B")))
    for suite in ("novel", "fresh"):
        scores[third]["slot"][suite]["gate"]["pass"] = True
    result = tier_verdict(scores)
    assert result["scalar"]["B_primary"] == []
    assert result["width12"]["B_replicated"] == ["gru-B"]
    del scores[third]
    with pytest.raises(ValueError, match="incomplete"):
        tier_verdict(scores)
