"""I-029 invariants on disjoint dev data only."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slrn import eb, eb_eval, eb_run, routing_fit
from slrn.e1_eval import tensors
from slrn.routing import Controller, store
from slrn.routing_eval import metrics, panels

DEV = eb_run.DEV


def batch():
    return next(routing_fit.batches(DEV, "D4", 6, 8, "mixed"))


def test_registration():
    assert len(set(eb.GRID)) == 80
    assert eb.SEEDS == tuple(range(891401, 891409))
    smoke = {eb_run.plan_for(i, "cpu", True)["seed"] for i in range(80)}
    assert len(smoke) == 8 and not smoke.intersection((*eb.SEEDS, DEV))
    p = eb_run.plan_for(79, "cuda", False)
    assert (p["arm"], p["family"], p["steps"], p["size"], p["K"]) == ("combo", "mlp", 12000, 96, 12)
    assert p["supervision"] == "answer-only"


@pytest.mark.parametrize("family", eb.FAMILIES)
def test_initialization_and_untreated_fit(family):
    base, original = eb.initialize(DEV, family, "base")
    torch.manual_seed(DEV)
    reference = Controller("D4", family)
    for arm in eb.ARMS:
        model, seal = eb.initialize(DEV, family, arm)
        assert seal == original
        for key, value in reference.state_dict().items():
            if arm in ("combo", "positive") and key.startswith("op_head."):
                continue
            assert torch.equal(value, model.state_dict()[key])
        if arm in ("combo", "positive"):
            assert eb_eval.probe(model)["map"] == list(range(8))
            assert all(p.requires_grad for p in model.op_head.parameters())
    p = eb_run.plan_for(0, "cpu", True)
    p.update(seed=DEV, family=family)
    assert eb.fit(base, p, lambda _: None) == routing_fit.fit(reference, p, lambda _: None)
    for k, v in base.state_dict().items():
        assert torch.equal(v, reference.state_dict()[k])


@pytest.mark.parametrize("arm", eb.ARMS)
def test_no_local_targets(arm):
    b = batch()
    public = SimpleNamespace(ids=b.ids, fields=b.fields, start=b.start, answer=b.answer)
    model, _ = eb.initialize(DEV, "scalar", arm)
    for i in (0, 3):
        loss, aux = eb.step(model, public, arm, i, 6, "cpu")
        assert torch.equal(loss, eb.step(model, b, arm, i, 6, "cpu")[0])
        assert (aux is not None) == (arm in ("balance", "combo"))
        model.zero_grad()
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_temperature_and_marginal():
    for arm in eb.ARMS:
        temps = [eb.temperature(arm, i, 12000) for i in (0, 2999, 5999, 6000, 11999)]
        if arm in ("anneal", "combo"):
            assert temps[0] == 1 and temps[1] == pytest.approx(0.1 ** (2999 / 5999))
            assert temps[2:] == [0.1, None, None]
        else:
            assert temps == [None] * 5
    assert eb.balance(30 * torch.eye(8)).item() == pytest.approx(0, abs=1e-6)
    assert eb.balance(30 * torch.eye(8)[[0] * 8]).item() == pytest.approx(np.log(8))
    model, _ = eb.initialize(DEV, "mlp", "combo")
    b = batch()
    x, q = tensors(b, "cpu")
    tr = model(store(x, "slot"), q)
    loss, aux = eb.step(model, b, "combo", 2, 6, "cpu")
    assert torch.equal(aux, eb.balance(tr.op_logits[:, 0]))
    assert torch.equal(loss, aux + eb.step(model, b, "anneal", 2, 6, "cpu")[0])
    assert torch.equal(
        eb.step(model, b, "anneal", 3, 6, "cpu")[0], eb.step(model, b, "base", 3, 6, "cpu")[0]
    )


def test_relaxed_mixture():
    model, _ = eb.initialize(DEV, "scalar", "positive")
    x, q = tensors(batch(), "cpu")
    bank = store(x, "slot")
    tr = model(bank, q)
    soft, z = eb.relaxed(model, bank, q, 1)
    assert torch.equal(z, tr.op_logits[:, 0])
    assert not torch.equal(soft[0][:, 0], tr.raw_logits[:, 0])
    cold, _ = eb.relaxed(model, bank, q, 0.001)
    assert torch.equal(cold[0], tr.raw_logits)
    assert torch.equal(cold[1], tr.raw_halt_logits)


def test_ties_and_left_product(monkeypatch):
    model, _ = eb.initialize(DEV, "scalar", "positive")
    monkeypatch.setattr(eb_eval, "table", lambda *_: model.analytic)
    assert eb_eval.probe(model)["orbit_rms"] < 1e-6
    with torch.no_grad():
        model.op_head.scale.zero_()
    probe = eb_eval.probe(model)
    assert probe["u"] == 0 and probe["ties"] == list(range(8))
    assert probe["unused"] == list(range(1, 8))


def test_recount_vs_original():
    model, _ = eb.initialize(DEV, "mlp", "base")
    model.eval()
    for name, b, paired in panels(DEV, "D4", "confirm", True):
        x, q = tensors(b, "cpu")
        bank = store(x, "slot")
        trace = eb_eval.decisions(model, bank, q)
        replay = eb_eval.recount(trace, b, paired)
        old, _ = metrics(model(bank, q), b, routing_fit.labels(b, "D4", "cpu"), paired)
        for k in ("joint", "answer", "route", "stop", "early", "late", "cap_miss"):
            assert replay[k] == old[k], name
        for k in ("branch", "branch_n"):
            assert replay[k] == sum(r[k] for r in old["by_hop"])
        if paired:
            assert replay["pair_joint"] == old["pair_joint"]
        trace[:, :, 2] = 0
        missed = eb_eval.recount(trace, b, paired)
        assert missed["cap_miss"] == len(q) and missed["joint"] == 0


def test_verdict():
    s = eb.SEEDS
    rows = {key: {"gate": {"pass": False}, "u": 8} for key in eb.GRID}
    rows[s[-1], "scalar", "base"]["gate"]["pass"] = True
    for seed in s[:6]:
        rows[seed, "scalar", "combo"]["gate"]["pass"] = True
    v = eb_eval.verdict(rows)
    combo = v["arms"]["scalar-combo"]
    assert combo["pass"] and not v["scalar_combo_forecast_met"]
    assert combo["gains"] == list(s[:6]) and combo["losses"] == [s[-1]]
    assert combo["full_coverage_failures"] == list(s[-2:])
    assert not v["arms"]["mlp-combo"]["pass"]
    rows[s[-2], "scalar", "combo"]["gate"]["pass"] = True
    assert eb_eval.verdict(rows)["scalar_combo_forecast_met"]
    rows.popitem()
    with pytest.raises(ValueError, match="incomplete"):
        eb_eval.verdict(rows)


def test_seals(tmp_path):
    p = eb_run.plan_for(9, "cpu", True)
    out = tmp_path / p["name"]
    eb_run.run(out, p)
    report = eb_run.verify(out, p)
    assert report["results"]["scores"]["slot"]["novel"]["gate"] is None
    with pytest.raises(FileExistsError):
        eb_run.run(out, p)
    report["probes"]["final"]["u"] = 99
    (out / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="probe mismatch"):
        eb_run.verify(out, p)
    (out / "final.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="receipt drift"):
        eb_run.verify(out, p)
