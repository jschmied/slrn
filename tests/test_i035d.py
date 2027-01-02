import json

import numpy as np
import pytest
import torch

from slrn import i035d as d


def pathways():
    m = d.o.exact_t2()
    return d.Pathways(
        m, d.T2, "test", {"packed": m.op_enc.weight.detach().T.numpy(), "M": np.eye(4)}, "cpu"
    )


def test_controls_and_cache():
    ctrl = d.controls("cpu")
    assert ctrl.pop("shortcut_mixed_gap") > 0.01 and max(ctrl.values()) < 1e-10
    p = pathways()
    data = d.panel(d.T2, np.random.default_rng(d.SMOKE_SEED), 4)
    other = d.decode(d.encode(data))
    assert all(v.tobytes() == other[k].tobytes() for k, v in data.items())
    cache = p.cache(True)
    with torch.inference_mode():
        x = p.fp(data["book"])
        cache.prebuild(x)
        assert torch.allclose(cache.get(x[:4]), p.build(x[:4], "native"))
        assert cache.counts["hits"] == 4
        unseen = p.fp(data["unseen"][0, :1]).repeat(3, 1)
        cache.get(unseen)
        assert cache.counts["duplicates"] == 2 and cache.counts["evictions"] == 1
        cache.get(x[4:5])
        assert cache.counts["repeat_misses"] == 1
        with pytest.raises(ValueError):
            cache.get(x.half())


def test_arms_and_sign():
    p = pathways()
    data = d.panel(d.T2, np.random.default_rng(d.SMOKE_SEED), 4)
    with torch.inference_mode():
        x = p.fp(data["fresh"][:, 0])
        h = p.fp(data["s"])
        for arm in (*d.FAITHFUL, "linear", "linear_quat", "law"):
            assert torch.allclose(p.apply(p.build(x, arm), h, arm), p.m.step_state(h, x), atol=2e-6)
        assert not torch.allclose(p.build(x, "native"), p.build(x, "cayley"))
    y = data["s"]
    g = d.gate(d.T2, y, y, -y, "quat")
    assert not g["parity"] and g["vs_native_p95"]["SU2"] > 170 and g["vs_native_p95"]["SO3"] < 0.01


def test_smoke_receipt(monkeypatch, tmp_path):
    p = pathways()
    models = {d.T2: {1: p.m}, d.T1: {1: d.o.exact_t1()}}
    fit = {"1": {"fit": {"packed": p.map.numpy(), "M": np.eye(4)}}}
    monkeypatch.setattr(d, "provenance", lambda: (models, {k: {"1": "mock"} for k in models}, fit))
    out = tmp_path / "accuracy.json"
    r = d.run(out, "accuracy", smoke=True, cpu_smoke=True)
    assert r["passed"] and r["complete"]
    assert r["cells"][d.T2 + "/1/4/warm"]["counts"]["hits"] == 1024
    assert "512" in r["cells"][d.T2 + "/1/4/fresh"]["metrics"]
    assert not r["cells"][d.T2 + "/1/4/fresh"]["pass"]["cayley"]
    assert d.validate(out, d.fs.sha(out), r["identity"], True) == r
    for digest, sig, mode in [
        ("bad", r["identity"], True),
        (d.fs.sha(out), {}, True),
        (d.fs.sha(out), r["identity"], False),
    ]:
        with pytest.raises(ValueError):
            d.validate(out, digest, sig, mode)
    r["passed"] = False
    out.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        d.validate(out, d.fs.sha(out), r["identity"], True)
    with pytest.raises(ValueError):
        d.run(out, "accuracy", smoke=True, cpu_smoke=True)


def test_timing_arithmetic(monkeypatch):
    ix = np.array([[0, 1], [1, 0]])

    def cost(ms):
        return [{"wall_ms": ms}] * 2

    assert d.summarize(cost(10), cost(8), cost(10), ix)["break_even_calls"] == 6
    assert not d.summarize(cost(10), cost(8), cost(10), ix)["positive"]
    assert d.summarize(cost(10), cost(11), cost(10), ix)["break_even_calls"] is None

    def host(fn):
        return {"wall_ms": 1.0}, fn()

    monkeypatch.setattr(d, "clocked", host)
    p = pathways()
    data = d.panel(d.T2, np.random.default_rng(d.SMOKE_SEED), 4)
    with torch.inference_mode():
        r = d.timed(
            p,
            data,
            "warm",
            1,
            {k: k in ("native", "cache", "linear", "cayley") for k in p.arms},
            True,
        )
    assert set(r["results"]) == {"native", "cache", "linear"}
    assert all(x["hits"] == 64 for x in r["results"]["cache"]["samples"])


def test_all_archived_fits(monkeypatch):
    report = json.loads(d.E_REPORT.read_text())
    models = {d.T2: {s: d.o.exact_t2() for s in d.o.FIT_SEEDS}, d.T1: {}}
    monkeypatch.setattr(
        d.val, "pinned", lambda tasks: (models, {d.T2: report["pins"][d.T2].copy()})
    )
    _, _, fits = d.provenance()
    data = d.panel(d.T2, np.random.default_rng(d.SMOKE_SEED), 4)
    for sd, m in models[d.T2].items():
        fit = fits[str(sd)]["fit"]
        p = d.Pathways(m, d.T2, "test", fit, "cpu")
        x = p.fp(data["fresh"][:, 0])
        h = p.fp(data["s"])
        g = p.fp(fit["G"])
        a = torch.einsum("ni,ijk->njk", x, g)
        q = torch.linalg.matrix_exp(a)
        assert torch.allclose(p.build(x, "linear"), q, atol=5e-6)
        assert torch.allclose(
            p.apply(p.build(x, "linear_quat"), h, "linear_quat"), d.mv(q, h), atol=5e-6
        )
        M = np.array(fit["M"])
        ref = M @ d.o.left_matrix(d.o.pre.lift_su2(x.numpy())) @ M.T
        assert torch.allclose(p.apply(p.build(x, "law"), h, "law"), d.mv(p.fp(ref), h), atol=2e-6)
