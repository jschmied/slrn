from copy import deepcopy

import numpy as np
import pytest
import torch

from data.iterations import streams
from eval.stop import compare, decision, qualify, score
from slrn import stop_run as runner
from slrn.c3_fit import optimizer
from slrn.c4_run import arrays, read
from slrn.dihedral import restricted
from slrn.iterations import Iteration, initial, settings
from slrn.iterations_fit import train_step
from slrn.stop_fit import ARMS, penalty, step
from slrn.stop_run import pin, protocol, replay, run, verify
from slrn.track_b_run import sha, write


def test_penalty_basis_and_derivative():
    raw = initial(835100)["S"]["raw"].double().requires_grad_()

    def f(x):
        return penalty(restricted(x).flatten(2))

    basis = torch.eye(16, dtype=torch.float64)
    op = torch.block_diag(*restricted(raw[0, 6]).unbind())
    direct = sum((op @ v - v).square().sum() for v in basis) / 16
    torch.testing.assert_close(f(raw), direct)
    (grad,) = torch.autograd.grad(f(raw), raw)
    assert not grad[0, :6].count_nonzero() and grad[0, 6].norm() > 0
    assert torch.autograd.gradcheck(
        lambda z: f(torch.cat([raw.detach()[:, :6], z], 1)), (raw[:, 6:].detach().requires_grad_(),)
    )
    assert f(torch.zeros_like(raw)) == 0


def test_match_original_update_and_single_term():
    (p,) = protocol("smoke")
    batch = streams(p)[1][0]
    start = initial(p["seed"])["S"]
    base, s, plus = [Iteration("S", start) for _ in range(3)]
    before = penalty(base.tables()[2]).detach()
    ref = train_step(base, optimizer(base), batch, "cpu", 0)
    a = step(s, optimizer(s), batch, "cpu", 0, "S")
    b = step(plus, optimizer(plus), batch, "cpu", 0, "S+")
    assert torch.equal(a[[0, 3]], ref) and torch.equal(a[:2], b[:2])
    assert a[1] == before and a[2] == a[0] and b[2] == a[0] + before
    assert all(torch.equal(x, y) for x, y in zip(base.parameters(), s.parameters(), strict=True))
    assert not torch.equal(s.raw, plus.raw)


def test_all_cells_cap_and_leakage():
    (p,) = protocol("smoke")
    panels = streams(p)[2]
    predictions = {}
    for name, panel in panels.items():
        d = int(name.split("-")[0])
        for k in settings("S", d):
            v = np.eye(8, dtype=np.float32)[panel["target"]]
            if k < d and name.endswith("-last"):
                v.fill(0)
            predictions[f"{name}.{k}"] = v
    result = score(panels, lambda a: predictions, p)
    m = result["arms"]["S"]["metrics"]
    assert m["4-last.3"]["ties"] == 32
    assert result["arms"]["S"]["gate"]["checks"] == 47
    h4 = np.arange(1024) >= 11
    h8 = np.arange(1024) < 1014
    m["7-last.8"]["accuracy"] = 0.0
    m["3-order.3"]["accuracy"] = 0.95
    g = qualify(m, h4, h8)
    assert g["functional_pass"] and g["counts"] == {"00": 0, "01": 11, "10": 10, "11": 1003}
    h8[1013] = False
    assert not qualify(m, h4, h8)["functional_pass"]
    m["3-order.3"]["accuracy"] = 0.94999
    assert qualify(m, h4, h4)["missed"] == ["3-order.3"]
    predictions["4-last.3"][0, 0] = 1.0
    with pytest.raises(ValueError, match="leakage"):
        score(panels, lambda a: predictions, p)


def test_whole_pair_resampling_and_two_seeds():
    i = np.arange(1024)
    a, b, c, d = i >= 20, i >= 70, i < 1004, i < 1000
    comp = compare({"S": (a, b), "S+": (c, d)}, 123, 205)
    assert comp["common_k4"] == 984 and comp["loss_reduction"] == 46
    idx = np.random.default_rng(128).integers(1024, size=(205, 1024))
    diffs = np.where(a & c, d.astype(int) - b, np.nan)
    lo, hi = np.percentile(np.nanmean(diffs[idx], axis=1), [2.5, 97.5])
    np.testing.assert_allclose([comp["lo_pp"], comp["hi_pp"]], [100 * lo, 100 * hi])
    assert lo > 0
    item = {"arms": {arm: {"gate": {"functional_pass": True}} for arm in ARMS}, "comparison": comp}
    results = {"835300": item, "835400": deepcopy(item)}
    assert decision("screen", results)["comparative_stability"] == "supported"
    item["comparison"] = compare({"S": (a, b), "S+": (i < 1003, d)}, 123, 205)
    assert decision("screen", results)["comparative_stability"] == "not_supported"
    item["comparison"] = compare({"S": (a, b), "S+": (~a, d)}, 123, 205)
    assert decision("screen", results)["comparative_stability"] == "unresolved"
    item["arms"]["S+"]["gate"]["functional_pass"] = False
    assert decision("screen", results)["verdict"] == "functional_miss"
    with pytest.raises(ValueError, match="two fixed"):
        decision("screen", {"835300": item})


def test_smoke_replay_and_recount(tmp_path):
    out = tmp_path / "smoke"
    receipt = run(out, "smoke", pin())
    assert verify(out, receipt)["verdict"] == "smoke_only"
    diag = replay(out, receipt)["diagnostic_only"]["835100"]
    for arm in ARMS:
        assert diag[arm]["max_abs_logit"] == 0
        assert set(diag[arm]["fp64"]["steps"]) == set("45678")
        assert len(diag[arm]["fp64"]["stop"]["4"]["lanes"]) == 4
    file = out / "835100-S+-training.npz"
    trace = arrays(file)["trace"]
    trace[0, 2] = 0
    np.savez(file, trace=trace)
    with pytest.raises(ValueError, match="seal"):
        verify(out, receipt)
    report = read(out / "report.json")
    report["files"][file.name] = sha(file)
    write(out / "report.json", report)
    with pytest.raises(ValueError, match="loss accounting"):
        verify(out, sha(out / "report.json"))


def test_protocol_and_disposable_linkage(monkeypatch, tmp_path):
    assert [p["seed"] for p in protocol("screen")] == [835300, 835400]
    assert protocol("probe")[0]["seed"] == 835200

    def fixture(mode):
        seeds = {"probe": [835101], "screen": [835102, 835103]}[mode]
        return [dict(protocol("smoke")[0], mode=mode, seed=s) for s in seeds]

    def decide(mode, results):
        if mode == "screen":
            results = dict(zip(("835300", "835400"), results.values(), strict=True))
        return decision(mode, results)

    monkeypatch.setattr(runner, "protocol", fixture)
    monkeypatch.setattr(runner, "decision", decide)
    probe = tmp_path / "fixture-probe"
    screen = tmp_path / "fixture-screen"
    with pytest.raises(ValueError, match="required"):
        run(screen, "screen", pin())
    digest = run(probe, "probe", pin())
    report = run(screen, "screen", pin(), probe, digest)
    assert verify(screen, report, digest)["mode"] == "screen"
    assert set(read(screen / "scores.json")["seeds"]) == {"835102", "835103"}
    with pytest.raises(ValueError, match="required"):
        verify(screen, report, "bad")
