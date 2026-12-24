"""C4 controls. All models and generated streams in these tests are disposable."""

import math
from collections import Counter

import numpy as np
import pytest
import torch

from data import c4
from eval.c4 import decisions, gates, interval, panel_metrics, reaches
from slrn import c4_run as run
from slrn.c4 import ARMS, PARAMS, Bank
from slrn.c4_fit import inputs, project, restore
from slrn.track_b_run import load, sha, write


def test_registered_sizes_and_disjoint_banks():
    plan = run.protocol("screen")
    assert plan["seed"] == 833300 and plan["draws"] == 10000
    book, train, diag, final = c4.streams({**plan, "seed": 96600})
    assert len(train) == 1250 and len(diag) == 7 and len(final) == 57
    assert all(len(p["keys"]) == 256 for p in diag.values())
    assert len(final["1-0-0"]["keys"]) == 192
    assert np.unique(np.c_[final["1-0-0"]["keys"], final["1-0-0"]["values"]], axis=0).shape == (
        192,
        2,
    )
    for i, p in enumerate(train[:500]):
        assert p["ops"].shape == (192, i % 5) and not p["at"].any()
    for i in range(500, 1250, 15):
        cycle = train[i : i + 15]
        assert {(p["keys"].shape[1], p["ops"].shape[1]) for p in cycle} == {
            (n, l) for n in c4.LOADS for l in c4.MAIN
        }
        for p in cycle:
            assert Counter((p["sites"] >= 0).sum(1)) == {0: 64, 1: 64, 2: 64}
    # Independent signature excludes request order and intervention metadata.
    seen = set()
    for p in [*train[500:], *diag.values(), *final.values()]:
        assert np.all(np.diff(np.sort(p["keys"], axis=1), axis=1) > 0)
        np.testing.assert_array_equal(np.sort(p["keys"], axis=1), np.sort(p["query"], axis=1))
        rows = np.column_stack([p[k] for k in ("at", "keys", "values", "ops")]).astype("<i2")
        before = len(seen)
        seen.update((p["keys"].shape[1], r.tobytes()) for r in rows)
        assert len(seen) - before == len(rows)
    for key, p in final.items():
        n, l, swaps = map(int, key.split("-"))
        if l >= 256:
            assert (p["at"] <= l - 128).all()
        if not swaps:
            continue
        assert p["ops"].shape == (2048, l)
        for k in ("keys", "at", "values", "target", "query", "cyclic"):
            np.testing.assert_array_equal(*np.split(p[k], 2))
        t = p["target"][:1024]
        assert np.ptp(np.bincount(t)[1:]) <= 1
        a, b = np.split(p["ops"], 2)
        if l >= 256:
            np.testing.assert_array_equal(a[:, -128:], b[:, -128:])
        alt = a.copy()
        row = np.arange(len(t))
        edges = np.column_stack((np.zeros(len(t)), p["at"][:1024], np.full(len(t), l)))
        for i in range(swaps):
            site = p["sites"][:1024, i]
            assert (site >= edges[row, t - i]).all() and (site + 1 < edges[row, t - i + 1]).all()
            alt[row, site], alt[row, site + 1] = a[row, site + 1], a[row, site]
        np.testing.assert_array_equal(alt, b)
        slot = (p["keys"][:, :, None] == p["query"][:, None, :]).argmax(-1)
        g = np.take_along_axis(book["answer"].argsort()[p["group"]], slot, axis=1)
        j = np.arange(1, n + 1)
        changed = (j <= t[:, None]) if swaps == 1 else (j == t[:, None])
        np.testing.assert_array_equal(g[:1024] ^ g[1024:], 4 * changed)


def test_boundary_words_and_op_order():
    # r,s and s,r have opposite rotation indices. Squaring either reflection cancels.
    ops = np.array([[0, 2, 0, 2], [2, 0, 2, 0]])
    pos = np.array([[0, 2, 2, 4]] * 2)
    p, g, z = c4.oracles(ops, pos, np.zeros_like(pos))
    np.testing.assert_array_equal(p, [0, 0])
    np.testing.assert_array_equal(g, [[0, 7, 7, 0], [0, 3, 3, 0]])
    np.testing.assert_array_equal(z, [[6, 3, 3, 0]] * 2)


def fixture(n=4, l=8, count=6, swaps=2):
    return c4.panel(np.random.default_rng(42), c4.codebook(321), set(), n, l, count, swaps)


@torch.no_grad()
def constructed(law):
    book = c4.codebook(321)
    model = Bank("SO4x4r" if law == "group" else "C", 343).double()
    model.symbol.copy_(torch.eye(8, 32))
    model.address_map.zero_()
    for r in range(3):
        model.address_map[r, :8, r * 8 : r * 8 + 8] = torch.eye(8)
    model.raw.zero_()
    for t, g in enumerate(c4.TOKENS):
        a = math.pi * (g // 2) / 4
        raw = model.raw[book["op"][t]]
        if law == "cyclic":
            angle = c4.STEPS[t] * math.pi / 4
            raw[:] = raw.new_tensor([math.cos(angle), math.sin(angle)] * 2)
        elif g % 2:
            raw[:, 1] = -math.pi * math.sin(a)
            raw[:, 2] = math.pi * math.cos(a)
        else:
            raw[:, 0] = 2 * a
    for g in range(8):
        if law == "group":
            a = math.pi * (g // 2) / 2
            code = [math.cos(a), math.sin(a), (-1.0) ** g, 0.0] * 4
        else:
            a = g * math.pi / 4
            code = [math.cos(a), math.sin(a)] * 8
        vector = model.head.new_tensor(code)
        model.value[book["value"][g]] = torch.atanh(vector * 0.75)
        model.head[book["answer"][g]] = vector
    return model


@pytest.mark.parametrize("law", c4.LAWS)
@torch.no_grad()
def test_constructed_bank(law):
    model = constructed(law)
    for n in c4.LOADS:
        for l, swaps in ((0, 0), (8, 1), (512, 2)):
            p = fixture(n, l, 4, swaps)
            x = inputs(p, "cpu")
            z = model(*x)
            np.testing.assert_array_equal(z.argmax(-1), p[law])
            forced, static, zero = model.diagnostics(*x)
            torch.testing.assert_close(forced, z)
            assert not zero.any()
            if l == 0:
                torch.testing.assert_close(static, z)
            if law == "cyclic":
                counted = model.counted(*x)
                torch.testing.assert_close(counted, z)
                if swaps:
                    assert torch.equal(*counted.chunk(2))


@pytest.mark.parametrize("arm", ARMS)
def test_dense_serial_gradients_and_query_isolation(arm):
    model = Bank(arm, 405).double()
    assert sum(p.numel() for p in model.parameters()) == PARAMS[arm]
    wide = Bank("SO4x4r", 405).double()
    for k in ("symbol", "address_map", "value", "head"):
        assert torch.equal(getattr(model, k), getattr(wide, k)[..., : getattr(model, k).shape[-1]])
    x = inputs(fixture(count=2), "cpu")
    keys, values, at, ops, query = x
    table = model.transitions()
    a = model.addresses()
    reference = []
    for row in range(len(keys)):
        bank = a.new_zeros(32, model.d)
        for i in range(ops.shape[1] + 1):
            for j in range(keys.shape[1]):
                if at[row, j] == i:
                    bank = bank + torch.outer(
                        a[keys[row, j]], model.value[values[row, j]].tanh() / 4
                    )
            if i < ops.shape[1]:
                bank = bank @ torch.block_diag(*table[ops[row, i]]).T
        reference.append(bank)
    serial = model.store(keys, values, at, ops, a, table)
    torch.testing.assert_close(serial, torch.stack(reference))
    ref = model.decode(a[query] @ torch.stack(reference))
    z = model(*x)
    torch.testing.assert_close(ref, z)
    grads = [torch.autograd.grad(v.square().sum(), tuple(model.parameters())) for v in (ref, z)]
    for left, right in zip(*grads, strict=True):
        assert torch.isfinite(left).all()
        torch.testing.assert_close(left, right, atol=1e-10, rtol=1e-9)
    with torch.no_grad():
        torch.testing.assert_close(model(*x[:-1], query.flip(1)), z.flip(1))
        torch.testing.assert_close(model(*x[:-1], query[:, :1]), z[:, :1])
        torch.testing.assert_close(model(*(v[:1] for v in x)), z[:1])
        # Poison an unrelated bank and read again. No cross-request history.
        model(*inputs(fixture(1, 0, 2, 0), "cpu"))
        torch.testing.assert_close(model(*x), z)


def test_ties_query_filter_and_strict_pairs():
    p = fixture(count=48)
    labels = p["group"]
    good = np.eye(8)[labels]
    row, strict = panel_metrics(p, "group", good, 2)
    assert strict.all() and row["strict"] == {"hits": 48, "n": 48}
    assert row["changed_both"]["hits"] == 48 and row["unchanged_items"]["hits"] == 288
    assert sum(v["n"] for v in row["by_write"].values()) == 48
    assert all(0 < q["n"] < 48 and reaches(q, 100) for q in row["query"])
    stable = np.flatnonzero(labels[0] == labels[48])[0]
    good[0, stable] = 0
    row, strict = panel_metrics(p, "group", good, 2)
    assert row["ties"] == 1 and strict.sum() == 47 and row["changed_both"]["hits"] == 48
    assert row["unchanged_flips"]["hits"] == 1


def test_gates_and_paired_draws():
    yes = {"hits": 100, "n": 100}
    no = {"hits": 94, "n": 100}
    lookup = {"items": yes}
    fake = {
        "1-0-0": lookup,
        "1-8-1": {"changed_both": yes},
        "4-256-2": {"strict": yes, "query": [yes, yes]},
        "4-512-2": {"strict": no, "query": [no, no]},
    }
    checks = {a: gates(fake, {"1-0-0": lookup}) for a in ARMS}
    assert all(all(c.values()) for c in checks.values())
    fake["4-256-2"]["query"][1] = no
    assert not gates(fake, {"1-0-0": lookup})["multi"]
    contrast = interval(np.ones(24, dtype=np.int8), 50, 10000)
    assert contrast == {"gain": 1.0, "lo": 1.0, "hi": 1.0}
    assert decisions(checks, contrast, True, False)["verdict"] == "review_commuting_pair"
    assert decisions(checks, contrast, False, True)["verdict"] == "empty_query_set"
    checks["Q"]["single"] = False
    assert decisions(checks, contrast, False, False)["primary_advantage"]
    for change in ({"lo": 0.0}, {"gain": 0.019}):
        assert not decisions(checks, {**contrast, **change}, False, False)["primary_advantage"]
    checks["Q"]["lookup"] = False
    assert not decisions(checks, contrast, False, False)["primary_advantage"]
    checks["C"]["cyclic"] = False
    assert decisions(checks, contrast, False, False)["verdict"] == "diagnose_positive_control"


def test_sealed_smoke_and_checkpoint_replay(tmp_path):
    out = tmp_path / "smoke"
    receipt = run.run(out, "smoke", run.pin())
    report = run.verify(out, receipt)
    assert report["verdict"] == "smoke_only"
    assert all(not x for x in run.differences(out, receipt)["diagnostic_only"].values())
    plan = run.protocol("smoke")
    _, _, _, panels = c4.streams(plan)
    model = restore("SO4x4r", plan, load(out / "SO4x4r-group-final.npz"))
    x = inputs(panels["4-256-2"], "cpu", 0, 12)
    z = load(out / "SO4x4r-group-test.npz")["4-256-2.learned"]
    np.testing.assert_array_equal(model(*x).numpy(), z[:12])
    with pytest.raises(FileExistsError):
        run.run(out, "smoke", run.pin())
    with pytest.raises(ValueError, match="report seal"):
        run.verify(out, "wrong")
    scores = run.read(out / "scores.json")
    scores["metrics"]["Q-group"]["4-256-2"]["strict"]["hits"] += 1
    write(out / "scores.json", scores)
    with pytest.raises(ValueError, match="file seal"):
        run.verify(out, receipt)
    # Even a new external digest cannot legitimize a false recount.
    report["files"]["scores.json"] = sha(out / "scores.json")
    write(out / "report.json", report)
    with pytest.raises(ValueError, match="recount mismatch"):
        run.verify(out, sha(out / "report.json"))


def test_disposable_probe_and_closed_screen(tmp_path, monkeypatch):
    original = run.protocol

    def disposable(mode):
        p = original("smoke")
        p.update(mode=mode, seed=96100 if mode == "probe" else 96200)
        return p

    monkeypatch.setattr(run, "protocol", disposable)
    pin = run.pin()
    out, probe = tmp_path / "screen", tmp_path / "probe"
    with pytest.raises(ValueError, match="source mismatch"):
        run.run(out, "screen", "bad")
    with pytest.raises(ValueError, match="probe required"):
        run.run(out, "screen", pin)
    digest = run.run(probe, "probe", pin)
    assert run.verify(probe, digest)["verdict"] == "timing_only"
    grid = run.read(probe / "measurements.json")
    assert len(grid) == 4 and all(len(g) == 41 for g in grid.values())
    del grid["C"]["forward-4-512"]
    with pytest.raises(ValueError, match="grid"):
        project(grid, disposable("probe"))
    with pytest.raises(ValueError, match="report seal"):
        run.run(out, "screen", pin, probe, "bad")
    receipt = run.run(out, "screen", pin, probe, digest)
    report = run.verify(out, receipt, digest)
    assert report["verdict"] == "diagnose_positive_control"
    assert not list(out.glob("*-test.npz"))
    assert len(list(out.glob("*-final.npz"))) == 8
    with pytest.raises(ValueError, match="probe required"):
        run.verify(out, receipt, "other")
    prior = run.read(out / "plan.json")["probe"]
    prior["measurements"]["C"]["forward-4-512"]["samples"][0][0] += 1
    with pytest.raises(ValueError, match="embedded probe seal"):
        run.check_probe(prior, digest)
    # A one-ULP symmetric change still fails exact initialization.
    for law in c4.LAWS:
        path = out / f"Q-{law}-initial.npz"
        data = load(path)
        v = data["symbol"]
        v[0, 0] = np.nextafter(v[0, 0], np.float32(0))
        np.savez(path, **data)
        report["files"][path.name] = sha(path)
    write(out / "report.json", report)
    altered = sha(out / "report.json")
    assert run.differences(out, altered)["diagnostic_only"]["Q"]["symbol"] > 0
    with pytest.raises(ValueError, match="initial weights"):
        run.verify(out, altered, digest)
    write(out / "interrupted.json", {})
    with pytest.raises(ValueError, match="interrupted"):
        run.verify(out, altered, digest)


def test_full_decision_from_separate_law_logits():
    plan = run.protocol("smoke")
    panels = c4.streams(plan)[-1]

    def oracle(name):
        arm, law = name.split("-")
        logits = {}
        for k, p in panels.items():
            _n, l, swaps = map(int, k.split("-"))
            labels = p[law].copy()
            if law == "group" and arm == "C" and swaps:
                m = len(labels) // 2
                labels[m:] = labels[:m]
            if arm == "Q" and law == "group" and k == "4-256-2":
                # A wrong stable answer alone defeats the primary endpoint.
                for i in range(len(labels) // 2):
                    slot = np.flatnonzero(p["query"][i] != p["keys"][i, p["target"][i] - 1])[0]
                    labels[i, slot] ^= 1
            if arm == "SO4x4r" and l == 512:
                labels ^= 1
            for tag in ("learned", "forced", "static", "zero"):
                logits[k + "." + tag] = np.eye(8, dtype=np.float32)[labels]
        return logits

    scores = run.score(panels, oracle, plan)
    assert scores["verdict"] == "functional_pass" and scores["primary_advantage"]
    assert scores["q_single_pass"] and not scores["functional"]["Q"]
    assert scores["primary_minus_q"]["gain"] == 1.0
    assert scores["metrics"]["Q-group"]["4-256-2"]["changed_both"]["hits"] == plan["count"]
    bad = run.score(panels, lambda name: oracle(name.replace("C-", "Q-")), plan)
    assert bad["verdict"] == "review_commuting_pair"


def test_projection_weights_per_screen_shape():
    # One second per batch, then perturb each shape independently to expose its weight.
    screen = run.protocol("screen")
    plan = run.protocol("probe")
    weights = {f"update-1-{length}": screen["warm"] for length in c4.WARM}
    for n in c4.LOADS:
        for length in c4.MAIN:
            weights[f"update-{n}-{length}"] = screen["main"]
        weights[f"forward-{n}-0"] = 1 if n == 1 else 6
        for length in c4.FINAL:
            weights[f"forward-{n}-{length}"] = 28
    assert len(weights) == 41
    assert sum(v for k, v in weights.items() if k.startswith("update-")) == 1250
    assert sum(v for k, v in weights.items() if k.startswith("forward-")) == 517

    grid = {
        key: {
            "samples": [
                [1.0, 0.1, 0.1] if key.startswith("update-") else [1.0, 0.1]
                for _ in range(plan["repeats"])
            ],
            "peak_bytes": 1,
        }
        for key in weights
    }
    records = dict.fromkeys(ARMS, grid)
    baseline = project(records, plan)
    assert baseline["arms"]["C"]["two_fit_s"] == 2 * 1250
    assert baseline["arms"]["C"]["two_final_s"] == 2 * 517
    assert baseline["eight_fit_s"] == 8 * 1250
    assert baseline["eight_final_s"] == 8 * 517
    assert baseline["diagnostic_proxy_s"] == 14
    for key, weight in weights.items():
        for sample in grid[key]["samples"]:
            sample[0] = 2.0
        result = project(records, plan)
        metric = "eight_fit_s" if key.startswith("update-") else "eight_final_s"
        assert result[metric] - baseline[metric] == 8 * weight
        for sample in grid[key]["samples"]:
            sample[0] = 1.0
