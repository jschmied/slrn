"""Adversarial fixtures for the selective bank. Never fit a scored seed."""

import math
from collections import Counter

import numpy as np
import pytest
import torch

from data import selective as data
from eval import selective as ev
from slrn import selective_run as run
from slrn.selective import ARMS, Selective, update
from slrn.selective_fit import inputs, project, weights


@pytest.fixture(scope="module")
def fixture():
    return data.streams(run.protocol("smoke"))


def test_splits_and_twins(fixture):
    book, train, diag, final = fixture
    assert len(train) == 20 and len(diag) == 5 and len(final) == 44
    assert data.PUBLIC == ("keys", "values", "targets", "ops", "query")
    split = data.pools(839100)
    assert list(map(len, split)) == [1536, 232, 256]
    assert len(np.unique(np.concatenate(split), axis=0)) == 2024
    for keys, pool in zip(run.triples(fixture).values(), split, strict=True):
        assert set(map(tuple, np.sort(keys, axis=1))) <= set(map(tuple, pool))
    seen = set()
    for p in [*train[5:], *diag.values(), *final.values()]:
        sig = data.signatures(p)
        reord = {
            **p,
            "keys": p["keys"][:, ::-1],
            "values": p["values"][:, ::-1],
            "query": p["query"][:, ::-1],
        }
        np.testing.assert_array_equal(sig, data.signatures(reord))
        rows = {(p["keys"].shape[1], x.tobytes()) for x in sig}
        assert len(rows) == len(sig) and seen.isdisjoint(rows)
        seen.update(rows)
    for name, p in final.items():
        n, l, kind = name.split("-", 2)
        if kind == "ordinary":
            continue
        a, b = np.split(p["targets"], 2)
        assert np.array_equal(np.sort(a, axis=1), np.sort(b, axis=1))
        if int(l) >= 256:
            assert (p["site"] <= int(l) - 130).all()
        if n == "3":
            block = np.take_along_axis(p["ops"], p["site"][:, None] + [0, 1], axis=1)
            assert np.all(np.sort(block, axis=1) == np.sort(book["op"][[0, 2]]))
            assert np.all((p["targets"] == p["roles"][:, 2:3]).any(1) == kind.endswith("mixed"))
        for law in ("group", "cyclic"):
            left, right = np.split(p[law], 2)
            changes = 2 if kind.startswith("cross") else int(law == "group")
            assert ((left != right).sum(1) == changes).all()


def test_explicit_reversal_and_assignment():
    keys = np.tile([0, 1, 2], (4, 1))
    v = np.zeros_like(keys)
    ops = np.array([[0, 2], [0, 2], [0, 2], [2, 0]])
    targets = np.array([[0, 1], [1, 0], [0, 0], [0, 0]])
    p, g, z = data.oracles(keys, v, targets, ops)
    assert p.tolist() == [7, 7, 7, 3]
    assert g.tolist() == [[2, 1, 0], [1, 2, 0], [7, 0, 0], [3, 0, 0]]
    assert z.tolist() == [[2, 1, 0], [1, 2, 0], [3, 0, 0], [3, 0, 0]]
    targets[0, 0] = 3
    with pytest.raises(ValueError, match="invalid key"):
        data.oracles(keys, v, targets, ops)


@torch.no_grad()
def test_constructed_d4_and_exact_reads(fixture):
    book, _, _, final = fixture
    m = Selective("SO4x3", 50).double()
    m.symbol.copy_(torch.eye(8, 32))
    m.address_map.zero_()
    for r in range(3):
        m.address_map[r, :8, r * 8 : r * 8 + 8] = torch.eye(8)
    m.raw.zero_()
    for t, g in enumerate(data.TOKENS):
        a = math.pi * (g // 2) / 4
        w = m.raw[book["op"][t]]
        if g % 2:
            # pi rotation around (cos a, sin a, 0), in the first three dimensions
            w[:, 1] = math.pi * math.sin(a)
            w[:, 3] = -math.pi * math.cos(a)
        else:
            w[:, 0] = 2 * a
    for g in range(8):
        theta = math.pi * (g // 2) / 2 + (-1) ** g * 0.3
        v = m.head.new_tensor([math.cos(theta), math.sin(theta), 0, 0] * 3)
        m.value[book["value"][g]] = torch.atanh(0.75 * v)
        m.head[book["answer"][g]] = v
    for name in (
        "3-0-ordinary",
        "3-8-order-idle",
        "3-32-order-mixed",
        "3-256-cross-idle",
        "3-512-cross-mixed",
    ):
        p = final[name]
        x = inputs(p, "cpu")
        out = m.evaluate(*x, torch.from_numpy(p["site"]))
        assert np.array_equal(out["learned"].argmax(-1).numpy(), p["group"])
        torch.testing.assert_close(out["forced"], out["learned"], rtol=1e-10, atol=1e-10)
        assert out["indexed_error"].max() < 1e-10
        assert out["norm"][:, 1].max() < 1e-10
        if "cross" in name:
            assert torch.equal(*out["broadcast"].chunk(2))
    torch.testing.assert_close(m.float()(*x).double(), out["learned"], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("arm", ARMS)
def test_projection_and_gradients(arm, fixture):
    m = Selective(arm, 141).double()
    x = inputs(fixture[-1]["3-8-cross-mixed"], "cpu", 0, 2)
    keys, values, targets, ops, query = x
    table = m.transitions()
    a = m.addresses()
    blocks = []
    for i in range(len(keys)):
        bank = a[keys[i]].T @ (m.value.tanh()[values[i]] / 4)
        eye = torch.eye(m.d, dtype=a.dtype)
        for k, t in zip(targets[i], ops[i], strict=True):
            mat = torch.block_diag(*table[t].unbind())
            dense = torch.eye(32 * m.d, dtype=a.dtype) + torch.kron(
                torch.outer(a[k], a[k]), mat - eye
            )
            bank = (dense @ bank.flatten()).view(32, m.d)
        blocks.append(m.decode(a[query[i]] @ bank))
    ref = torch.stack(blocks)
    actual = m(*x)
    torch.testing.assert_close(actual, ref, rtol=1e-10, atol=1e-10)
    ga = torch.autograd.grad(actual.square().sum(), tuple(m.parameters()))
    gb = torch.autograd.grad(ref.square().sum(), tuple(m.parameters()))
    for u, v in zip(ga, gb, strict=True):
        torch.testing.assert_close(u, v, rtol=1e-10, atol=1e-10)
    bank = torch.randn(1, 32, m.d, dtype=a.dtype)
    u, b = a[0], a[1]
    result = update(bank, u[None], table[:1])
    change = b @ (result - bank)
    torch.testing.assert_close(change, b.dot(u) * (u @ (result - bank)), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(result.norm(), bank.norm(), rtol=1e-10, atol=1e-10)


@torch.no_grad()
def test_causal_isolation_and_relabel(fixture):
    m = Selective("SO4x3", 75).double()
    p = fixture[-1]["3-32-cross-idle"]
    x = inputs(p, "cpu")
    y = m(*x)
    torch.testing.assert_close(m(*(v[:1] for v in x)), y[:1])
    q = x[-1][:, :1].expand_as(x[-1])
    torch.testing.assert_close(m(*x[:-1], q), y[:, :1].expand_as(y))
    observe = m.evaluate(*x, torch.full((len(q),), 3))
    torch.testing.assert_close(observe["learned"], y)
    torch.testing.assert_close(observe["static"][:12], observe["static"][12:])
    # Simultaneously exchange two relation maps and all public occurrences.
    perm = torch.tensor([1, 0, 2])
    m.address_map.copy_(m.address_map[perm])

    def exchange(k):
        return 8 * perm[k // 8] + k % 8

    torch.testing.assert_close(m(exchange(x[0]), x[1], exchange(x[2]), x[3], exchange(x[4])), y)


@pytest.mark.parametrize(
    "key,forced", [("1-8-order", False), ("3-8-order-mixed", True), ("3-32-order-idle", False)]
)
def test_complex_replay(fixture, key, forced):
    p = fixture[-1][key]
    m = Selective("C", 839101).double()
    detail = m.review(inputs(p, "cpu"), torch.from_numpy(p["site"]), np.arange(12), forced)
    np.testing.assert_array_equal(*np.split(np.asarray(detail["canonical"]), 2))
    np.testing.assert_allclose(detail["direct"], detail["canonical"], rtol=1e-10, atol=1e-10)


def test_ties_and_stable_wrong(fixture):
    p = fixture[-1][ev.PRIMARY]
    z = np.eye(8)[p["group"]]
    row, strict = ev.metrics(p, "group", z, True)
    assert strict.all() and row["changed_both"] == {"hits": 24, "n": 24}
    i, j = (p["query"] == p["roles"][:, 2:3]).nonzero()
    z[i[0], j[0]] = 0
    z[i[[1, 13]], j[[1, 13]]] = np.roll(z[i[1], j[1]], 1)
    row, strict = ev.metrics(p, "group", z, True)
    assert sum(strict) == 10
    c = row["roles"]["C"]
    assert c["failures"]["hits"] == c["ties"]["hits"] == c["stable_wrong"]["hits"] == 1


def test_decisions(fixture):
    plan = run.protocol("smoke")
    panels = fixture[-1]

    def synthetic(name):
        arm, law = name.split("-")
        payload = {}
        for k, p in panels.items():
            z = np.eye(8)[p[law]]
            d = 16 if arm == "C" else 12
            if arm == "C" and law == "group" and "order" in k:
                z[: len(z) // 2] = z[len(z) // 2 :]
            for path in run.PATHS:
                payload[k + "." + path] = z if path in ("learned", "forced") else np.zeros_like(z)
            for path in ("after", "terminal"):
                payload[k + "." + path] = np.zeros((*p["keys"].shape, d))
            payload[k + ".norm"] = np.zeros((len(z), 2))
            payload[k + ".indexed_error"] = np.zeros(len(z))
        return payload

    result = ev.score(panels, synthetic, plan)
    assert result["verdict"] == "functional_pass"
    assert result["primary_minus"]["forced"]["degenerate"]
    assert result["primary_minus"]["forced"]["gap_pp"] == 0
    assert all(set(r) == {"L8", "L32", "L256"} for r in result["summary"].values())
    assert ev.verdict(result["gates"], {"1-8-order.learned": [1]}) == "review_commuting_pair"
    assert not result["gates"]["C"]["passed"]
    g = result["metrics"]["SO4x3-group"]
    c = result["metrics"]["SO4x3-cyclic"]
    g["3-512-cross-idle"]["strict"]["hits"] = 0
    g[ev.PRIMARY]["strict"] = {"hits": 973, "n": 1024}
    count = g[ev.PRIMARY]["roles"]["C"]["failures"]
    count.update(hits=10, n=1024)
    assert ev.gates(g, c)["passed"]
    count["hits"] = 11
    assert ev.gates(g, c)["misses"]["stability"] == [ev.PRIMARY]
    g[ev.PRIMARY]["strict"]["hits"] = 972
    assert ev.gates(g, c)["misses"]["multi"] == ["group-" + ev.PRIMARY]
    c["3-8-ordinary"]["items"]["hits"] = 0
    checks = {a: ev.gates(g, c) for a in ARMS}
    assert ev.verdict(checks, {}) == "inconclusive_control"


def test_projection_and_budget():
    plan = run.protocol("probe")
    counts = weights()
    rec = {}
    for arm in ARMS:
        rec[arm] = {
            k: {
                "batch": int(k.split("-")[-1]),
                "peak_bytes": 1,
                "samples": [[1.0, 0.1, 0.3, 0.01] if k.startswith("update") else [1.0, 0.1]] * 5,
            }
            for k in counts
            if arm == "C" or not k.startswith("diag")
        }
    totals = Counter()
    for k, count in counts.items():
        tag, n, l, b = k.split("-")
        if tag == "update":
            assert count == (50 if int(l) >= 8 and n == "1" else 100)
            totals.update(
                updates=count,
                histories=count * int(b),
                queries=count * int(n) * int(b),
                ops=count * int(l) * int(b),
            )
    assert totals == {"updates": 1250, "histories": 240000, "queries": 432000, "ops": 2841600}
    assert project(rec, plan)["seconds"] == {"diag": 20, "update": 10000, "final": 3272}
    del rec["C"]["final-3-256-128"]
    with pytest.raises(ValueError, match="grid"):
        project(rec, plan)


def test_seals_and_stop(monkeypatch, tmp_path):
    cfg = run.protocol("smoke")
    probe = tmp_path / "probe"
    screen = tmp_path / "screen"

    def disposable(mode, rep=None):
        return {
            **cfg,
            "mode": mode,
            "rep": rep,
            "seed": 91200 if mode == "probe" else 91300,
            "count": 192 if mode == "probe" else 12,
        }

    monkeypatch.setattr(run, "protocol", disposable)
    # Reuse the CPU timing fixture in place of hardware measurements.
    original = run.project
    monkeypatch.setattr(run, "project", lambda rec, p: original(rec, cfg))
    real_probe = run.probe
    monkeypatch.setattr(run, "probe", lambda arm, p, t, f: real_probe(arm, cfg, t, f))
    pin = run.pin()
    with pytest.raises(ValueError, match="source mismatch"):
        run.run(screen, "screen", "bad", 1)
    with pytest.raises(ValueError, match="reviewed probe required"):
        run.run(screen, "screen", pin, 1)
    h = run.run(probe, "probe", pin)
    assert run.verify(probe, h)["verdict"] == "timing_only"
    sha = run.run(screen, "screen", pin, 1, probe, h)
    assert run.verify(screen, sha, h)["verdict"] == "diagnose_positive_control"
    assert len(list(screen.glob("*-final.npz"))) == 4
    assert not list(screen.glob("*-test.npz"))
    with pytest.raises(ValueError, match="reviewed probe required"):
        run.verify(screen, sha, "stale")
    prior = run.read(screen / "plan.json")["probe"]
    prior["measurements"]["probe"]["C"]["update-1-0-192"]["samples"][0][0] += 1
    with pytest.raises(ValueError, match="embedded probe seal"):
        run.check_probe(disposable("screen", 1), prior, h)
    (screen / "bad").touch()
    with pytest.raises(ValueError, match="file seal"):
        run.verify(screen, sha, h)


def test_screen_slots(monkeypatch):
    assert [run.protocol("screen", i)["seed"] for i in [1, 2]] == [839300, 839400]
    with pytest.raises(ValueError):
        run.protocol("screen", 3)

    def reviewed(path, sha, probe):
        return {"mode": "screen", "rep": int(path.name), "verdict": sha}

    monkeypatch.setattr(run, "verify", reviewed)
    one = ("1", "functional_pass", "p")
    assert run.compare([one, ("2", "functional_pass", "p")])["both_pass"]
    assert not run.compare([one, ("2", "inconclusive_control", "p")])["both_pass"]
    with pytest.raises(ValueError):
        run.compare([one, one])
    with pytest.raises(ValueError):
        run.compare([one, ("2", "functional_pass", "other")])


def test_partial_batch_alignment(fixture):
    p = fixture[-1][ev.PRIMARY]
    model = Selective("SO4x3", 120).eval()
    plan = {**run.protocol("smoke"), "batch": 10}
    out = run.predict(model, {ev.PRIMARY: p}, plan)
    torch.testing.assert_close(
        torch.from_numpy(out[ev.PRIMARY + ".learned"]),
        model(*inputs(p, "cpu")),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_array_equal(*np.split(out[ev.PRIMARY + ".broadcast"], 2))
    broken = {**p, "site": np.zeros_like(p["site"])}
    again = run.predict(model, {ev.PRIMARY: broken}, plan)
    np.testing.assert_array_equal(out[ev.PRIMARY + ".learned"], again[ev.PRIMARY + ".learned"])
