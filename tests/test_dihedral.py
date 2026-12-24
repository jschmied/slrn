"""Independent permutation, reachability, analytic SO(4), and sealed gate checks."""

import json
import math
from functools import cache
from itertools import product

import numpy as np
import pytest
import torch

from data import dihedral as data
from data.c3 import LENGTHS, LONG
from eval import dihedral as score
from slrn import dihedral_run as run
from slrn.dihedral import ARMS, MATCHED, build, mechanism, parameters, restricted
from slrn.dihedral_fit import estimate, fit
from slrn.track_b_run import load, sha, write


@pytest.fixture(autouse=True)
def isolate():
    old = torch.get_num_threads()
    flag = torch.are_deterministic_algorithms_enabled()
    precision = torch.get_float32_matmul_precision()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        torch.manual_seed(4)
        yield
    torch.set_num_threads(old)
    torch.use_deterministic_algorithms(flag)
    torch.set_float32_matmul_precision(precision)


@pytest.mark.parametrize("n", [3, 4])
def test_permutations_and_swaps(n):
    k = 2 * n
    perms = np.array(
        [[(a + (-1) ** b * i) % n for i in range(n)] for a, b in product(range(n), range(2))]
    )
    lookup = {tuple(x): i for i, x in enumerate(perms)}
    mul = np.array([[lookup[tuple(u[v])] for v in perms] for u in perms])
    ids = np.arange(k)
    np.testing.assert_array_equal(mul, data.multiply(ids[:, None], ids[None, :], n))
    assert np.all(mul[ids, data.inverse(ids, n)] == 0)
    for i, j, z in product(ids, repeat=3):
        assert mul[mul[i, j], z] == mul[i, mul[j, z]]
    tok, steps = data.alphabet(n)
    assert len(data.legal_pairs(n)) == ({3: 18, 4: 24}[n])
    words = np.empty((1, 0), dtype=np.uint8)
    for _ in range(6):
        words = np.column_stack(
            [np.repeat(words, 6, 0), np.tile(np.arange(6, dtype=np.uint8), len(words))]
        )
        g, z = data.labels(words, n)
        correct = np.zeros(len(words), int)
        for t in words.T:
            correct = mul[tok[t], correct]
        np.testing.assert_array_equal(g, correct)
        np.testing.assert_array_equal(z, steps[words].sum(1) % k)
        for j in range(words.shape[1] - 1):
            swapped = words.copy()
            swapped[:, [j, j + 1]] = words[:, [j + 1, j]]
            other, zc = data.labels(swapped, n)
            x, y = tok[words[:, j]], tok[words[:, j + 1]]
            local = mul[mul[x, y], data.inverse(mul[y, x], n)]
            suffix = np.zeros(len(words), int)
            for t in words[:, j + 2 :].T:
                suffix = mul[tok[t], suffix]
            np.testing.assert_array_equal(zc, z)
            np.testing.assert_array_equal(
                mul[other, data.inverse(g, n)], mul[mul[suffix, local], data.inverse(suffix, n)]
            )
            np.testing.assert_array_equal(other != g, mul[x, y] != mul[y, x])


@pytest.mark.parametrize("n", [3, 4])
def test_bin_support_dp(n):
    tok, steps = data.alphabet(n)

    # A state is (original product, twin product, cyclic sum).
    def advance(states, letters):
        return {
            (
                data.multiply(int(tok[i]), x, n),
                data.multiply(int(tok[j]), y, n),
                (z + int(steps[i])) % (2 * n),
            )
            for x, y, z in states
            for i, j in letters
        }

    same = [(i, i) for i in range(6)]

    @cache
    def step(states):
        return frozenset(advance(states, same))

    @cache
    def swap(states):
        fresh = set()
        for a, b in data.legal_pairs(n):
            fresh |= advance(advance(states, [(a, b)]), [(b, a)])
        return frozenset(fresh)

    plain = frozenset({(0, 0, 0)})
    previous_before = plain
    pairs = {}
    for length in range(1, 513):
        previous = plain
        plain = step(plain)
        if length >= 3:
            pairs = {where: step(states) for where, states in pairs.items()}
            if length in LENGTHS + LONG:
                assert len(plain) == 2 * n * n
                for early in (True, False) if length in LONG else (None,):
                    states = set().union(
                        *(
                            s
                            for j, s in pairs.items()
                            if early is None or (j + 1 < length // 4) == early
                        )
                    )
                    g, twin, z = np.array(list(states)).T
                    bins = set(data.bin_ids(g, z, n, twin))
                    assert bins == set(range(16 if n == 4 else 18))
        if length >= 3:
            pairs[length - 2] = swap(previous_before)
        previous_before = previous


@pytest.mark.parametrize("task", ["D4", "S3"])
def test_all_registered_sizes_with_disposable_seed(task):
    p = run.protocol("screen", task)
    n = data.ORDERS[task]
    p.update(seed=9120, device="cpu")
    b, t, d, e = data.streams(p)
    assert len(t) == 1250
    assert [a["x"].shape[1] for a in t[:500]] == [1, 2, 3, 4] * 125
    for i in range(500, 1250, 5):
        assert sorted(a["x"].shape[1] for a in t[i : i + 5]) == list(LENGTHS)
    seen = set()
    for block in t[500:] + list(d.values()) + list(e.values()):
        words = b["tokens"].argsort()[block["x"]].astype(np.uint8)
        prior = len(seen)
        seen.update(w.tobytes() for w in words)
        assert len(seen) == prior + len(words)
        g, z = data.labels(words, n)
        for law, v in zip(data.LAWS, (g, z), strict=True):
            np.testing.assert_array_equal(b[law][v], block[law])
            assert np.ptp(np.bincount(v, minlength=2 * n)) == 0
        if "site" not in block:
            continue
        j = block["site"]
        count = len(j)
        length = words.shape[1]
        a, c, _ = np.split(words, 3)
        idx = np.arange(count)
        assert np.all((j >= 1) & (j <= length - 3))
        twin = a.copy()
        twin[idx, j], twin[idx, j + 1] = a[idx, j + 1], a[idx, j]
        np.testing.assert_array_equal(c, twin)
        ids = data.bin_ids(g[:count], z[:count], n, g[count : 2 * count])
        for group in np.split(ids, 2 if length in LONG else 1):
            np.testing.assert_array_equal(np.bincount(group), data.quotas(n, True, len(group)))
        if length in LONG:
            assert (j + 1 < length // 4).sum() == count // 2
        np.testing.assert_array_equal(
            np.bincount(data.bin_ids(g[-count:], z[-count:], n)), data.quotas(n, False, count)
        )
    if n == 3:
        for i in range(3):
            q = data.quotas(3, True, 96, i).reshape(6, 3)
            assert np.all(q[np.arange(6), (np.arange(6) // 2 + i) % 3] == 6)
        assert np.all(sum(data.quotas(3, True, 96, c) for c in range(3)) == 16)


@pytest.mark.parametrize("n", [3, 4])
def test_constructed_restricted_exponential_and_cyclic_oracle(n):
    k = 2 * n
    tok, steps = data.alphabet(n)
    # Plane 23 at pi is the reflection in 1,2 plus a flip of coordinate 3.
    raw = torch.zeros(6, 4, 4, dtype=torch.float64)
    for i, g in enumerate(tok):
        angle = math.pi * (g // 2) / n
        if g % 2:
            raw[i, :, 1] = -math.pi * math.sin(angle)
            raw[i, :, 2] = math.pi * math.cos(angle)
        else:
            raw[i, :, 0] = 2 * angle
    assert raw[2, 0].tolist() == [0.0, 0.0, math.pi, 0.0]
    raw.requires_grad_()
    ops = restricted(raw)
    torch.testing.assert_close(
        ops[2, 0], torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=raw.dtype))
    )
    assert torch.isfinite(torch.autograd.grad(ops.sum(), raw)[0]).all()
    group = build(MATCHED, 31, k).double()
    cyclic = build("C", 31, k).double()
    theta = torch.tensor(steps, dtype=raw.dtype) * (2 * math.pi / k)

    def unit(t):
        return torch.stack((t.cos(), t.sin()), -1)

    with torch.no_grad():
        group.raw.copy_(raw)
        rot = unit(torch.arange(k, dtype=raw.dtype).floor_divide(2) * 2 * math.pi / n)
        rows = torch.cat(
            [rot, torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=raw.dtype).repeat(n, 1)], 1
        )
        group.head.weight.copy_(rows.repeat(1, 4))
        cyclic.raw.copy_(unit(theta)[:, None, :].repeat(1, 4, 2))
        cyclic.head.weight.copy_(
            unit(torch.arange(k, dtype=raw.dtype) * 2 * math.pi / k).repeat(1, 8)
        )
        rng = np.random.default_rng(433)
        for length in (1, 2, *LENGTHS, *LONG):
            words = rng.integers(6, size=(48, length))
            words[0, :] = 2
            words[1, :] = np.arange(length) % 2
            words[2, :] = 5
            for m, y in zip((group, cyclic), data.labels(words, n), strict=True):
                x = torch.tensor(words)
                np.testing.assert_array_equal(m(x).argmax(1), y)
                np.testing.assert_array_equal(m(x, tree=True).argmax(1), y)
        report = mechanism(
            group, {"tokens": np.arange(6), "group": np.arange(k)}, {"x": words}, "group"
        )
        for key in (
            "product",
            "r_n",
            "s_2",
            "srs_vs_power",
            "inverse_vs_power",
            "inverse_vs_transpose",
        ):
            assert report[key]["max"] < 1e-12
        assert max(row["max"] for row in report["direct"]) < 1e-12
        assert report["min_orbit_distance"] > 0.9


@pytest.mark.parametrize("k", [6, 8])
def test_models(k):
    heads = []
    for arm in ARMS:
        m = build(arm, 17, k).double()
        assert sum(p.numel() for p in m.parameters()) == parameters(arm, k)
        if arm == "Tiny":
            continue
        if m.lanes == 4:
            heads.append(m.head.weight)
        assert (m.transitions() - torch.eye(4)).square().sum(
            -2
        ).mean().sqrt().item() == pytest.approx(0.1, abs=1e-6)
        x = torch.randint(6, (12, 13))
        serial = m(x)
        for parallel in (m(x, tree=True), m.scan(x, m.transitions(True))):
            torch.testing.assert_close(serial, parallel)
            for x1, x2 in zip(
                *(
                    torch.autograd.grad(y.sum(), tuple(m.parameters()), retain_graph=True)
                    for y in (serial, parallel)
                ),
                strict=True,
            ):
                torch.testing.assert_close(x1, x2)
    for h in heads[1:]:
        torch.testing.assert_close(h, heads[0])
    assert parameters(MATCHED, k) == parameters("Q", k) == 96 + 16 * k


def test_s3_signed_relation_and_ties():
    # r,s and s,r with either identity or reflection appended.
    x = np.array([[0, 2, 5], [0, 2, 2], [2, 0, 5], [2, 0, 2], [1, 1, 1], [0, 0, 0]])
    g, _ = data.labels(x, 3)
    book = {"group": np.array([3, 5, 0, 1, 2, 4])}
    p = {"group": book["group"][g], "site": np.zeros(2, dtype=int), "x": x}
    delta = data.multiply(g[2:4], data.inverse(g[:2], 3), 3)
    assert set(delta) == {2, 4}
    logits = np.eye(6)[p["group"]]
    assert score.score(logits, p, "group", book)[0]["relation"]["hits"] == 2
    logits[[1, 3]] = logits[[3, 1]]
    assert score.score(logits, p, "group", book)[0]["relation"]["hits"] == 1
    logits[0] = 0
    stats, both = score.score(logits, p, "group", book)
    assert stats["ties"] == 1 and not both.any() and stats["relation"]["hits"] == 0


def test_gate_outcomes_bootstrap_and_stress():
    plan = run.protocol("smoke", "S3")
    book, _, d, t = data.streams(plan)

    def perfect(panels):
        names = [f"{arm}-{law}" for arm, law in product(ARMS, data.LAWS)]
        names += ["Tiny-group-budget", "Tiny-cyclic-budget"]
        return {
            name: {str(n): np.eye(6)[b[name.split("-")[1]]] for n, b in panels.items()}
            for name in names
        }

    raw = perfect(d)
    assert score.gate(score.summarize(raw, d, book)) == "review_commuting_pair"
    for a in raw["C-group"].values():
        a.fill(0)
    assert score.gate(score.summarize(raw, d, book)) == "expand"
    raw["C-cyclic"]["8"].fill(0)
    assert score.gate(score.summarize(raw, d, book)) == "diagnose_positive_control"
    raw = perfect(t)

    def verdict():
        return score.screen_scores(raw, t, book, plan, False)

    assert verdict()["verdict"] == "review_commuting_pair"
    for a in raw["C-group"].values():
        a.fill(0)
    raw["Q-group"]["512"].fill(0)
    result = verdict()
    assert result["primary"] == "shared_pass"
    assert result["attention_cyclic"] and not result["attention_interpretable"]
    raw["Q-group"]["256"].fill(0)
    result = verdict()
    assert (
        result["family"] == "SO4" and score.across(result, result)["replication_direction"] == "SO4"
    )
    assert result["real_minus_q"]["256"][MATCHED]["lo"] == 1
    raw["SO4x3-cyclic"]["8"].fill(0)
    assert verdict()["verdict"] == "directional_candidate"
    raw["Q-cyclic"]["8"].fill(0)
    assert verdict()["primary"] == "inconclusive_control"
    for a in score.REAL:
        raw[a + "-group"]["256"].fill(0)
    assert verdict()["verdict"] == "screen_miss"
    raw["C-cyclic"]["256"].fill(0)
    assert verdict()["verdict"] == "diagnose_positive_control"
    flags = {a: a == "Q" for a in ARMS}
    cyclic = {a: True for a in ARMS}
    diffs = {a: {"gain": -0.02, "lo": -0.04, "hi": -0.001} for a in score.REAL}
    reverse = score.decisions(flags, cyclic, diffs, False)
    assert (
        reverse["family"] == "Q" and score.across(result, reverse)["replication_direction"] is None
    )
    diffs[MATCHED]["hi"] = 0
    assert score.decisions(flags, cyclic, diffs, False)["verdict"] == "candidate_only"


def test_proxy_and_shared_trajectory(monkeypatch):
    def sample(cost):
        return {
            "train": {
                str(n): {"counted_flops": cost, "step_s": 1.0} for n in (1, 2, 3, 4, *LENGTHS)
            },
            "eval": {"8": {"serial_s": 1.0, "table_s": 0.0, "forward_s": 1.0}},
        }

    probes = {a: sample(2 if a == "Tiny" else 1) for a in ARMS}
    e = estimate(probes)
    assert e["proxy_step"] == 625 and e["proxy_ratio"] == 1
    assert e["twelve_fit_fourteen_eval_s"] == 12 * 1250 + 14 * 36
    rates = []
    saved = {}

    def step(m, opt, x, y):
        rates.append(opt.param_groups[0]["lr"])
        return torch.zeros(2)

    monkeypatch.setattr("slrn.dihedral_fit.update", step)

    def save(key, obj):
        saved[key] = len(rates)

    plan = run.protocol("screen", "D4")
    plan.update(seed=33, device="cpu")
    fit(
        "Tiny",
        "group",
        [{"x": [[0]], "group": [0]}] * 1250,
        plan,
        save,
        lambda *a, **k: None,
        e["proxy_cycles"],
    )
    assert saved["Tiny-group-budget"] == 625 and saved["Tiny-group-final"] == 1250
    np.testing.assert_allclose(rates, 0.001 + 0.0095 * (1 + np.cos(np.pi * np.arange(1250) / 1249)))


def test_seals_and_blocked_screen(tmp_path, monkeypatch):
    base = run.protocol

    def disposable(mode, task):
        plan = base(mode, task)
        plan.update(
            seed=231 if mode == "probe" else 241,
            device="cpu",
            overfit=5,
            cycles=1 if mode == "probe" else 25,
            warm_cycles=1 if mode == "probe" else 125,
            test=288,
            repeats=1,
            draws=100,
        )
        return plan

    monkeypatch.setattr(run, "protocol", disposable)
    p = tmp_path / "probe"
    out = tmp_path / "closed"
    pin = run.pin()
    with pytest.raises(ValueError, match="source mismatch"):
        run.run(out, "smoke", "D4", "bad")
    with pytest.raises(ValueError, match="probe required"):
        run.run(out, "screen", "D4", pin)
    digest = run.run(p, "probe", "D4", pin)
    with pytest.raises(ValueError, match="probe required"):
        run.run(out, "screen", "S3", pin, p, digest)
    monkeypatch.setattr("slrn.dihedral_fit.update", lambda *args: torch.zeros(2))
    seal = run.run(out, "screen", "D4", pin, p, digest)
    assert run.verify(out, seal)["verdict"] == "diagnose_positive_control"
    assert not list(out.glob("*-test.npz")) and not list(out.glob("SO4*"))
    assert len(list(out.glob("*-final.npz"))) == 4
    with pytest.raises(ValueError, match="report seal"):
        run.verify(out, "bad")
    path = out / "scores.json"
    changed = json.loads(path.read_text())
    changed["gate"] = "expand"
    write(path, changed)
    with pytest.raises(ValueError, match="file seal"):
        run.verify(out, seal)
    receipt = json.loads((out / "report.json").read_text())
    receipt["files"][path.name] = sha(path)
    write(out / "report.json", receipt)
    with pytest.raises(ValueError, match="recount mismatch"):
        run.verify(out, sha(out / "report.json"))
    prior = json.loads((out / "plan.json").read_text())["probe"]
    prior["scores"]["estimate"]["proxy_step"] += 1
    with pytest.raises(ValueError, match="probe receipt"):
        run.check_probe(prior, "D4")


def test_cpu_smoke_expansion_and_reload(tmp_path):
    path = tmp_path / "smoke"
    digest = run.run(path, "smoke", "S3", run.pin())
    assert run.verify(path, digest)["verdict"] == "diagnostic_only"
    assert len(list(path.glob("*-test.npz"))) == 14
    assert len(list(path.glob("*-budget.npz"))) == 2
    with pytest.raises(ValueError, match="probe required"):
        run.run(tmp_path / "blocked", "screen", "S3", run.pin(), path, digest)
    plan = run.protocol("smoke", "S3")
    panel = data.streams(plan)[3][32]
    model = run.reload(
        MATCHED, plan["seed"] + 1, load(path / (MATCHED + "-group-final.npz")), "cpu"
    )
    actual = run.predict(model, {32: panel}, "cpu")
    np.testing.assert_array_equal(actual["32"], load(path / (MATCHED + "-group-test.npz"))["32"])
