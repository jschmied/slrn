"""Protocol and integration checks on CPU with disposable seeds."""

import json
from itertools import product

import numpy as np
import pytest
import torch

from data import c3 as data
from eval import c3 as score
from research.clifford import ref
from slrn import c3_run as runner
from slrn.c3 import ARMS, LANES, PARAMETERS, build, real_action, table
from slrn.c3_fit import estimate, fit, learning_rate, reload
from slrn.track_b_run import load, sha, write


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    old = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    precision = torch.get_float32_matmul_precision()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        yield
    torch.use_deterministic_algorithms(deterministic)
    torch.set_float32_matmul_precision(precision)
    torch.set_num_threads(old)


def bits(left, right):
    c, d, t = (left >> 1) & 1, left >> 2, left & 1
    a, b, s = (right >> 1) & 1, right >> 2, right & 1
    return 4 * (b ^ d) + 2 * (a ^ c) + (s ^ t ^ (d & a) ^ (c & a) ^ (d & b))


def test_integer_oracle_exhaustive():
    ids = np.arange(8)
    exact = np.array([[bits(i, j) for j in ids] for i in ids])
    for i, j, k in product(ids, repeat=3):
        assert exact[exact[i, j], k] == exact[i, exact[j, k]]
        assert exact[i, j] == data.LEFT[i // 2, j // 2] ^ (i & 1) ^ (j & 1)
    # Enumerate every prefix through L=8 from its parent, with no sampling.
    words = np.empty((1, 0), dtype=np.uint8)
    expected = np.zeros(1, dtype=np.uint8)
    for _ in range(8):
        token = np.tile(np.arange(6, dtype=np.uint8), len(words))
        words = np.column_stack([np.repeat(words, 6, 0), token])
        expected = exact[token + 2, np.repeat(expected, 6)]
        q, z = data.labels(words)
        np.testing.assert_array_equal(q, expected)
        np.testing.assert_array_equal(
            z, ((words // 2 + 1).astype(int) * (1 - 2 * (words.astype(int) % 2))).sum(1) % 8
        )
    assert exact[4, 2] == 7 and exact[2, 4] == 6
    assert (exact[np.arange(2, 8), np.arange(2, 8) ^ 1] == 0).all()


def test_constructed_oracles_and_long_words():
    words = np.random.default_rng(42).integers(6, size=(96, 512))
    q, z = data.labels(words)
    basis = torch.eye(4, dtype=torch.float64).repeat_interleave(2, dim=0)
    basis[1::2] *= -1
    rot = ref.left(basis)
    h = basis[0].expand(len(words), -1)
    for token in words.T:
        h = (rot[token + 2] @ h[..., None]).squeeze(-1)
    np.testing.assert_array_equal((h @ basis.T).argmax(1), q)
    angle = torch.arange(8, dtype=torch.float64) * torch.pi / 4
    planes = torch.stack([angle.cos(), angle.sin()], -1)
    h = planes[0].expand(len(words), -1)
    for token in words.T:
        h = ref.product(planes[data.STEPS[token] % 8], h)
    np.testing.assert_array_equal((h @ planes.T).argmax(1), z)


def test_disjoint_balanced_and_reproducible():
    plan = runner.protocol("smoke")
    book, train, diag, test = data.streams(plan)
    assert runner.manifest((book, train, diag, test)) == runner.manifest(data.streams(plan))
    short, train = train[:4], train[4:]
    rng = np.random.default_rng(plan["seed"] + 6)
    for n, b in enumerate(short, 1):
        words = rng.integers(6, size=(2 * plan["pairs"], n), dtype=np.uint8)
        for k, v in data.encode(words, book).items():
            np.testing.assert_array_equal(b[k], v)
    seen = set()
    for block in train + list(diag.values()) + list(test.values()):
        words = book["tokens"].argsort()[block["x"]]
        for word in words:
            assert word.tobytes() not in seen
            seen.add(word.tobytes())
        q, z = data.labels(words)
        for law, idx in zip(data.LAWS, (q, z), strict=True):
            np.testing.assert_array_equal(block[law], book[law][idx])
            assert np.ptp(np.bincount(idx, minlength=8)) == 0
        if "site" in block:
            n = len(block["site"])
            np.testing.assert_array_equal(q[:n] ^ 1, q[n : 2 * n])
            np.testing.assert_array_equal(z[:n], z[n : 2 * n])
            if words.shape[1] in data.LONG:
                assert sum(block["site"] + 1 < words.shape[1] // 4) == n // 2
    assert len(train) == 10
    assert runner.protocol("screen")["seed"] == 819300


@pytest.mark.parametrize("kind", LANES)
def test_real_operators_and_scan_gradients(kind):
    m = build(kind, 123).double()
    a = m.transitions()
    eye = torch.eye(4, dtype=a.dtype).expand_as(a)
    torch.testing.assert_close(a.transpose(-1, -2) @ a, eye, atol=1e-12, rtol=1e-12)
    assert float((a - eye).detach().square().sum(-2).mean().sqrt()) == pytest.approx(0.1, abs=1e-6)
    x = torch.randint(6, (17, 13))
    serial = m(x)
    tree = m(x, tree=True)
    torch.testing.assert_close(m.scan(x, m.transitions(True)), serial, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(serial, tree, atol=1e-12, rtol=1e-12)
    w = torch.randn_like(serial)
    first, second = [
        torch.autograd.grad((pred * w).sum(), tuple(m.parameters())) for pred in (serial, tree)
    ]
    for l, r in zip(first, second, strict=True):
        torch.testing.assert_close(l, r, atol=1e-10, rtol=1e-10)
    swapped = m(x.flip(1))
    if kind == "C":
        torch.testing.assert_close(serial, swapped)
    else:
        assert not torch.allclose(serial, swapped)
    # Every call starts fresh.
    torch.testing.assert_close(m(x[:1]), serial[:1])
    assert sum(p.numel() for p in m.parameters()) == PARAMETERS[kind]


def test_numerics():
    with pytest.raises(ValueError, match="fallback"):
        table(torch.zeros(6, 4, 4), "Q")
    ops = torch.nn.functional.normalize(torch.randn(8192, 4, dtype=torch.float64), dim=1)
    v = torch.randn_like(ops)
    for dtype, tol in [(torch.float64, 1e-12), (torch.float32, 1e-6)]:
        converted = ops.to(dtype)
        result = real_action(converted) @ v.to(dtype).unsqueeze(-1)
        torch.testing.assert_close(
            result.squeeze(-1), ref.product(ops, v).to(dtype), rtol=tol, atol=tol
        )
    for stream in (ops, ops[0].expand_as(ops)):
        high = ref.left(stream).numpy()
        low = real_action(stream.float()).numpy()

        def trajectory(matrices):
            y = np.zeros((len(matrices) + 1, 4), dtype=matrices.dtype)
            y[0, 0] = 1
            for i, a in enumerate(matrices):
                y[i + 1] = a @ y[i]
            return y

        y = trajectory(low)
        assert np.max(np.abs(np.linalg.norm(y, axis=1) - 1)) <= 1e-3
        assert np.linalg.norm(y - trajectory(high), axis=1).max() <= 1e-3


def test_causal_attention_and_costs():
    tiny = build("Tiny", 14)
    x = torch.randint(6, (4, 16))
    alt = x.clone()
    alt[:, 8:] = (alt[:, 8:] + 1) % 6
    torch.testing.assert_close(tiny.hidden(x)[:, :8], tiny.hidden(alt)[:, :8])
    assert tiny(x).shape == (4, 8)
    assert score.resources("Tiny", 32)["useful_mac"] == 11488
    assert score.resources("Tiny", 32)["kv_bytes"] == 1536
    assert score.resources("Q", 32)["serial_mac"] == 2176
    assert (
        score.resources("SO4x4", 32)["tree_node_mult"]
        == 4 * score.resources("Q", 32)["tree_node_mult"]
    )
    assert score.resources("SO4x3", 32)["state_bytes"] == 48
    for a in ARMS:
        assert sum(p.numel() for p in build(a, 123).parameters()) == PARAMETERS[a]


def test_decisions_and_ties():
    plan = runner.protocol("smoke")
    book, _, diag, test = data.streams(plan)

    def perfect(panels):
        out = {}
        for arm, law in product(ARMS, data.LAWS):
            out[arm + "-" + law] = {str(n): np.eye(8)[panel[law]] for n, panel in panels.items()}
        return out

    raw = perfect(diag)
    assert score.gate(score.summarize(raw, diag, book)) == "review_commuting_pair"
    for z in raw["C-Q8"].values():
        z.fill(0)
    assert score.gate(score.summarize(raw, diag, book)) == "expand"
    raw["C-Z8"]["16"].fill(0)
    assert score.gate(score.summarize(raw, diag, book)) == "diagnose_positive_control"
    raw = perfect(test)
    for z in raw["C-Q8"].values():
        z.fill(0)
    raw["Q-Q8"]["512"].fill(0)
    res = score.screen_scores(raw, test, book, plan)
    assert res["verdict"] == "candidate_only" and "Q" in res["candidates"]
    assert res["q8_paired_differences"]["256"]["C"]["lo"] == 1
    raw["C-Z8"]["256"].fill(0)
    assert score.screen_scores(raw, test, book, plan)["verdict"] == "diagnose_positive_control"
    raw["Q-Q8"]["256"].fill(0)
    assert "Q" not in score.screen_scores(raw, test, book, plan)["candidates"]


def test_cpu_smoke_and_integrity(tmp_path):
    out = tmp_path / "smoke"
    with pytest.raises(ValueError, match="probe required"):
        runner.run(out, "screen", runner.pin())
    digest = runner.run(out, "smoke", runner.pin())
    assert runner.verify(out, digest)["verdict"] == "diagnostic_only"
    with pytest.raises(ValueError, match="probe required"):
        runner.run(tmp_path / "blocked", "screen", runner.pin(), out, digest)
    with pytest.raises(FileExistsError):
        runner.run(out, "smoke", runner.pin())
    model = reload("Q", 1, load(out / "Q-Q8-final.npz"), "cpu")
    _, _, _, panels = data.streams(runner.protocol("smoke"))
    actual = runner.predict(model, panels, "cpu")
    for key, v in load(out / "Q-Q8-test.npz").items():
        np.testing.assert_array_equal(v, actual[key])
    receipt = json.loads((out / "report.json").read_text())
    path = out / "scores.json"
    changed = json.loads(path.read_text())
    changed["metrics"]["Q-Q8"]["8"]["both"]["hits"] += 1
    write(path, changed)
    with pytest.raises(ValueError, match="file seal"):
        runner.verify(out, digest)
    receipt["files"][path.name] = sha(path)
    write(out / "report.json", receipt)
    with pytest.raises(ValueError, match="recount mismatch"):
        runner.verify(out, sha(out / "report.json"))


def test_real_probe_then_closed_gate_on_disposable_cpu(tmp_path, monkeypatch):
    # Exercise the actual probe, screen and closed-gate paths without a GPU.
    original = runner.protocol

    def tiny(mode):
        p = original(mode)
        p.update(
            device="cpu",
            seed=600 if mode == "probe" else 610,
            cycles=2 if mode == "probe" else 150,
            warm_cycles=1 if mode == "probe" else 125,
            pairs=16,
            diagnostic=32,
            test=32,
            overfit=5,
            repeats=1,
            draws=100,
        )
        return p

    def zero_step(model, opt, x, y):
        return torch.zeros(2)

    monkeypatch.setattr(runner, "protocol", tiny)
    probe = tmp_path / "probe"
    digest = runner.run(probe, "probe", runner.pin())
    assert runner.verify(probe, digest)["verdict"] == "diagnostic_only"
    monkeypatch.setattr("slrn.c3_fit.update", zero_step)
    out = tmp_path / "screen"
    seal = runner.run(out, "screen", runner.pin(), probe, digest)
    assert runner.verify(out, seal)["verdict"] == "diagnose_positive_control"
    assert not list(out.glob("*-test.npz"))
    assert not list(out.glob("SO4*"))
    assert len(list(out.glob("*-final.npz"))) == 4


def test_registered_trajectory_and_budget(monkeypatch):
    plan = runner.protocol("screen")
    assert (plan["warm_cycles"], plan["cycles"]) == (125, 150)
    assert runner.protocol("probe")["seed"] == 819200
    assert [learning_rate(i, 1250) for i in (0, 1249)] == pytest.approx([0.02, 0.001])
    assert np.all(np.diff([learning_rate(i, 1250) for i in range(1250)]) < 0)

    def fake(cost):
        return {
            "train": {
                str(n): {"counted_flops": cost, "step_s": 1.0} for n in data.WARM + data.LENGTHS
            },
            "eval": {},
        }

    probes = {a: fake(2 if a == "Tiny" else 1) for a in ARMS}
    e = estimate(probes)
    assert e["proxy_cycles"] == 25
    assert e["proxy_step"] == 625
    assert e["proxy_ratio"] == 1
    assert e["four_fit_train_s"] == 5000
    assert e["ten_fit_plus_two_eval_s"] == 12500
    probes["Tiny"] = fake(3)
    with pytest.raises(ValueError, match="coverage"):
        estimate(probes)
    calls = []
    steps = {}

    def record(model, opt, x, y):
        calls.append(opt.param_groups[0]["lr"])
        return torch.zeros(2)

    monkeypatch.setattr("slrn.c3_fit.update", record)

    def save(name, value):
        steps[name] = len(calls)

    fit(
        "Tiny",
        "Q8",
        [{"x": [[0]], "Q8": [1]}] * 1250,
        dict(plan, device="cpu"),
        save,
        lambda *args, **kwargs: None,
        e["proxy_cycles"],
    )
    assert calls == [learning_rate(i, 1250) for i in range(1250)]
    assert steps["Tiny-Q8-budget"] == 625


def test_recurrent_readout():
    x = torch.randint(6, (12, 8))
    for arm in LANES:
        m = build(arm, 17)
        h = m.endpoint(x)
        torch.testing.assert_close(h.norm(dim=-1), torch.ones(len(x)))
        y = m(x)
        torch.testing.assert_close(
            y, 4 * (h @ torch.nn.functional.normalize(m.head.weight, dim=-1).T)
        )
        with torch.no_grad():
            m.head.weight.mul_(3)
        torch.testing.assert_close(y, m(x))
    tiny = build("Tiny", 17)
    torch.testing.assert_close(tiny(x), tiny.hidden(x)[:, -1] @ tiny.head.weight.T)
