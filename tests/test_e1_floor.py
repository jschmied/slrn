"""E1a-3 contracts on disposable graphs. No curriculum training."""

import numpy as np
import pytest
import torch

from data.dihedral import ORDERS
from data.e1 import generate
from data.e1_floor import checked, graphs, legacy, shortcuts, training, twins
from slrn.e1 import ARMS, CORES, build
from slrn.e1_eval import tensors
from slrn.e1_floor import (
    CHECK,
    GATE_K,
    LIMIT,
    Gate,
    exact_logits,
    exact_step,
    final_panel,
    summarize,
)
from slrn.e1_floor_run import run
from slrn.e1_ladder import ladder


@pytest.fixture(autouse=True, scope="module")
def cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(20)
        yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("law", ORDERS)
def test_equal_halt_and_mixes(law):
    for k in (8, 12, 16):
        b = training(99, law, 1, k, 96, None)
        np.testing.assert_array_equal(np.bincount(b.lengths), [0, 48, 48])
        i = np.flatnonzero(b.lengths == 2)
        children = b.fields[i, b.start[i], 1:3]
        assert b.fields[i[:, None], children, 3].all()
        f = b.fields.copy()
        f[i[0], children[0, 0], 3] = 0
        with pytest.raises(ValueError, match="leaks"):
            checked(b.ids, f, b.start, b.lengths, law)
    fixed = training(99, law, 1, 16, 96, 0)
    assert (np.bincount(fixed.lengths)[1:] == 12).all()
    for d in range(1, 9):
        b = training(99, law, 1, GATE_K, 96, d)
        assert np.count_nonzero(b.lengths == d) == (96 if d == 1 else 48)
        assert b.lengths.max() == d
        for row, root, t in zip(b.fields, b.start, b.lengths, strict=True):
            layer = {root}
            for step in range(1, t + 1):
                assert all(row[j, 3] == (step == t) for j in layer)
                layer = {u for j in layer for u in row[j, 1:3]}
    with pytest.raises(ValueError):
        graphs(3, law, 8, [5])


@pytest.mark.parametrize("law", ORDERS)
@pytest.mark.parametrize("depth", [2, 3])
def test_balanced_twins(law, depth):
    c = 2 * ORDERS[law]
    n = c * c
    b = twins(12, law, 8, depth)
    a = twins(12, law, 8, depth, True)
    np.testing.assert_array_equal(a.ids, b.ids + 512)
    np.testing.assert_array_equal(a.fields, b.fields)
    np.testing.assert_array_equal(b.ids[:n], b.ids[n:])
    assert (b.answer[:n] != b.answer[n:]).all()
    assert (b.route[:n, depth - 1] != b.route[n:, depth - 1]).all()
    i = np.arange(2 * n)
    root = b.fields[i, b.start]
    np.testing.assert_array_equal(root[:n, 1:3], root[n:, 1:3][:, ::-1])
    other = np.arange(8)[None, :] != b.start[:n, None]
    np.testing.assert_array_equal(b.fields[:n][other], b.fields[n:][other])
    second = b.fields[i, b.route[:, 1], 0]
    for codes in np.split(root[:, 0] * c + second, 2):
        np.testing.assert_array_equal(np.sort(codes), np.arange(n))
    if depth == 2:
        assert (root[:n, 0] == root[n:, 0]).all()
        assert (second[:n] != second[n:]).all()
        assert b.fields[i[:, None], root[:, 1:3], 3].all()
        stats = summarize(b, law, {}, True)
        assert stats["succ0"] == stats["halt_child"] == 0.5
        # Twins swap targets but retain the root op and hence the selected edge index.
        assert stats["succ0_both"] == 0.5 and stats["halt_child_both"] == 0.25
        assert 0 < stats["noncommuting_n"] < 2 * n
    else:
        np.testing.assert_array_equal(root[:n, 0] ^ 1, root[n:, 0])
        np.testing.assert_array_equal(b.route[:n, 1], b.route[n:, 1])
        np.testing.assert_array_equal(second[:n], second[n:])


def test_preserve_legacy_inputs_and_shortcut():
    assert len(list(ladder())) == 52
    for spec in ladder():
        k, d, kind, novel = spec
        b = legacy(841301, "D4", spec)
        expected = generate(
            [841301, 2, k, d, ("ordinary", "cycle", "pattern", "fork").index(kind)],
            "D4",
            96,
            k,
            d,
            kind,
            novel,
        )
        for key, x in vars(b).items():
            assert x.tobytes() == getattr(expected, key).tobytes()
    hits = [shortcuts(legacy(841301, "D4", (k, 2, "ordinary", False)), "D4") for k in (8, 16)]
    assert sum(h["halt_child"].sum() for h in hits) == 175
    assert sum(h["succ0"].sum() for h in hits) == 104


def test_gate_failures_and_cap():
    assert (CHECK, LIMIT, GATE_K) == (250, 50000, 16)
    gate = Gate()
    assert not gate.observe({"current": 0.90})
    assert not gate.observe({"current": 0.89})
    assert not gate.observe({"current": 1.0})
    assert gate.observe({"current": 0.90})
    with pytest.raises(ValueError):
        gate.observe({"current": 1.0})
    assert not gate.observe({"current": 1.0, "fork2": 0.89})
    assert gate.streak == 0
    for depth in range(2, 9):
        row = {"current": 0.90, "fork2": 0.90}
        if depth >= 3:
            assert not gate.observe(dict(row, middle3=0.89))
            row["middle3"] = 0.90
        assert not gate.observe(row)
        assert gate.observe(row)
        assert gate.mastered == depth
    assert gate.depth == 8 and not gate.observe(row)


@pytest.mark.parametrize("arm", ARMS)
def test_same_item_views_and_diagnostic(arm):
    model = build(arm, 6)
    b = twins(83, "S3", 8, 2)
    row, arrays = final_panel(model, arm, b, "S3", "cpu", True, False)
    assert row["scores"]["auto"] == pytest.approx(row["accuracy"])
    assert row["scores"]["auto_both"] == pytest.approx(row["both_correct"])
    if arm == "Transformer":
        assert "path_only" in row["scores"] and "indexed" not in row["scores"]
        return
    assert row["scores"]["indexed"] == pytest.approx(row["indexed_time"])
    diff = row["auto_to_true_time"]
    assert diff["rescued"] - diff["lost"] == pytest.approx(
        len(b.start) * (row["oracle_time"] - row["accuracy"])
    )
    if arm in CORES:
        assert row["scores"]["true_key"] == pytest.approx(row["key_time"])
    diag, data = final_panel(model, arm, b, "S3", "cpu", True, True)
    np.testing.assert_array_equal(data["exact_logits"], arrays["indexed_logits"][:, 1])
    assert "auto" not in diag["scores"]
    mixed = training(72, "S3", 7, 8, 8, None)
    x, q = tensors(mixed, "cpu")
    direct = exact_logits(model, mixed, x, q)
    for i, t in enumerate(mixed.lengths):
        route = torch.from_numpy(mixed.route[i : i + 1]).clamp_min(0)
        single = model(x[i : i + 1], q[i : i + 1], forced=route).logits[0, t - 1]
        torch.testing.assert_close(direct[i], single, atol=2e-5, rtol=2e-5)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    assert exact_step(model, opt, mixed, "cpu")["grad"] > 0
    assert all(p.grad is None for p in model.stop.parameters())
    if arm in CORES:
        assert model.pointer.weight.grad is None


def test_reject_fixed_transformer_exact(tmp_path):
    with pytest.raises(ValueError, match="recurrent"):
        run(tmp_path / "unused", "exact", "Transformer", "D4", 841301, "cpu")


@pytest.mark.parametrize("arm", ["SO4x3", "DeltaProduct"])
@pytest.mark.parametrize("k", [8, 16, 64])
def test_whitened_bank_and_gradient(arm, k):
    from slrn.e1_floor import RIDGE, FloorCore

    b = graphs(501, "D4", k, [1, 2, 2])
    x, _ = tensors(b, "cpu")
    keys, raw = x.double().split([48, 105], -1)
    model = FloorCore(arm, 8, True, False).double()
    bank, v = model.load_bank(keys, raw)
    gram = keys @ keys.transpose(1, 2)
    target = keys.transpose(1, 2) @ torch.linalg.solve(
        gram + RIDGE * torch.eye(k, dtype=gram.dtype), v
    )
    torch.testing.assert_close(bank, target, atol=1e-10, rtol=1e-9)
    grad = torch.randn_like(bank)
    weight = model.encode[0].weight
    a = torch.autograd.grad((grad * bank).sum(), weight, retain_graph=True)[0]
    z = torch.autograd.grad((grad * target).sum(), weight)[0]
    torch.testing.assert_close(a, z, atol=1e-10, rtol=1e-9)
    if k <= 16:
        assert (keys @ bank - v).norm() < (gram @ v - v).norm()


@pytest.mark.parametrize("whitened", [False, True])
def test_bank_encoding_controls(whitened):
    from slrn.e1_floor import FloorCore

    b = graphs(151, "S3", 8, [2, 2, 1])
    x, q = tensors(b, "cpu")
    keys, raw = x.split([48, 105], -1)
    baseline = build("SO4x3", 6)
    model = FloorCore("SO4x3", 6, whitened, True)
    model.load_state_dict(baseline.state_dict(), strict=True)
    bank, v = model.load_bank(keys, raw)
    altered = raw.clone()
    altered[:, :, :96].neg_()
    bank2, v2 = model.load_bank(keys, altered)
    torch.testing.assert_close(v[:, :, 96:], v2[:, :, 96:], rtol=0, atol=0)
    torch.testing.assert_close(bank[:, :, 96:], bank2[:, :, 96:], rtol=0, atol=0)
    torch.testing.assert_close(bank[:, :, :96], -bank2[:, :, :96])
    model(x, q).logits.square().sum().backward()
    grad = model.encode[0].weight.grad
    assert grad[:, :96].abs().sum() == 0 and grad[:, 96:].abs().sum() > 0
    assert model.pointer.weight.grad.abs().sum() > 0
    addresses = torch.as_tensor(b.route).clamp_min(0)
    true_key = model(x, q, addresses=addresses)
    torch.testing.assert_close(model(x, q).logits[:, 0], true_key.logits[:, 0])


def test_variant_boundaries(tmp_path):
    with pytest.raises(ValueError, match="variants"):
        run(tmp_path / "unused", "floor", "Loop", "D4", 841301, "cpu", whitened=True)
    with pytest.raises(ValueError, match="variants"):
        run(tmp_path / "unused", "exact", "SO4x3", "D4", 841301, "cpu", clean_encode=True)
