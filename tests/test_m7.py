import numpy as np
import pytest
import torch

from slrn.m7 import ARMS, ODD, Book, Tracker, exact, product
from slrn.m7_eval import paired, relations
from slrn.m7_run import protocol, run, sha, verify


def test_controls():
    assert len(exact()) == 4


@pytest.mark.parametrize("alphabet,n", [("full", 8), ("gen", 12), ("gen", 32), ("gen", 512)])
def test_twins(alphabet, n):
    b = Book(alphabet, 42)
    x, y = b.panel(np.random.default_rng(77), n, 2)
    np.testing.assert_array_equal(b.label[product(b.ops[x])], y)
    for left, right in zip(x[::2], x[1::2], strict=True):
        i, j = np.flatnonzero(left != right)
        assert j == i + 1 and left[i] == right[j] and left[j] == right[i]
    for v in (y[::2], y[1::2]):
        assert np.all(np.bincount(v) == 2)
    assert np.all(y[::2] != y[1::2])
    if alphabet == "gen":
        assert len(b.reachable(9)) < 120 and len(b.reachable(10)) == 120


@pytest.mark.parametrize("arm", ARMS)
def test_arm(arm):
    torch.set_num_threads(1)
    book = Book("gen", 12)
    m = Tracker(arm, book, 2)
    t = m.tables()
    assert sum(v[0].numel() for v in t) == (48 if m.d == 4 else 54)
    assert m.raw.numel() == 4 * (18 if m.d == 4 else 21)
    assert sum(v.size(1) * v.size(2) for v in t) == 12
    for i, v in enumerate(t):
        expect = np.ones(5) if i or arm not in ("O4", "O5", "HH4") else 1 - 2 * ODD[book.ops]
        np.testing.assert_allclose(
            torch.linalg.det(v).detach().numpy(),
            np.tile(expect[:, None], (1, v.size(1))),
            atol=2e-6,
        )
    assert max(r["orth_max"] for r in relations(book, t)) < 3e-6
    x = torch.tensor([[1, 2, 4, 3], [2, 1, 3, 4]])
    assert torch.equal(m(x), m(torch.cat([x, x[:, :1] * 0], 1)))
    m(x).sum().backward()
    assert torch.isfinite(m.raw.grad).all() and (m.raw.grad.abs().sum(0) > 0).all()


def test_paired():
    a = np.ones(15, dtype=bool)
    assert paired(a, ~a, 1, 100)["low"] == 1


@pytest.mark.parametrize("alphabet", ["full", "gen"])
def test_seals(tmp_path, alphabet):
    d = tmp_path / "run"
    run(d, protocol(alphabet, 0, "cpu"))
    h = sha(d / "report.json")
    verify(d, h)
    (d / "HH4.npz").write_bytes(b"bad")
    with pytest.raises(ValueError):
        verify(d, h)
