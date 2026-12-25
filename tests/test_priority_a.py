import numpy as np
import pytest

from data.priority_a import CONDITIONS, LAWS, interpret, panels, triples, world
from slrn.priority_a import advance, capital, cc, fit_continuous, fit_ids, hits, lookup, polar, unit
from slrn.priority_a_run import plan, run, sha, verify


@pytest.mark.parametrize("law", LAWS)
def test_oracle_and_streams(law):
    w = world(law, 45)
    (x, y), (u, v) = triples(w, 47, "clean")
    op, _ = fit_continuous(x, y, "polar", 1)
    np.testing.assert_allclose(op, w.operators, atol=1e-12)
    np.testing.assert_array_equal(lookup(u, v, len(w.labels))[:, w.symbols], w.symbols[w.action])
    for key, words, target, types in panels(w, 50, True):
        n, filler = map(int, key.split("-"))
        assert words.shape == (2 * len(types), n)
        assert np.all((words == 0).sum(1) == round(n * filler / 100))
        np.testing.assert_array_equal(interpret(w, words), target)
        for a, b in zip(words[::2], words[1::2], strict=True):
            i, j = np.flatnonzero(a != b)
            assert j == i + 1 and a[i] == b[j] and b[i] == a[j]
        assert np.all(target[::2] != target[1::2])
        h = advance(op, w.orbit[0], words)
        np.testing.assert_allclose(h, w.orbit[np.argsort(w.labels)[target]], atol=1e-11)
        assert hits(h @ w.orbit[np.argsort(w.labels)].T, target).all()


@pytest.mark.parametrize("condition", CONDITIONS)
def test_views_match(condition):
    w = world("S5", 1)
    (x, y), (u, v) = triples(w, 2, condition)
    z = w.orbit[np.argsort(w.symbols)]
    np.testing.assert_array_equal(x, z[u])
    np.testing.assert_array_equal(y, z[v])
    t, a, _ = fit_ids(u, v, 120, 5, "CC", 51)
    np.testing.assert_allclose(
        t @ t.transpose(0, 2, 1), np.broadcast_to(np.eye(5), t.shape), atol=1e-11
    )
    assert a.shape == (120, 5)
    assert u.shape == (4, 60 if condition == "sparse" else 120)


def test_nullspace():
    rng = np.random.default_rng(42)
    a = rng.standard_normal((7, 3))
    np.testing.assert_allclose(polar(a @ a.T), np.eye(7), atol=1e-12)
    np.testing.assert_allclose(polar(np.zeros((4, 4))), np.eye(4))


def test_capital():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((18, 4))
    k = x @ x.T
    z, _ = cc(k, 4, 34)
    initial = unit(np.random.default_rng(34).standard_normal(z.shape))
    np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1)
    assert capital(z, k) > capital(initial, k)
    assert not hits(np.ones((5, 4)), np.zeros(5, dtype=int)).any()


def test_seals(tmp_path):
    d = tmp_path / "a"
    run(d, plan("S3", 1, True))
    h = sha(d / "report.json")
    verify(d, h)
    (d / "fit.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(d, h)
