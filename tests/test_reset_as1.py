import itertools as it

import numpy as np
import pytest

from slrn import reset_as1 as a


def brute(x, rows, cap):
    if len(rows) == 1:
        return {(0, 0)}
    if not cap:
        return {(len(rows), len(rows))}
    points = set()
    for col in x.T:
        parts = [[i for i in rows if col[i] == y] for y in set(col[rows])]
        if len(parts) < 2:
            continue
        for combo in it.product(*(brute(x, p, cap - 1) for p in parts)):
            m, c = zip(*combo, strict=True)
            points.add((sum(m), sum(c) + len(rows)))
    return points


def frontier(points):
    return {
        (m, c)
        for m, c in points
        if not any((i, j) != (m, c) and i <= m and j <= c for i, j in points)
    }


def costs(d):
    return {(m, v[0]) for m, v in d.items()}


def test_exact():
    x = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 1, 0]])
    s = a.Search(x, [(0, i) for i in range(3)])
    f = s.fixed(3)
    for t in (1, 2, 3):
        fixed = [s.score(p, t, True) for p in it.permutations(range(3))]
        assert costs(f[t]) == frontier({(r["misses"], r["total"]) for r in fixed})
        assert costs(s.adaptive(s.root, t)) == frontier(brute(x, list(range(5)), t))
    depth, tree = s.minimax(s.root, {})
    assert depth == 3
    with pytest.raises(ValueError, match="posterior"):
        s.score((tree[0], ()), 3)


def test_symmetry():
    x, q = a.response(a.rules(3, False))
    assert len(a.controls(x)["ambiguity"]) == 2
    s = a.Search(x, q)
    z = a.Search(x, q, transitive=True)
    assert list(map(costs, s.fixed(4))) == list(map(costs, z.fixed(4, True)))
    for t in range(1, 5):
        assert costs(s.adaptive(s.root, t)) == costs(z.adaptive(z.root, t))
    with pytest.raises(TimeoutError):
        a.Search(x, q, limit=1).fixed(3)


def test_controls():
    r = a.null()
    assert r[8]["candidates"] == 2 and r[9]["certified"] == 13824
    for seed in range(3):
        t = a.positive(seed)["caps"][2]
        assert t["adaptive"][0]["histogram"] == {2: 4}
        assert t["fixed"][0]["histogram"][3] == 2
    assert [len(a.rules(4, b)) for b in (False, True)] == [72, 864]
