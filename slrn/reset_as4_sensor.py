"""Paired reset observations and exact linear calibration for finite AS-4."""

from fractions import Fraction
from math import lcm

from .reset_generators import DOMAIN, require


def observe(classes, x, p, q):
    # Hidden indicator and two nuisance directions under an invertible shear.
    # This map depends only on the visible class and the exposure, never the rule.
    u = [int(j == classes[x]) for j in DOMAIN] + [p, q]
    for i in range(10):
        u[i] += u[(i - 1) % 10] + (-1) ** i * u[(i - 3) % 10]
    return tuple(u)


def calibration(classes):
    return tuple(
        tuple(observe(classes, x, sign * (x + 1), sign * (1 - x)) for sign in (-1, 1))
        for x in DOMAIN
    )


def evidence(classes, pair):
    return tuple(
        tuple(observe(classes, row[x], (2 * x - 5) * (1 - 2 * a), 3 + x + a) for x in DOMAIN[:7])
        for a, row in enumerate(pair)
    )


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def difference(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def fit(anchors):
    """OLS from observations to named reset targets. Set free coefficients to zero."""
    require(len(anchors) == 8 and all(len(r) == 2 for r in anchors), "reset count")
    rows = sum(anchors, ())
    cols = list(zip(*rows, strict=True))
    n = len(cols)
    # [X'X | X'Y], with consecutive rows sharing a one-hot target.
    mat = [
        list(map(Fraction, [dot(x, y) for y in cols] + [sum(x[2 * i : 2 * i + 2]) for i in DOMAIN]))
        for x in cols
    ]
    pivots = []
    for j in range(n):
        k = len(pivots)
        i = next((i for i in range(k, n) if mat[i][j]), None)
        if i is None:
            continue
        mat[k], mat[i] = mat[i], mat[k]
        mat[k] = [v / mat[k][j] for v in mat[k]]
        for r in range(n):
            if r != k and mat[r][j]:
                mat[r] = [a - mat[r][j] * b for a, b in zip(mat[r], mat[k], strict=True)]
        pivots.append(j)
    require(not any(any(r) for r in mat[len(pivots) :]), "normal equations")
    scale = lcm(*(x.denominator for r in mat for x in r[n:]))
    weights = tuple(tuple(int(scale * row[n + i]) for row in mat[: len(pivots)]) for i in DOMAIN)
    return pivots, scale, weights


def scores(model, obs):
    pivots, _, weights = model
    x = tuple(obs[i] for i in pivots)
    return tuple(dot(x, w) for w in weights)


def winners(values):
    high = max(values)
    return tuple(i for i, v in enumerate(values) if v == high)


def projected(anchors):
    """Centroids and two orthogonal within-state directions, all integer-scaled."""
    centers = [tuple(a + b for a, b in zip(x, y, strict=True)) for x, y in anchors]
    u, v = (difference(*xy) for xy in anchors[:2])
    w = difference(tuple(dot(u, u) * t for t in v), tuple(dot(u, v) * t for t in u))
    uu, ww = dot(u, u), dot(w, w)
    require(uu * ww > 0, "missing nuisance span")

    def read(obs):
        raw, residual = [], []
        for center in centers:
            delta = difference(tuple(2 * t for t in obs), center)
            dist = dot(delta, delta)
            raw.append(-dist)
            residual.append(dist * uu * ww - dot(delta, u) ** 2 * ww - dot(delta, w) ** 2 * uu)
        return winners(raw), tuple(i for i, d in enumerate(residual) if d == 0)

    return read
