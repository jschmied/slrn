"""IG-4F blind solvers. Observed pairs only. No generator imports."""

from functools import partial

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist

from . import ig_coordinates as classical
from . import ig_support_data as poly

DIRECT = ("affine", "degree6", "degree10", "cheb10", "sparse10", "kernel")
FACTORS = ("classical", "neural", "cubic", "joint", "geometric")


def design(x):
    return np.column_stack((x, np.ones(len(x))))


def solve(x, y, geo=False):
    if not geo:
        return np.linalg.lstsq(design(x), y, rcond=1e-12)[0]
    # Scaled orthogonal map with either orientation, plus translation.
    u = x - x.mean(0)
    a, s, b = np.linalg.svd(u.T @ (y - y.mean(0)))
    r = (a @ b) * (s.sum() / np.sum(u * u))
    return np.vstack((r, y.mean(0) - x.mean(0) @ r))


def features(x, d, cheb):
    a, b = x.T
    if cheb:
        u, v = [np.polynomial.chebyshev.chebvander(z, d) for z in (a, b)]
        return np.column_stack([u[:, k - j] * v[:, j] for k in range(d + 1) for j in range(k + 1)])
    return np.column_stack([a ** (k - j) * b**j for k in range(d + 1) for j in range(k + 1)])


def direct(kind, row):
    x, y = row[:, :2], row[:, 2:]
    if kind == "kernel":
        x = x.copy()
        w = float(np.median(pdist(x)))

        def gram(z):
            return np.exp(-cdist(z, x, "sqeuclidean") / (2 * w * w))

        c = np.linalg.solve(gram(x) + len(x) * 1e-6 * np.eye(len(x)), y)
        return lambda z: gram(z) @ c, x.nbytes + c.nbytes + 8
    if kind == "affine":
        c = solve(x, y)
        return lambda z: design(z) @ c, c.nbytes
    if kind in ("degree6", "degree10"):
        d = int(kind[6:])
        if d == 10 and len(row) < 128:
            f = features(x, d, False)
            degree = np.repeat(np.arange(11), np.arange(1, 12))
            ridge = np.diag(np.where(degree < 2, 0.0, 1.0e-5 * degree**2))
            c = np.linalg.lstsq(
                np.vstack((f, ridge)), np.vstack((y, np.zeros((66, 2)))), rcond=1e-12
            )[0]
        else:
            c = poly.regress(row, d)
        return lambda z: features(z, d, False) @ c, c.nbytes
    scale = np.maximum(abs(x).max(0), 1e-8)
    f = features(x / scale, 10, True)
    degree = np.repeat(np.arange(11), np.arange(1, 12))

    def fit(ix):
        a = f[:, ix]
        ridge = np.diag(np.where(degree[ix] < 2, 0.0, 1.0e-5 * degree[ix] ** 2))
        return np.linalg.lstsq(
            np.vstack((a, ridge)), np.vstack((y, np.zeros((len(ix), 2)))), rcond=1e-12
        )[0]

    ix = np.arange(f.shape[1])
    c = fit(ix)
    if kind == "sparse10":
        ix = np.r_[0, 1, 2, np.argsort(-np.linalg.norm(c[3:], axis=1), kind="stable")[:25] + 3]
        c = fit(ix)
    return lambda z: features(z / scale, 10, True)[:, ix] @ c, c.nbytes + ix.nbytes + scale.nbytes


def transform(x, p, neural=False, inverse=False, cache=None):
    """Three volume-preserving additive layers with free projection axes."""
    y = x.copy()
    layers = p.reshape(3, -1)
    for layer in layers[::-1] if inverse else layers:
        angle = layer[0]
        u = np.array([np.cos(angle), np.sin(angle)])
        v = np.array([-u[1], u[0]])
        z = y @ u
        if neural:
            a, b, c = layer[1:].reshape(3, 3)
            h = np.tanh(z[:, None] * a + b)
            dh = (1 - h * h) * c
            f = h @ c
            slope = dh @ a
            jac = np.column_stack((dh * z[:, None], dh, h))
        else:
            a, b, c = layer[1:]
            f = z * (a + z * (b + z * c))
            slope = a + z * (2 * b + 3 * c * z)
            jac = np.column_stack((z, z * z, z * z * z))
        if cache is not None:
            cache.append((u, v, y @ v, f, slope, jac))
        y += (-1 if inverse else 1) * f[:, None] * v
    return y


def objective(vector, rows, kind):
    joint = kind == "joint"
    p = vector[:-12] if joint else vector
    cache = []
    pairs = transform(rows.reshape(-1, 2), p, kind == "neural", cache=cache).reshape(rows.shape)
    grad = np.empty_like(pairs)
    loss = 0.0
    extra = []
    for i, block in enumerate(pairs):
        x, y = block[:, :2], block[:, 2:]
        a = vector[-12:].reshape(2, 3, 2)[i] if joint else solve(x, y, kind == "geometric")
        delta = design(x) @ a - y
        loss += np.sum(delta**2)
        grad[i, :, :2] = 2 * delta @ a[:2].T
        grad[i, :, 2:] = -2 * delta
        if joint:
            extra.extend((2 * design(x).T @ delta).ravel())
    g = grad.reshape(-1, 2)
    deriv = np.empty_like(p).reshape(3, -1)
    for j in reversed(range(3)):
        u, v, r, f, slope, jac = cache[j]
        h = g @ v
        deriv[j, 0] = h @ (slope * r) - (g @ u) @ f
        deriv[j, 1:] = jac.T @ h
        g += (h * slope)[:, None] * u
    n = rows.size // 4
    return loss / n + 1e-8 * (p @ p), np.r_[deriv.ravel() / n + 2e-8 * p, np.array(extra) / n]


def discover(rows, kind, iterations=80):
    if kind == "classical":
        p, c, info = classical.fit(rows, iterations, 3)
        return partial(classical.chart, params=p), c, p.nbytes, info
    results = []
    for j in range(3):
        init = np.zeros((3, 10 if kind == "neural" else 4))
        init[:, 0] = np.arange(3) * np.pi / 3 + j * np.pi / 5
        if kind == "neural":
            init[:, 1:7] = [0.5, 1, 1.5, -0.4, 0, 0.4]
        p = init.ravel()
        bounds = [
            (-3.2, 3.2)
            if k % init.shape[1] == 0 or (kind == "neural" and k % 10 < 7)
            else (-1.0, 1.0)
            for k in range(len(p))
        ]
        if kind == "joint":
            p = np.r_[p, np.stack([solve(r[:, :2], r[:, 2:]) for r in rows]).ravel()]
            bounds += [(-8.0, 8.0)] * 12
        result = minimize(
            objective,
            p,
            args=(rows, kind),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": iterations, "maxls": 12, "ftol": 1e-12},
        )
        if not np.isfinite(result.fun):
            raise ValueError("nonfinite factor fit")
        results.append(result)
    winner = min(results, key=lambda r: r.fun)
    p = winner.x[: init.size].copy()
    chart = partial(transform, p=p, neural=kind == "neural")
    c = (
        winner.x[-12:].reshape(2, 3, 2).copy()
        if kind == "joint"
        else np.stack([solve(chart(r[:, :2]), chart(r[:, 2:]), kind == "geometric") for r in rows])
    )
    return (
        chart,
        c,
        p.nbytes,
        {
            "losses": [float(r.fun) for r in results],
            "evaluations": [int(r.nfev) for r in results],
            "converged": [bool(r.success) for r in results],
        },
    )


def slot(chart, coeff):
    def predict(x):
        return chart(design(chart(x)) @ coeff, inverse=True)

    return predict, coeff.nbytes


def refit(chart, geo, row):
    return slot(chart, solve(chart(row[:, :2]), chart(row[:, 2:]), geo))


def acquire(rows, kind, iterations=80):
    if kind in DIRECT:
        build = partial(direct, kind)
        return None, [build(r) for r in rows], build, 0, {}
    if kind not in FACTORS:
        raise ValueError("unknown blind method")
    chart, c, size, info = discover(rows, kind, iterations)
    return (
        chart,
        [slot(chart, a.copy()) for a in c],
        partial(refit, chart, kind == "geometric"),
        size,
        info,
    )
