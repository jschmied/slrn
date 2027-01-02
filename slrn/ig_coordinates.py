"""Generic invertible coupling fits from visible pairs. No simulator imports."""

import numpy as np
from scipy.optimize import minimize


def chart(x, params, inverse=False):
    # Four alternating bounded additive couplings. Each has three basis functions.
    y = x.copy()
    for i in reversed(range(4)) if inverse else range(4):
        v = np.tanh(y[..., i % 2])
        a, b, c = params[3 * i : 3 * i + 3]
        y[..., 1 - i % 2] += (-1 if inverse else 1) * v * (a + v * (b + v * c))
    return y


def refit(rows, params):
    src = chart(rows[:, :2], params)
    dst = chart(rows[:, 2:], params)
    return np.linalg.lstsq(np.c_[src, np.ones(len(src))], dst, rcond=1e-12)[0]


def predict(x, params, coeff):
    z = chart(x, params)
    return chart(z @ coeff[:2] + coeff[2], params, True)


def objective(params, records):
    # For optimal least squares coefficients the residual is orthogonal to the
    # design. Its first derivative needs no derivative of the coefficients.
    y = records.reshape(-1, 2).copy()
    cache = []
    for i in range(4):
        v = np.tanh(y[:, i % 2])
        a, b, c = params[3 * i : 3 * i + 3]
        cache.append((v, (1 - v * v) * (a + 2 * b * v + 3 * c * v * v)))
        y[:, 1 - i % 2] += v * (a + v * (b + v * c))
    pairs = y.reshape(records.shape)
    grad = np.empty_like(pairs)
    loss = 0.0
    for block, g in zip(pairs, grad, strict=True):
        x = np.c_[block[:, :2], np.ones(len(block))]
        co = np.linalg.lstsq(x, block[:, 2:], rcond=1e-12)[0]
        res = x @ co - block[:, 2:]
        loss += (res**2).sum()
        g[:, :2] = 2 * res @ co[:2].T
        g[:, 2:] = -2 * res
    g = grad.reshape(-1, 2)
    jac = np.empty(12)
    for i in reversed(range(4)):
        v, deriv = cache[i]
        upstream = g[:, 1 - i % 2]
        jac[3 * i : 3 * i + 3] = np.stack((v, v * v, v * v * v)) @ upstream
        g[:, i % 2] += deriv * upstream
    n = records.size // 4
    return loss / n + 1.0e-7 * (params @ params), jac / n + 2.0e-7 * params


def fit(records, iterations=40, starts=2):
    bank = np.asarray(records, dtype=np.float64)
    candidates = []
    seeds = (np.zeros(12), 0.12 * np.sin(np.arange(12) + 1), 0.12 * np.cos(np.arange(12) + 1))
    for x0 in seeds[:starts]:
        result = minimize(
            objective,
            x0,
            args=(bank,),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-1.0, 1.0)] * 12,
            options={"maxiter": iterations, "maxls": 12, "ftol": 1.0e-11},
        )
        if not np.isfinite(result.fun):
            raise ValueError("nonfinite coordinate fit")
        candidates.append(result)
    chosen = min(candidates, key=lambda r: r.fun)
    params = chosen.x
    return (
        params,
        np.stack([refit(r, params) for r in bank]),
        {
            "losses": [float(r.fun) for r in candidates],
            "evaluations": [int(r.nfev) for r in candidates],
            "converged": [bool(r.success) for r in candidates],
        },
    )
