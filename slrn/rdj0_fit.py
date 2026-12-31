"""RD-J0 calibration-only controls. No simulator, seeds, case IDs or held answers."""

import numpy as np
from scipy.optimize import least_squares

from . import x5g0_fit as g0


def features(t):
    x, y = t.T
    return np.column_stack((x, y, x * x, x * y, y * y, np.sin(x), np.sin(y), x**3))


def warp(t, params, sign):
    z = t.copy()
    x = t[:, 0]
    z[:, 1] += sign * params[0] * (x * x if len(params) == 1 else np.sin(params[1] * x))
    return z


def dictionary(a):
    x, y = a.T / 0.8
    return np.polynomial.chebyshev.chebvander2d(x, y, [7, 7])


def grouped(x, a, y):
    ops, j, count = np.unique(a, axis=0, return_inverse=True, return_counts=True)
    if len(ops) != 64 or not (count == 16).all():
        raise ValueError("calibration grid")
    rows = j.ravel().argsort(kind="stable").reshape(64, 16)
    return x[rows], ops, y[rows]


def affine(x, y):
    bias = np.ones_like(x[:, :, :1])
    design = np.concatenate((x, bias), axis=-1)
    if np.max(np.linalg.cond(design)) > g0.MAX_COND:
        raise ValueError("insufficient span")
    coef = np.linalg.pinv(design, rcond=g0.RCOND) @ y
    return coef, design @ coef - y


def identify(x, a, y):
    """Fit affine responses and interpolate them in the two public action coordinates."""
    x, ops, y = grouped(x, a, y)
    coef, err = affine(x, y)
    basis = dictionary(ops)
    if np.linalg.cond(basis) > g0.MAX_COND:
        raise ValueError("action span")
    return np.linalg.solve(basis, coef.reshape(64, -1)), float(abs(err).max())


def rollout(program, x, actions):
    n, d, _ = actions.shape
    p = dictionary(actions.reshape(-1, 2)) @ program
    maps = p.reshape(n, d, x.shape[1] + 1, x.shape[1])
    states = []
    for op in maps.transpose(1, 0, 2, 3):
        x = np.einsum("ni,nij->nj", x, op[:, :-1]) + op[:, -1]
        states.append(x)
    return np.stack(states, axis=1)


def projections(o):
    # Fit the disclosed feature Gram matrix without known feature values or mixing.
    sample = o[:48]
    gram = sample @ sample.T
    _, _, v = np.linalg.svd(o, full_matrices=False)

    def residual(p):
        t = sample @ p.reshape(8, 2)
        f = features(t)
        return (f @ f.T - gram).ravel()

    best = None
    for theta in np.arange(4) * np.pi / 4:
        c, s = np.cos(theta), np.sin(theta)
        initial = v[:2].T @ np.array([[c, -s], [s, c]]) / np.sqrt(2)
        sol = least_squares(
            residual,
            initial.ravel(),
            method="lm",
            max_nfev=2400,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        p = sol.x.reshape(8, 2)
        u, _, vt = np.linalg.svd(features(o @ p).T @ o)
        q = u @ vt
        err = float(abs(features(o @ q[:2].T) @ q - o).max())
        if best is None or err < best[0]:
            best = (err, q)
        if err < 1e-9:
            break
    return best


def class_fit(rows):
    """Disclosed union of two observation classes. Fit coefficients using calibration only."""
    x, a, y = rows[:, :8], rows[:, 8:10], rows[:, 10:]
    err, q = projections(np.vstack((y, x)))
    if err > 1e-6:
        return None, {"reconstruction": err, "reason": "unresolved projection"}
    t, u = x @ q[:2].T, y @ q[:2].T
    tx, _, ty = grouped(t, a, u)

    def residual(p):
        def latent(z):
            return warp(z.reshape(-1, 2), p, -1).reshape(z.shape)

        return affine(latent(tx), latent(ty))[1].ravel()

    options = []
    for init, lo, hi in [([0.0], [-1.0], [1.0]), ([0.1, 2.0], [-1.0, 1.4], [1.0, 2.6])]:
        sol = least_squares(
            residual, init, bounds=(lo, hi), gtol=1e-13, ftol=1e-13, xtol=1e-13, max_nfev=60
        )
        options.append((float(abs(sol.fun).max()), sol.x))
    fit, p = min(options, key=lambda pair: pair[0])
    audit = {"reconstruction": err, "residual": fit}
    if fit > 1e-7:
        return None, dict(audit, reason="unresolved state")
    program, _ = identify(warp(t, p, -1), a, warp(u, p, -1))
    return (q, p, program), audit


def predict_class(model, o, a):
    q, p, program = model
    z = rollout(program, warp(o @ q[:2].T, p, -1), a)
    return (features(warp(z.reshape(-1, 2), p, 1)) @ q).reshape(*z.shape[:2], 8)


def consensus(evidence, candidates, forecasts, tol=1e-8):
    """Finite class only. Return a common answer, or a reason for refusal."""
    if len(candidates) != len(forecasts) or not len(candidates):
        raise ValueError("candidate alignment")
    live = [j for j, c in enumerate(candidates) if np.max(abs(evidence - c)) <= tol]
    if not live:
        return "inconsistent", None
    z = np.stack([forecasts[j] for j in live])
    if not np.isfinite(z).all() or np.max(np.ptp(z, axis=0)) > tol:
        return "ambiguous", None
    return "agreed", z[0]


def check_function(inputs, targets, tol=1e-8):
    """Necessary condition for a deterministic map, never a proof of uniqueness."""
    if (
        not np.isfinite(inputs).all()
        or not np.isfinite(targets).all()
        or len(inputs) != len(targets)
    ):
        return "invalid"
    _, indices, inv = np.unique(inputs, axis=0, return_index=True, return_inverse=True)
    if np.max(abs(targets - targets[indices[inv.ravel()]])) > tol:
        return "contradiction"
    return "unverified"
