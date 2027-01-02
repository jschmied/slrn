"""Audit raw ambiguity, then restrict the invariant to a graded square chart."""

# isort: off
from . import reset_replay as rr
import numpy as np
from scipy.linalg import svd

cpu = rr.cpu
ladder = rr.ladder


class Unidentified(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise Unidentified(reason)


def kernel(a, dim, name, tol=1e-6):
    require(a.shape[0] >= a.shape[1] and np.isfinite(a).all(), name)
    # GESDD can inflate the first numerical zero when returning vectors.
    # Use QR iteration for the values and vectors together, keeping both rank gates.
    _, s, v = svd(a, full_matrices=False, lapack_driver="gesvd")
    keep, drop = s[-dim - 1], s[-dim]
    require(
        keep > 1e-11 * s[0] and drop < tol * keep,
        f"{name} {a.shape} leading={s[0]:.6g} retained={keep:.6g} discarded={drop:.6g}",
    )
    return v[-dim:]


def gradients(w):
    # Linear plus homogeneous quadratic identities. A gradient for each row and relation.
    i, j = np.triu_indices(w.shape[1])
    n = kernel(np.column_stack((w, w[:, i] * w[:, j])), 9, "quadratic relations")
    linear, quadratic = np.split(n, [w.shape[1]], axis=1)
    g = np.broadcast_to(linear, (len(w), *linear.shape)).copy()
    for c, a, b in zip(quadratic.T, i, j, strict=True):
        g[:, :, a] += w[:, b, None] * c
        g[:, :, b] += w[:, a, None] * c
    return g


def subspace(x):
    # Whiten without centering. An invertible ambient remixture now acts orthogonally.
    _, s, v = np.linalg.svd(x, full_matrices=False)
    require(s[-1] > s[0] * 1e-9, "observation rank")
    whiten = v.T / s
    g = gradients(x @ whiten)
    _, s, v = np.linalg.svd(g.reshape(-1, 8), full_matrices=False)
    require(s[6] < 1e-6 * s[5] and s[5] > 1e-5 * s[0], "polynomial support")
    p = whiten @ v[:6].T
    w = x @ p
    g = gradients(w)
    # A linear vector field w -> wB is tangent iff all directional derivatives vanish.
    system = (w[:, None, :, None] * g[:, :, None, :]).reshape(-1, 36)
    basis = kernel(system, 3, "tangent algebra").reshape(3, 6, 6)
    products = basis[:, None] @ basis[None, :]
    comm = (products - products.swapaxes(0, 1)).reshape(3, -1).T
    weights = kernel(comm, 1, "grading center")[0]
    h = np.einsum("i,ijk->jk", weights, basis)
    require(abs(np.trace(h)) > 1e-6, "grading trace")
    h *= 11 / np.trace(h)

    # Degree one coordinates, all three quadratics, and one pure cube.
    def degree(k, n):
        return p @ kernel(h - k * np.eye(6), n, "degree split").T

    u = degree(1, 2)
    second = degree(2, 3)
    cube = x @ degree(3, 1)[:, 0]
    a, b = (x @ u).T
    design = np.column_stack([a**3, 3 * a * a * b, 3 * a * b * b, b**3])
    coef, _, rank, _ = np.linalg.lstsq(design, cube, rcond=1e-11)
    require(rank == 4 and np.linalg.norm(design @ coef - cube) < 1e-6, "cubic residual")
    _, s, v = np.linalg.svd(np.stack([coef[:3], coef[1:]]).T, full_matrices=False)
    require(s[1] < 1e-6 * s[0], "pure cube")
    square = (x @ u @ v[0]) ** 2
    coef = np.linalg.lstsq(x @ second, square, rcond=1e-11)[0]
    require(
        np.linalg.norm(x @ second @ coef - square) < 1e-6 * np.linalg.norm(square),
        "square residual",
    )
    return np.column_stack([u, second @ coef / np.linalg.norm(coef)])


def products(x):
    i, j = np.triu_indices(x.shape[1])
    return x[:, i] * x[:, j] * np.where(i == j, 1.0, 2.0)


def restricted(x, y, p):
    d = products(x @ p) - products(y @ p)
    q = kernel(d, 1, "restricted invariant")[0]
    m = np.zeros((3, 3))
    m[np.triu_indices(3)] = q
    m = m + np.triu(m, 1).T
    require(abs(np.trace(m)) > 1e-8, "trace")
    m /= np.trace(m)
    s, v = np.linalg.eigh(m)
    require(abs(s[0]) < 1e-6 and s[1] > 1e-5, "rank-two positive form")
    factor = (p @ v[:, 1:]) * np.sqrt(s[1:])
    rms = np.sqrt(np.mean(np.sum((np.vstack((x, y)) @ factor) ** 2, axis=1)))
    factor /= rms
    err = np.max(abs(length(x, factor) - length(y, factor)))
    require(err < 1e-6, "pair residual")
    return factor


def length(x, factor):
    return np.linalg.norm(x @ factor, axis=1)


def fit(x, y):
    require(x.ndim == 2 and x.shape == y.shape and x.shape[1] == 8 and len(x) >= 44, "pairs")
    require(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite")
    p = subspace(np.vstack((x, y)))
    return restricted(x, y, p), p


def raw(x, y):
    # Report both raw nullity and the part vanishing on all observed rows.
    w = np.linalg.svd(np.vstack((x, y)), full_matrices=False)[0]
    f = products(w)
    d = f[: len(x)] - f[len(x) :]

    def nullity(a):
        s = np.linalg.svd(a, compute_uv=False)
        return int((s < s[0] * 1e-11).sum())

    n = nullity(d)
    zero = nullity(f)
    return {
        "ambient_nullity": n,
        "zero_forms": zero,
        "observable_dimension": n - zero,
        "unique": n == 1 and zero == 0,
    }


def project(obs, r, factor):
    size = length(obs, factor)
    rr.check(np.all(np.isfinite(size) & (size > 1e-12)), "undefined radius")
    return obs * (r / size)[:, None]


def identify(obs):
    require(obs.ndim == 3 and obs.shape[2] == 8, "observation shape")
    x = obs[:, :-1].reshape(-1, 8).copy()
    y = obs[:, 1:].reshape(-1, 8).copy()
    factor, p = fit(x, y)
    stats = raw(x, y)
    rr.check(not stats["unique"] and stats["observable_dimension"] >= 1, "raw support")
    stats.update(
        pair_sha=rr.digest(x, y),
        pairs=len(x),
        factor=factor.tolist(),
        residual=float(np.max(abs(length(x, factor) - length(y, factor)))),
    )
    # Every comparison uses a common RMS convention on the same rows.
    z = np.vstack((x, y))
    a = np.diag(np.linspace(0.8, 1.3, 8)) + 0.17 * np.roll(np.eye(8), 1, axis=1)
    alt = fit(x @ a, y @ a)[0]
    half = len(x) // 2
    # The 12-trajectory smoke has too few rows for a separate support solve.
    split = fit(x[:half], y[:half])[0] if half >= 44 else restricted(x[:half], y[:half], p)
    stats["independent_half"] = half >= 44
    m = factor @ factor.T
    for name, b in [("reverse", fit(y[::-1], x[::-1])[0]), ("frame", a @ alt), ("half", split)]:
        b = b / np.sqrt(np.mean(length(z, b) ** 2))
        err = float(np.max(abs(length(z, b) - length(z, factor))))
        drift = float(np.linalg.norm(b @ b.T - m) / np.linalg.norm(m))
        rr.check(err < 1e-6 and drift < 1e-4, name + " instability")
        stats[name] = {"length_max": err, "matrix_relative": drift}
    shifted = np.roll(y, 1, axis=0)
    left = project(shifted, length(x, factor), factor)
    right = project(shifted @ a, length(x @ a, alt), alt)
    delta = float(np.max(abs(left @ a - right)))
    rr.check(delta < 1e-5 and np.max(abs(left - shifted)) > 1e-4, "projection equivariance")
    stats["projection_max"] = delta
    stats["refused"] = {}
    for name, b in [("identity", x), ("shifted", shifted)]:
        try:
            fit(x, b)
        except Unidentified as e:
            stats["refused"][name] = str(e)
        else:
            raise ValueError("negative control identified")
    _, s, v = np.linalg.svd(x, full_matrices=False)
    require(s[-1] > 1e-9 * s[0], "whitening rank")
    return stats, {"restricted": factor, "euclidean": np.eye(8), "whitened": v.T / s}


def anchored(enc, read, step, factor):
    f = factor.copy()
    f.setflags(write=False)

    def initialize(obs):
        h = enc(obs)
        return np.column_stack((h, length(read(h), f)))

    def advance(h, a):
        return np.column_stack((step(h[:, :-1], a), h[:, -1]))

    def output(h):
        return project(read(h[:, :-1]), h[:, -1], f)

    return initialize, output, advance


def bound(pred, target, unit, tol):
    # Scoring only. Best possible nonnegative scalar on this output ray.
    denom = (pred * pred).sum(1)
    ratio = np.divide((pred * target).sum(1), denom, out=np.zeros_like(denom), where=denom > 0)
    return cpu.summary(cpu.error(pred * np.maximum(0, ratio[:, None]), target, unit), tol)


def analyze(view, panels, unit, api, poly, native):
    stats, forms = identify(panels["train"][2])
    enc, dec, step = api
    result = {}
    for label, read in [("poly5", poly), ("native", dec)]:
        variants = {
            "plain": (enc, read, step),
            **{k: anchored(enc, read, step, f) for k, f in forms.items()},
        }
        scores = {k: ladder.evaluate(v, view, panels, unit) for k, v in variants.items()}
        plain = scores["plain"]
        if label == "native":
            rr.check(all(native[k] == v for k, v in plain.items()), "baseline")
        rows = {}
        for key, (_, a, o) in panels.items():
            path = rr.trajectory(enc, step, o, a)
            target = o[:, -1]
            tol = ladder.DEPTH.get(a.shape[1], 0.01)
            restart = step(enc(o[:, -2]), a[:, -1])
            row = rows[key] = {}
            for mode, z, t in [("restart", restart, 0.005), ("endpoint", path[:, -1], tol)]:
                pred = read(z)
                old = cpu.error(pred, target, unit)
                row[mode] = {
                    "plain": cpu.summary(old, t),
                    "oracle_ray": bound(pred, target, unit, t),
                }
            for name in forms:
                init, out, advance = variants[name]
                trace = rr.trajectory(init, advance, o, a)
                rr.check(
                    np.array_equal(trace[:, :, :-1], path)
                    and (trace[:, :, -1] == trace[:, 0:1, -1]).all(),
                    "trajectory",
                )
                last = advance(init(o[:, -2]), a[:, -1])
                rr.check(np.array_equal(last[:, :-1], restart), "local trajectory")
                for mode, z, h, t in [
                    ("restart", restart, last, 0.005),
                    ("endpoint", path[:, -1], trace[:, -1], tol),
                ]:
                    old = cpu.error(read(z), target, unit)
                    new = cpu.error(out(h), target, unit)
                    summary = cpu.summary(new, t)
                    if mode == "endpoint":
                        rr.check(summary == scores[name]["panels"][key]["endpoint"], "endpoint")
                    rr.check(summary["within"] <= row[mode]["oracle_ray"]["within"], "ray bound")
                    row[mode][name] = {"score": summary, "paired": rr.paired(old, new, t)}
        ev = [rows[k]["restart"] for k in panels if k not in ("train", "val")]
        passes = {k: sum(w[k]["score"]["passed"] for w in ev) for k in forms}
        passes.update({k: sum(w[k]["passed"] for w in ev) for k in ("plain", "oracle_ray")})
        result[label] = {
            "local_passes": passes,
            "evaluation_panels": len(ev),
            "scores": scores,
            "comparisons": rows,
            "full_rescue": scores["restricted"]["pass"] and not plain["pass"],
        }
    return {"identification": stats, "variants": result}


if __name__ == "__main__":
    raise SystemExit(rr.run(__file__, "square-metric", ("squareD", "squareC"), analyze))
