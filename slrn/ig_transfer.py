"""IG-4F paired sensor transfer. Only the evaluator and two controls know the chart."""

# isort: off
from . import ig_restarts as r
from functools import partial
import numpy as np
from scipy.optimize import least_squares

SEED = 891908
f = r.f
t = f.t
check = r.check


def twist(x, strength, inverse=False):
    a = (-1 if inverse else 1) * strength * np.sin(1.7 * np.sum(x * x, axis=-1))
    u, v = x[..., 0], x[..., 1]
    c, s = np.cos(a), np.sin(a)
    return np.stack((c * u - s * v, s * u + c * v), axis=-1)


def control(rows, kind, amplitude):
    def residual(p):
        errors = []
        for row in rows:
            x = f.fit.design(twist(row[:, :2], p[0], True))
            y = twist(row[:, 2:], p[0], True)
            errors.append(x @ np.linalg.lstsq(x, y, rcond=1e-12)[0] - y)
        return np.stack(errors).ravel()

    info = {}
    if kind == "family":
        trials = [
            least_squares(residual, [start], bounds=(-1.0, 1.0), max_nfev=80)
            for start in (-0.75, -0.25, 0.25, 0.75)
        ]
        strength = float(min(trials, key=lambda v: v.cost).x[0])
        info = {
            "losses": [float(v.cost) for v in trials],
            "evaluations": [int(v.nfev) for v in trials],
            "converged": [bool(v.success) for v in trials],
        }
    elif kind == "inverse":
        strength = amplitude
    else:
        raise ValueError("invalid control")

    def chart(x, inverse=False):
        return twist(x, strength, not inverse)

    build = partial(f.fit.refit, chart, False)
    return chart, [build(row) for row in rows], build, 8, info


def stats(x):
    check(np.isfinite(x).all(), "invalid geometry")
    return [float(v) for v in (x.min(), np.median(x), x.max())]


def geometry(data, points, encode, decode):
    _, _, _, _, j, inside, outside, target, *_ = data
    observed = np.vstack((inside[0, :, :2], outside[0, :, :2]))
    np.testing.assert_allclose(observed, encode(points), atol=1.0e-11, rtol=0)
    recovered = decode(observed)
    errors = [float(abs(recovered - points).max()), float(abs(encode(recovered) - observed).max())]
    check(max(errors) < 1.0e-10, "sensor round trip")

    def length(x):
        return np.linalg.norm(x, axis=-1)

    # Successive spiral points are long chords. Also measure local distortion.
    h = 1.0e-6
    jac = np.stack(
        [(encode(points + h * axis) - encode(points - h * axis)) / (2 * h) for axis in np.eye(2)],
        axis=-1,
    )
    singular = np.linalg.svd(jac, compute_uv=False)
    check(float(singular[:, 1].min()) > 0, "singular chart")
    pairs = np.concatenate((inside, outside), axis=1)
    relevant = length(target - inside[j, :, 2:]) > 0.04
    return {
        "roundtrip": errors,
        "radius": stats(length(observed)),
        "latent_radius": stats(length(points)),
        "displacement": stats(length(observed - points)),
        "local_condition": stats(singular[:, 0] / singular[:, 1]),
        "distortion": stats(length(np.diff(observed, axis=0)) / length(np.diff(points, axis=0))),
        "operation": stats(length(pairs[:, :, 2:] - pairs[:, :, :2])),
        "changed": int(relevant.sum()),
    }, relevant


def paired(seed, index):
    # Reuse the original fixture verbatim. Recover its unrounded latent support.
    original = f.fixture(seed, index)
    world, train, refit, edit, j, inside, outside, target, tokens, states, changed = original
    rng = np.random.default_rng([seed, 9081, index])
    strength = float(rng.uniform(0.35, 0.8) * rng.choice([-1, 1]))
    old = t.view(world, True)
    render = partial(twist, strength=strength)
    source = world["x"]

    def step(x, i):
        y = x @ world["mats"][i].T + world["shift"][i]
        z = t.independent(world, x[:, 0] + 1j * x[:, 1], i)
        np.testing.assert_allclose(y, f.scale.xy(z), atol=1.0e-11, rtol=0)
        np.testing.assert_allclose(
            render(y),
            f.scale.xy(z * np.exp(1j * strength * np.sin(1.7 * abs(z) ** 2))),
            atol=1.0e-10,
            rtol=0,
        )
        return y

    def pairs(x, i, encode):
        return np.column_stack((encode(x), encode(step(x, i))))

    def supports(encode):
        all_rows = (
            np.stack([pairs(x, i, encode) for i, x in enumerate(source)])
            .astype(np.float32)
            .astype(float)
        )
        active = all_rows[:2][world["perm"]]
        return active[:, :128], active[:, 128:], all_rows[2, :128]

    check(int(world["perm"][j]) == 1, "edit alignment")
    for x, y in zip(supports(old.render), (train, refit, edit), strict=True):
        np.testing.assert_array_equal(x, y)
    a, b, c = supports(render)
    revised = a.copy()
    revised[j] = c
    check((a != revised).any(axis=(1, 2)).sum() == 1, "edit count")
    grids = [
        f.scale.xy(f.scale.grid(128, lo, hi, phase))
        for lo, hi, phase in ((0, 1.5, 0.7), (1.5, 1.8, 0.9))
    ]

    def probes(x, encode):
        return np.stack([pairs(x, i, encode) for i in world["perm"]])

    for grid, ref in zip(grids, (inside, outside), strict=True):
        np.testing.assert_allclose(probes(grid, old.render), ref, atol=1.0e-10, rtol=0)
    replacement = step(grids[0], 2)
    np.testing.assert_allclose(old.render(replacement), target, atol=1.0e-10, rtol=0)

    def path(ref, edited):
        x = f.scale.xy(f.scale.grid(32, 0, 1, 0.75))
        raw = [x]
        for token in tokens:
            k = 2 if edited and token == j else int(world["perm"][token])
            x = step(x, k)
            raw.append(x)
        latent = np.stack(raw)
        np.testing.assert_allclose(
            old.render(latent.reshape(-1, 2)).reshape(ref.shape), ref, atol=1.0e-10, rtol=0
        )
        return render(latent)

    alternative = (
        strength,
        a,
        b,
        c,
        j,
        probes(grids[0], render),
        probes(grids[1], render),
        render(replacement),
        tokens,
        path(states, False),
        path(changed, True),
    )
    points = np.vstack(grids)
    g0, m0 = geometry(original, points, old.render, old.inverse)
    g1, m1 = geometry(alternative, points, render, partial(render, inverse=True))
    return original, alternative, {"original": g0, "twisted": g1, "common": int((m0 & m1).sum())}


def make(seed, index):
    original, alternative, info = paired(seed, index)
    results = {
        "original": r.evaluate(original),
        "twisted": r.evaluate(alternative, control),
        "geometry": info,
    }
    for view in ("original", "twisted"):
        for rows in results[view].values():
            check(
                all(row["edit"][1] == info[view]["changed"] for row in rows.values()),
                "edit denominator",
            )
    return results


def work(report, save):
    return r.screen(report, save, make, ("original", "twisted"))


if __name__ == "__main__":
    raise SystemExit(f.cpu.start(__file__, "ig-transfer", SEED, [r.__file__, *r.PINS], 900, work))
