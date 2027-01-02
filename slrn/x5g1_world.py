"""Evaluator-only X5-G1 generation, preflight and frozen teachers."""

from dataclasses import dataclass

import numpy as np

from . import frozen_study as fs
from . import x5g1_fit as fit


def rng(seed, tag):
    return np.random.default_rng([seed, tag])


def frame(r):
    t = r.uniform(-np.pi, np.pi)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def oracle(task, x, actions):
    u, v = (actions / 4).transpose(2, 0, 1)
    if task == "rotation":
        phase = np.cumsum((u + v) / np.sqrt(2), axis=1)
        w = (x[:, 0] + 1j * x[:, 1])[:, None] * np.exp(1j * phase)
        return np.stack((w.real, w.imag), axis=-1)
    fs.check(task == "affine", "unknown task")
    U, V = np.cumsum(u, axis=1), np.cumsum(v, axis=1)
    shift = np.cumsum(u * (V - v / 2), axis=1)
    return np.stack((x[:, 0, None] + U * x[:, 1, None] + shift, x[:, 1, None] + V), axis=-1)


def explicit(task, x, actions):
    a, b = x.T
    result = []
    for op in actions.transpose(1, 0, 2):
        u, v = op.T / 4
        if task == "rotation":
            t = (u + v) / np.sqrt(2)
            a, b = a * np.cos(t) - b * np.sin(t), a * np.sin(t) + b * np.cos(t)
        else:
            a, b = a + u * b + u * v / 2, b + v
        result.append(np.column_stack((a, b)))
    return np.stack(result, axis=1)


def check_truth(task, panels):
    truth = {}
    for name, (x, actions) in panels.items():
        path = oracle(task, x, actions)
        fs.check(
            np.allclose(path, explicit(task, x, actions), rtol=0, atol=2e-12), "oracle mismatch"
        )
        if name in ("zero", "inverse"):
            fs.check(np.allclose(path[:, -1], x, rtol=0, atol=1e-14), "inverse")
        truth[name] = path
    first, second = panels["ab"][1].transpose(1, 0, 2)
    gap = np.zeros_like(first)
    if task == "affine":
        gap[:, 0] = (second[:, 0] * first[:, 1] - first[:, 0] * second[:, 1]) / 16
        fs.check(np.min(np.abs(gap[:, 0])) >= 0.85**2 / 16, "near tie")
    fs.check(np.allclose(truth["ab"][:, -1] - truth["ba"][:, -1], gap, rtol=0, atol=1e-14), "order")
    return truth


def waypoint(r, n, bound):
    points = r.uniform(-bound, bound, (n, 257, 2))
    if bound == 0.5:
        rows, axis = np.arange(n), r.integers(2, size=n)
        sign = r.choice([-1, 1], n)
        points[rows, 0, axis] = sign * r.uniform(0.41, 0.5, n)
        points[rows, 1, axis] = -sign * r.uniform(0.41, 0.5, n)
    return np.diff(points, axis=1)


def unique(*sets):
    rows = np.concatenate([s.reshape(-1, 2) for s in sets])
    fs.check(len(np.unique(rows, axis=0)) == len(rows), "overlapping split")


@dataclass
class World:
    train: tuple
    calibration: tuple
    short: dict
    panels: dict
    frames: dict
    action: np.ndarray
    manifest: dict


def generate(seed, n):
    r = rng(seed, 0)
    q = frame(r)
    frames = {"orthogonal": q, "condition3": frame(r) @ np.diag([3.0, 1.0]) @ frame(r)}
    action = frame(r)

    def sample(tag, size):
        r = rng(seed, tag)
        return r.uniform(-1, 1, (size, 8, 2)), r.uniform(-0.8, 0.8, (size, 2))

    train = sample(1, 256)
    calibration = sample(2, 48)
    seen, fresh = rng(seed, 3), rng(seed, 4)
    short = {
        "seen": (seen.uniform(-1, 1, (n, 2)), train[1][seen.integers(256, size=(n, 16))]),
        "fresh": (fresh.uniform(-1, 1, (n, 2)), fresh.uniform(-0.8, 0.8, (n, 16, 2))),
    }
    panels = {}
    scales = {}
    for tag, name, bound in ((5, "inside", 0.4), (6, "outside", 0.5)):
        r = rng(seed, tag)
        ops = waypoint(r, n, bound)
        panels[name] = (r.uniform(-1, 1, (n, 2)), ops)
        if name == "outside":
            fs.check((np.max(np.abs(ops[:, 0]), axis=1) > 0.8).all(), "outside support")
        uv = np.cumsum(ops / 4, axis=1)
        shift = np.cumsum(ops[:, :, 0] / 4 * (uv[:, :, 1] - ops[:, :, 1] / 8), axis=1)
        scales[name] = {
            "max_UV": np.abs(uv).max(axis=(0, 1)).tolist(),
            "max_shift": float(np.abs(shift).max()),
        }
        fs.check(np.abs(uv).max() <= 0.25 + 1e-12 and np.abs(shift).max() <= 16 + 1e-12, "bound")
    r = rng(seed, 7)
    a = r.uniform(-1, 1, (n, 2))
    twins = r.choice([-1, 1], (n, 2)) * r.uniform(0.85, 1, (n, 2))
    ab = twins[:, None, :] * np.eye(2)
    starts = r.uniform(-1, 1, (n, 2))
    panels.update(
        zero=(r.uniform(-1, 1, (n, 2)), np.zeros((n, 1, 2))),
        inverse=(r.uniform(-1, 1, (n, 2)), np.stack((a, -a), axis=1)),
        ab=(starts, ab),
        ba=(starts, ab[:, ::-1]),
    )
    unique(train[0], calibration[0], *[x for k, (x, _) in {**short, **panels}.items() if k != "ba"])
    unique(
        train[1],
        calibration[1],
        short["fresh"][1],
        panels["inside"][1],
        panels["outside"][1],
        a,
        -a,
        ab,
        np.zeros(2),
    )
    splits = {
        k: fs.digest(*v)
        for k, v in dict(train=train, calibration=calibration, **short, **panels).items()
    }
    manifest = {"splits": splits, "frames": fs.digest(*frames.values(), action), "scales": scales}
    return World(train, calibration, short, panels, frames, action, manifest)


def teacher(world, task, init):
    x, a = world.train
    q = world.frames["orthogonal"]
    h = x.reshape(-1, 2) @ q.T
    ops = np.repeat(a, 8, axis=0)
    z = ops @ world.action.T
    w = init.normal(0, 0.5, (3, 32))
    d = fit.cross(fit.features(z, w), fit.aug(h))
    target = oracle(task, x.reshape(-1, 2), ops[:, None, :])[:, 0] @ q.T - h
    coef = np.linalg.lstsq(
        np.vstack((d, 1e-5 * np.eye(99))), np.vstack((target, np.zeros((99, 2)))), rcond=None
    )[0]
    return fit.Program("teacher", (w, coef))


def conjugate(native, change):
    w, coef = native.arrays
    inv = np.eye(3)
    inv[:2, :2] = np.linalg.inv(change).T
    transformed = inv @ coef.reshape(33, 3, 2) @ change.T
    return fit.Program("teacher", (w, transformed.reshape(99, 2)))


def observe(world, gauge, model):
    x, a = world.calibration
    z = a @ world.action.T
    h = x @ world.frames[gauge].T
    y = model.step(np.repeat(z, 8, axis=0), h.reshape(-1, 2)).reshape(h.shape)
    return z, h, y


def rollout(model, frame, x, z):
    h = x @ frame.T
    path = np.empty_like(z)
    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(z.shape[1]):
            h = model.step(z[:, i], h)
            path[:, i] = h
        return path @ np.linalg.inv(frame).T
