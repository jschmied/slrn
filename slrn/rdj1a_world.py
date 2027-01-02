"""RD-J1A private paired generator and privileged ceilings."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from . import frozen_study as fs
from . import rdj0_controls as controls
from . import rdj0_fit as prior
from . import rdj0_world as w
from . import rdj1a_fit as fit
from .frozen_study import check

DEPTHS = {1: 0.005, 4: 0.01, 16: 0.02, 64: 0.05}
LABEL = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float32)


@dataclass
class Cell:
    renderer: w.Renderer
    rows: np.ndarray
    dev: tuple
    panels: dict
    audit: dict
    gauge: np.ndarray
    law: str
    frame: np.ndarray


def generate(seed, index):
    # Disjoint tagged streams for the two paired worlds. No third-party data or teacher.
    def rng(tag):
        return np.random.default_rng([seed, 731, index, tag])

    r = rng(0)
    frame = w.g1.frame(r)
    gauge = w.g1.frame(r) @ np.diag([1.0, 2.0]) @ w.g1.frame(r)
    renderer = w.Renderer(
        np.linalg.qr(r.normal(size=(8, 8)))[0],
        float(r.choice([-1, 1]) * r.uniform(0.25, 0.55)),
        0.0,
    )
    r = rng(1)
    pool = r.uniform(-0.8, 0.8, (16, 2))
    blocks = []
    for _ in range(8):
        base = r.permutation(16)
        snippets = []
        for offset in r.permutation(16)[:4]:
            z = pool[np.roll(base, offset)] * r.choice([-1, 1], (16, 1))
            snippets.append(np.vstack([z, -z]))
        blocks.append(np.stack(snippets, axis=1))
    actions = np.concatenate(blocks)
    for i in range(4):
        for j in range(i):
            check(
                (actions[:, i] != actions[:, j]).any(1).all()
                and (actions[:, i] != -actions[:, j]).any(1).all(),
                "repeated action pair",
            )
    starts = r.uniform(-0.75, 0.75, (256, 2))
    ops = np.vstack([pool, -pool])
    action_cond = float(np.linalg.cond(fit.poly(ops, 3)))
    check(action_cond < 1e6, "action span")
    r = rng(2)
    dev = (r.uniform(-0.75, 0.75, (64, 2)), r.uniform(-0.8, 0.8, (64, 4, 2)))
    panels = {}
    independent = [ops, dev[1]]
    for depth in DEPTHS:
        r = rng(10 + depth)
        for label, bound in (("fresh", 0.4), ("outside", 0.5)):
            a = w.g1.waypoint(r, 128, bound)[:, :depth]
            check(
                bool((np.max(abs(a[:, 0]), axis=1) > 0.8).all()) == (label == "outside"), "support"
            )
            independent.append(a)
            panels[f"{label}/{depth}"] = (r.uniform(-0.75, 0.75, (128, 2)), a)
        ids = r.random((128, (depth + 3) // 4, 16)).argsort(axis=2)[:, :, :2]
        pair = pool[ids] * r.choice([-1, 1], (*ids.shape, 1))
        seen = np.concatenate([pair, -pair], axis=2).reshape(128, -1, 2)[:, :depth]
        panels[f"seen/{depth}"] = (r.uniform(-0.75, 0.75, (128, 2)), seen)
    r = rng(100)
    a = r.uniform(-0.7, 0.7, (128, 2))
    ab = np.eye(2) * r.uniform(0.60, 0.72, (128, 2, 1))
    twins = r.uniform(-0.75, 0.75, (128, 2))
    panels.update(
        zero=(r.uniform(-0.75, 0.75, (128, 2)), np.zeros((128, 1, 2))),
        inverse=(r.uniform(-0.75, 0.75, (128, 2)), np.stack([a, -a], axis=1)),
        ab=(twins, ab),
        ba=(twins, ab[:, ::-1]),
    )
    w.g1.unique(starts, dev[0], *[x for k, (x, _) in panels.items() if k != "ba"])
    w.g1.unique(*independent, a, -a, ab, np.zeros(2))
    result = {}
    for law in w.LAWS:

        def path(s, u, task=law):
            return w.truth(task, s, u, frame)

        y = path(starts, actions)
        x = np.concatenate([starts[:, None, :], y[:, :-1]], axis=1)
        rows = np.concatenate([renderer.render(x), actions, renderer.render(y)], axis=2)
        conditioning = {}
        for count in (64, 256):
            z, ids, num = np.unique(
                actions[:count].reshape(-1, 2), axis=0, return_inverse=True, return_counts=True
            )
            check(len(z) == 32 and (num == count // 8).all(), "action replication")
            groups = x[:count].reshape(-1, 2)[ids.ravel().argsort().reshape(32, -1)]
            conditioning[str(count * 4)] = [float(np.linalg.cond(fit.aug(g))) for g in groups]
            check(max(conditioning[str(count * 4)]) < 1e6, "affine span")
            for group in groups:
                w.g1.unique(group.astype(np.float32))

        held = {k: (s, u, path(s, u)) for k, (s, u) in panels.items()}
        for key in ("inverse", "zero"):
            s, _, v = held[key]
            check(abs(s - v[:, -1]).max() < 1e-12, "identity oracle")
        gap = held["ab"][2][:, -1] - held["ba"][2][:, -1]
        expect = np.zeros_like(gap)
        if law == "affine":
            expect[:, 0] = -ab[:, 0, 0] * ab[:, 1, 1] / 16
            check(abs(expect[:, 0]).min() > 0.02, "weak twins")
        check(abs(gap - expect).max() < 2e-12, "order oracle")
        for s, _, v in held.values():
            check(abs(renderer.inverse(renderer.render(v)) - v).max() < 1e-8, "oracle inverse")
        # Repeated starts are essential for the J0 no-action contradiction.
        # These private counterfactuals never enter the calibration packet.
        sensor_x = np.repeat(starts[:8], 32, axis=0)
        sensor_a = np.tile(ops, (8, 1))
        sensor_y = path(sensor_x, sensor_a[:, None, :])[:, 0]
        probe = np.column_stack([renderer.render(sensor_x), sensor_a, renderer.render(sensor_y)])
        audit = {
            "action_condition": action_cond,
            "affine_conditions": conditioning,
            "finite": controls.ambiguity(law, renderer, frame),
            "leakage": controls.leakage(probe, rng(110)),
            "split": {k: fs.digest(*v) for k, v in held.items()},
            "frame": fs.digest(frame, gauge, renderer.q, np.array([renderer.alpha])),
            "calibration": fs.digest(rows),
            "check": fs.digest(*dev, path(*dev)),
            "order_gap_min": float(np.linalg.norm(gap, axis=1).min()),
        }
        result[law] = Cell(renderer, rows, (*dev, path(*dev)), held, audit, gauge, law, frame)
    first, second = result.values()
    check(np.array_equal(first.rows[:, 0, :10], second.rows[:, 0, :10]), "paired starts")
    check(np.array_equal(first.rows[:, :, 8:10], second.rows[:, :, 8:10]), "paired actions")
    return result


def affine_head(x, a, y):
    # Same cubic head in every privileged frame. No task-specific switch.
    return fit.ridge(fit.cross(x, a, 3), y - x, 1e-6)


def disclosed(rows):
    x, a, y = rows[:, :8], rows[:, 8:10], rows[:, 10:]
    err, q = prior.projections(np.vstack((y, x)))
    if err > 1e-6:
        return None
    t, u = x @ q[:2].T, y @ q[:2].T
    ids = np.unique(a, axis=0, return_inverse=True)[1].ravel().argsort().reshape(32, -1)

    def residual(p):
        return prior.affine(prior.warp(t, p, -1)[ids], prior.warp(u, p, -1)[ids])[1].ravel()

    opts = []
    for init, lo, hi in [([0.0], [-1.0], [1.0]), ([0.1, 2.0], [-1.0, 1.4], [1.0, 2.6])]:
        sol = least_squares(
            residual, init, bounds=(lo, hi), gtol=1e-13, ftol=1e-13, xtol=1e-13, max_nfev=60
        )
        opts.append((float(abs(sol.fun).max()), sol.x))
    err, p = min(opts, key=lambda v: v[0])
    if err > 1e-7:
        return None
    return q, p, affine_head(prior.warp(t, p, -1), a, prior.warp(u, p, -1))


def ceiling(cell, rows, kind):
    x, a, y = rows[:, :8], rows[:, 8:10], rows[:, 10:]
    r = cell.renderer
    if kind == "exact":

        def advance(h, op):
            return w.g1.explicit(cell.law, h, (op @ cell.frame.T)[:, None])[:, 0]

        return r.inverse, r.render, advance
    if kind == "class":
        found = disclosed(rows)
        if found is None:
            return None
        q, p, coef = found
        return (
            lambda o: prior.warp(o @ q[:2].T, p, -1),
            lambda h: prior.features(prior.warp(h, p, 1)) @ q,
            coef,
        )
    gauge = cell.gauge if kind == "random_frame" else np.eye(2)
    inv = np.linalg.inv(gauge)
    coef = affine_head(r.inverse(x) @ gauge, a, r.inverse(y) @ gauge)
    return lambda o: r.inverse(o) @ gauge, lambda h: r.render(h @ inv), coef
