"""Private RD-J0 simulator, splits and independent transition checks."""

from dataclasses import dataclass

import numpy as np

from . import frozen_study as fs
from . import x5g1_world as g1
from .frozen_study import check

TOL = 1e-8
LAWS = ("rotation", "affine")
RENDERERS = ("square", "held_sin")


@dataclass(frozen=True)
class Renderer:
    q: np.ndarray
    alpha: float
    beta: float

    def shift(self, x):
        return self.alpha * (np.sin(self.beta * x) if self.beta else x**2)

    def render(self, state):
        x, y = np.moveaxis(state, -1, 0)
        t = y + self.shift(x)
        return np.stack((x, t, x**2, x * t, t**2, np.sin(x), np.sin(t), x**3), axis=-1) @ self.q.T

    def inverse(self, o):
        x, t = np.moveaxis(o @ self.q[:, :2], -1, 0)
        return np.stack([x, t - self.shift(x)], axis=-1)


def generate(seed, n):
    r = g1.rng(seed, 1700)
    relabel = g1.frame(r)
    gauge = g1.frame(r) @ np.diag([1.0, 2.0]) @ g1.frame(r)
    renderers = {}
    for name in RENDERERS:
        q, _ = np.linalg.qr(r.normal(size=(8, 8)))
        alpha = r.choice([-1, 1]) * r.uniform(0.25, 0.55)
        beta = r.uniform(1.6, 2.4) if name == "held_sin" else 0.0
        renderers[name] = Renderer(q, float(alpha), float(beta))
    r = g1.rng(seed, 1701)
    nodes = 0.8 * np.cos((np.arange(8) + 0.5) * np.pi / 8)
    ops = np.stack(np.meshgrid(nodes, nodes), axis=-1).reshape(-1, 2)
    starts = r.uniform(-1.0, 1.0, (16, 2))
    order = r.permutation(1024)
    calibration = (np.tile(starts, (64, 1))[order], np.repeat(ops, 16, axis=0)[order])
    r = g1.rng(seed, 1702)

    def sample():
        return r.uniform(-0.9, 0.9, (n, 2))

    zero = np.zeros((n, 1, 2))
    fresh = g1.waypoint(r, n, 0.35)[:, :16]
    a = r.uniform(-0.7, 0.7, (n, 2))
    # A and B have orthogonal public directions. Signed area survives relabeling.
    ab = np.eye(2) * r.uniform(0.60, 0.72, (n, 2, 1))
    twins = sample()
    panels = {
        "fresh": (sample(), fresh),
        "zero": (sample(), zero),
        "inverse": (sample(), np.stack([a, -a], axis=1)),
        "ab": (twins, ab),
        "ba": (twins, ab[:, ::-1]),
    }
    g1.unique(starts, *[x for name, (x, _) in panels.items() if name != "ba"])
    g1.unique(ops, fresh, a, -a, ab, np.zeros(2))
    return calibration, panels, renderers, relabel, gauge


def truth(law, x, a, frame):
    check(law in LAWS, "unknown law")
    hidden = a @ frame.T
    result = g1.oracle(law, x, hidden)
    check(abs(result - g1.explicit(law, x, hidden)).max() < 2e-12, "composition")
    check(abs(result).max() < 4, "state domain")
    return result


def pack(x, a, y):
    # Return independent, homogeneous buffers, never views into simulator storage.
    rows = np.column_stack((x, a, y))
    check(
        rows.shape == (1024, 18) and rows.dtype == np.float64 and np.isfinite(rows).all(), "schema"
    )
    return np.array(rows, dtype="<f8", order="C", copy=True)


def packets(calibration, renderers, frame):
    x, a = calibration
    result = {}
    for name, renderer in renderers.items():
        for law in LAWS:
            y = truth(law, x, a[:, None, :], frame)[:, 0]
            rows = pack(renderer.render(x), a, renderer.render(y))
            result[name, law] = rows
        first, second = [result[name, law] for law in LAWS]
        check(first[:, :10].tobytes() == second[:, :10].tobytes(), "input label leak")
        check(
            first.strides == second.strides and first.flags.owndata and second.flags.owndata,
            "format leak",
        )
        check(fs.digest(first[:, 10:]) != fs.digest(second[:, 10:]), "identical laws")
    return result
