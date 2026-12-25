"""Full rotation lanes for the fixed-width comparison. Reuse C3's serial and tree paths."""

import math

import numpy as np
import torch
from torch import nn

from data.c3 import LEFT
from data.dihedral import alphabet, multiply

from . import c3

LANES = {"Q": 4, "C": 4, "SO3x4": 4, "SO4x3": 3, "SO4x2": 2, "SO4x1": 1}
ARMS = tuple(LANES)
FIRST = ("Q", "C")


def resources(arm, k):
    lanes = LANES[arm]
    dim = 3 if arm == "SO3x4" else 4
    width = dim * lanes
    params = 6 * lanes * (4 if arm in FIRST else dim * (dim - 1) // 2)
    return {
        "width": width,
        "transition": params,
        "parameters": params + width * k,
        "state_bytes": 4 * width,
        "step_mac": dim * width,
        "head_mac": width * k,
    }


def so3(raw):
    a, b, c = raw.unbind(-1)
    z = torch.zeros_like(a)
    rows = ((z, -a, -b), (a, z, -c), (b, c, z))
    return torch.matrix_exp(torch.stack([torch.stack(row, -1) for row in rows], -2))


def initialize_so3():
    noise = torch.randn(6, 4, 3, dtype=torch.float64)

    def displacement(scale):
        diff = so3(noise * scale) - torch.eye(3, dtype=noise.dtype)
        return float(diff.square().sum(-2).mean().sqrt())

    lo, hi = 0.0, 0.125
    while displacement(hi) < 0.1:
        hi *= 2
        if hi > 2:
            raise ValueError("initial scale")
    for _ in range(32):
        mid = (lo + hi) / 2
        if displacement(mid) < 0.1:
            lo = mid
        else:
            hi = mid
    return (hi * noise).float(), hi


class Core(c3.Core):
    def __init__(self, kind, k):
        nn.Module.__init__(self)
        self.kind = kind
        self.lanes = LANES[kind]
        self.head = c3.CosineHead(resources(kind, k)["width"], k, bias=False)
        if kind == "SO3x4":
            raw, self.scale = initialize_so3()
            start = [1.0, 0.0, 1.0]
        else:
            raw, self.scale = c3.initialize(kind, self.lanes)
            start = [1.0, 0.0, 1.0, 0.0]
        self.raw = nn.Parameter(raw)
        self.register_buffer(
            "start",
            torch.tensor(start).repeat(self.lanes, 1) / math.sqrt(2 * self.lanes),
            persistent=False,
        )

    def transitions(self, tree=False):
        if self.kind == "SO3x4":
            return so3(self.raw)
        return super().transitions(tree)


def build(arm, plan):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(plan["seed"] + 1)
        model = Core(arm, plan["classes"])
    if sum(p.numel() for p in model.parameters()) != resources(arm, plan["classes"])["parameters"]:
        raise ValueError("parameter drift")
    return model


def restore(arm, plan, weights, device="cpu"):
    model = build(arm, plan)
    model.load_state_dict({k: torch.from_numpy(a) for k, a in weights.items()}, strict=True)
    return model.to(device).eval().requires_grad_(False)


def quaternion(ops, start):
    """Canonical +i,-i,+j,-j,+k,-k in, all 64 ordered relations out."""
    i, j, k = ops[::2]
    eye = torch.eye(i.shape[-1], dtype=i.dtype).expand_as(i)
    central = i @ i
    reps = torch.stack([eye, central, *ops])
    ids = np.arange(8)
    product = LEFT[ids[:, None] // 2, ids[None, :] // 2] ^ (ids[:, None] % 2) ^ (ids[None, :] % 2)
    error = reps[:, None] @ reps[None, :] - reps[product]
    per_lane = torch.linalg.matrix_norm(error) / math.sqrt(i.shape[-1])
    full = per_lane.square().mean(-1).sqrt()

    def summary(x):
        return {"max": float(x.max()), "rms": float(x.square().mean().sqrt())}

    def residual(x):
        return float(x.norm() / math.sqrt(start.numel()))

    axes = {}
    for name, x, negative in zip("ijk", ops[::2], ops[1::2], strict=True):
        axes[name] = {
            "square": residual(x @ x - central),
            "fourth": residual(x @ x @ x @ x - eye),
            "inverse": residual(x @ negative - eye),
            "inverse_left": residual(negative @ x - eye),
            "negative_vs_transpose": residual(negative - x.mT),
        }
    opposite = ((reps[::2] - reps[1::2]) @ start[..., None]).flatten(1).norm(dim=1)
    return {
        "products": summary(full),
        "per_lane": {str(n): summary(v) for n, v in enumerate(per_lane.unbind(-1))},
        "axes": axes,
        "ij": residual(i @ j - k),
        "ji": residual(j @ i - ops[5]),
        "commutator": residual(i @ j @ i.mT @ j.mT - central),
        "central": residual(central - eye),
        "opposite": dict(zip("1ijk", opposite.tolist(), strict=True)),
        "min_opposite": float(opposite.min()),
    }


@torch.no_grad()
def count_replay(model, panel, logits):
    """For every apparent C success recompute one common endpoint from token counts."""
    n = len(panel["site"])
    left, right, _ = np.split(logits, 3)
    target = panel["Q8" if "Q8" in panel else "group"]

    def hit(z, y):
        return (z.argmax(1) == y) & ((z == z.max(1, keepdims=True)).sum(1) == 1)

    indices = np.flatnonzero(hit(left, target[:n]) & hit(right, target[n : 2 * n]))
    result = {}
    if not len(indices):
        return result
    model = model.double()
    ops = model.transitions()
    for r in indices:
        counts = np.bincount(panel["x"][r], minlength=6)
        if not np.array_equal(counts, np.bincount(panel["x"][r + n], minlength=6)):
            raise ValueError("commuting counts")
        h = model.start[..., None]
        for op, count in zip(ops, counts, strict=True):
            h = torch.linalg.matrix_power(op, int(count)) @ h
        z = model.head(h.flatten()).detach().numpy()

        def margin(v):
            a, b = np.sort(v.astype(float))[-2:]
            return float(b - a)

        result[str(r)] = {
            "left_margin": margin(left[r]),
            "right_margin": margin(right[r]),
            "count_margin": margin(z),
            "count_argmax": int(z.argmax()),
            "targets": [int(target[r]), int(target[r + n])],
        }
    return result


@torch.no_grad()
def mechanism(model, book, panel, law):
    """Fixed-word representatives. For cyclic fits the group relators are inapplicable."""
    x = torch.from_numpy(panel["x"][:64].astype("int64"))
    direct = model.endpoint(x)
    model = model.double()
    ops = model.transitions()[torch.as_tensor(book["tokens"])]
    accurate = model.endpoint(x)
    comm = ops[:, None] @ ops[None, :]
    diff = (comm - comm.transpose(0, 1)) @ model.start[..., None]
    result = {
        "max_norm_drift": float((direct.norm(dim=1) - 1).abs().max()),
        "max_fp64_error": float((direct - accurate).abs().max()),
        "commutator_start_rms": float(diff.square().mean().sqrt()),
    }
    if law == "Q8":
        result.update(quaternion(ops, model.start))
    if law != "group":
        return result
    n = len(book[law]) // 2
    r, ri, s = ops[:3]
    eye = torch.eye(r.shape[-1], dtype=r.dtype).expand_as(r)
    power = torch.linalg.matrix_power(r, n - 1)
    reps = torch.stack([torch.linalg.matrix_power(r, a) @ b for a in range(n) for b in (eye, s)])
    ids = torch.arange(2 * n)
    table = multiply(ids[:, None], ids[None, :], n)
    product = reps[:, None] @ reps[None, :] - reps[table]
    points = (reps @ model.start[..., None]).squeeze(-1)

    def residual(v):
        norms = torch.linalg.matrix_norm(v).reshape(-1, model.lanes)
        return {"max": float(norms.max()), "per_lane": norms.amax(0).tolist()}

    result.update(
        product=residual(product),
        min_orbit_distance=float(torch.pdist(points.flatten(1)).min()),
        min_orbit_by_lane=[float(torch.pdist(lane).min()) for lane in points.unbind(1)],
        direct=[residual(a - reps[g]) for a, g in zip(ops, alphabet(n)[0], strict=True)],
        r_n=residual(r @ power - eye),
        s_2=residual(s @ s - eye),
        srs_vs_power=residual(s @ r @ s - power),
        inverse_vs_power=residual(ri - power),
        inverse_vs_transpose=residual(ri - r.mT),
        commutator_by_lane=diff.square().mean((0, 1, 3, 4)).sqrt().tolist(),
    )
    for key, token, count in (("ss", 2, 2), ("rn", 0, n)):
        prefix = torch.full((len(x), count), int(book["tokens"][token]), dtype=torch.long)
        delta = model.endpoint(torch.cat([prefix, x], 1)) - accurate
        result[key + "_prefix_rms"] = float(delta.square().mean().sqrt())
        result[key + "_prefix_by_lane"] = (
            delta.reshape(len(x), model.lanes, -1).square().mean((0, 2)).sqrt().tolist()
        )
    return result
