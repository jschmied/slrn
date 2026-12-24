"""Dihedral readouts and the stored-parameter-matched real control."""

import math

import torch
from torch import nn

from data.dihedral import alphabet, multiply

from . import c3

MATCHED = "SO4x4r"
LANES = {**c3.LANES, MATCHED: 4}
ARMS = (*LANES, "Tiny")


def parameters(arm, k):
    if arm == "Tiny":
        return 192 + 4 * k
    width = 6 if arm in ("SO4x3", "SO4x4") else 4
    return LANES[arm] * (6 * width + 4 * k)


def restricted(raw):
    a, b, d, f = raw.unbind(-1)
    z = torch.zeros_like(a)
    return c3.table(torch.stack([a, b, z, d, z, f], -1), "SO4x4")


def initialize_restricted():
    noise = torch.randn(6, 4, 4, dtype=torch.float64)

    def displacement(scale):
        ops = restricted(noise * scale)
        return float((ops - torch.eye(4, dtype=ops.dtype)).square().sum(-2).mean().sqrt())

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
        self.head = c3.CosineHead(4 * self.lanes, k, bias=False)
        raw, self.scale = (
            initialize_restricted() if kind == MATCHED else c3.initialize(kind, self.lanes)
        )
        self.raw = nn.Parameter(raw)
        self.register_buffer(
            "start",
            torch.tensor([1.0, 0.0, 1.0, 0.0]).repeat(self.lanes, 1) / math.sqrt(2 * self.lanes),
            persistent=False,
        )

    def transitions(self, tree=False):
        if self.kind == MATCHED:
            return restricted(self.raw)
        return super().transitions(tree)


class Tiny(c3.Tiny):
    def __init__(self, k):
        nn.Module.__init__(self)
        self.head = nn.Linear(4, k, bias=False)
        self.embed = nn.Embedding(6, 4)
        self.blocks = nn.ModuleList([c3.Block(), c3.Block()])


def build(arm, seed, k):
    torch.manual_seed(seed)
    m = Tiny(k) if arm == "Tiny" else Core(arm, k)
    if sum(p.numel() for p in m.parameters()) != parameters(arm, k):
        raise ValueError("parameter drift")
    return m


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
    if law != "group":
        return result
    n = len(book[law]) // 2
    r, ri, s = ops[:3]
    eye = torch.eye(4, dtype=r.dtype).expand_as(r)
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
            delta.reshape(len(x), model.lanes, 4).square().mean((0, 2)).sqrt().tolist()
        )
    return result
