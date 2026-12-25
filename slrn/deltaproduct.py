"""Single-layer signed DeltaProduct, derived from Siems et al. (2025), §§2,4."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from . import c3, lanes

# Head count, value width, steps. The key width is always three.
SHAPES = {"DP2": (2, 2, 2), "DP1": (2, 2, 1), "DP2-small": (1, 4, 2)}
FIRST = ("Q", "C")
REFERENCES = (*FIRST, "SO4x3")
ARMS = (*REFERENCES, *SHAPES)


def resources(arm, k):
    if arm in REFERENCES:
        r = lanes.resources(arm, k)
        return {
            **r,
            "table_bytes": 6 * 4 * r["step_mac"],
            "start_bytes": r["state_bytes"],
            "exp_blocks": 18 if arm == "SO4x3" else 0,
        }
    m, d, f = SHAPES[arm]
    maps = {"key": 18 * m * f, "value": 6 * m * d * f, "beta": 6 * m * f, "query": 18 * m}
    dense = m * 3 * (3 + d)
    return {
        "maps": maps,
        "parameters": sum(maps.values()) + m * d * k,
        "state_bytes": 12 * m * d,
        "start_bytes": 12 * m * d,
        "table_bytes": 4 * sum(maps.values()),
        "dense_table_bytes": 4 * (6 * dense + maps["query"]),
        "build": {
            "silu": 18 * m * (f + 1),
            "unit3": 6 * m * (f + 1),
            "sigmoid_and_double": 6 * m * f,
            "dense_mul": 6 * m * f * (12 + 3 * d),
            "dense_sub": 54 * m * f,
            "compositions": 6 * m * (f - 1),
        },
        "step_mac": 6 * m * f * d,
        "residual_sub": m * f * d,
        "residual_mul": m * f * d,
        "projection_mac_if_dense": 6 * m * f * (4 + d),
        "query_mac_if_dense": 18 * m,
        "gather_bytes_per_step": 4 * m * f * (4 + d),
        "query_gather_bytes": 12 * m,
        "read_mac": 3 * m * d,
        "head_mac": m * d * k,
        "compose_mac": 27 + 9 * d,
        "compose_add": 3 * d,
        "apply_mac": 9 * m * d,
        "apply_add": 3 * m * d,
    }


def unit(x):
    norm = x.norm(dim=-1, keepdim=True)
    if not ((norm > 1e-12) & norm.isfinite()).all():
        raise ValueError("invalid projection norm")
    return x / norm


def compose(later, earlier):
    """Packed [A | B] maps. A single matmul forms CA and CB together."""
    product = later[..., :3] @ earlier
    return torch.cat((product[..., :3], product[..., 3:] + later[..., 3:]), -1)


def affine(steps):
    k, v, b = steps[..., :3], steps[..., 3:-1], steps[..., -1:]
    t = (k * b).unsqueeze(-1)
    eye = torch.eye(3, dtype=k.dtype, device=k.device)
    maps = torch.cat((eye - t * k.unsqueeze(-2), t * v.unsqueeze(-2)), -1)
    first, *rest = maps.unbind(1)
    for later in rest:
        first = compose(later, first)
    return first


def serial(x, h, steps):
    for token in steps[x].unbind(1):
        for step in token.unbind(1):
            k, v, b = step[..., :3], step[..., 3:-1], step[..., -1:]
            residual = b * (v - (k.unsqueeze(-2) @ h).squeeze(-2))
            h = h + k.unsqueeze(-1) * residual.unsqueeze(-2)
    return h


def readout(h, q):
    return (q.unsqueeze(-2) @ h).flatten(1)


class DeltaProduct(nn.Module):
    def __init__(self, kind, k):
        super().__init__()
        self.kind = kind
        self.scale = None
        m, d, f = SHAPES[kind]
        self.head = c3.CosineHead(4, k, bias=False)

        def draw(width, scale):
            return (torch.randn(m, width, 6, dtype=torch.float64) * scale).float()

        self.Q = nn.Parameter(draw(3, 1 / math.sqrt(3)))
        pairs = [(draw(3, 1 / math.sqrt(3)), draw(d, 0.1 / math.sqrt(d))) for _ in range(f)]
        self.W = nn.Parameter(torch.stack([w for w, _ in pairs]))
        self.V = nn.Parameter(torch.stack([v for _, v in pairs]))
        self.U = nn.Parameter(torch.full((f, m, 1, 6), math.log(199)))
        e = torch.eye(3)
        if m == 2:
            start = torch.stack([e[:, [0, 2]], e[:, [1, 2]]]) / 2
        else:
            start = F.pad(e[:, [0, 2, 1]], (0, 1)).unsqueeze(0) / math.sqrt(3)
        self.register_buffer("start", start, persistent=False)

    def beta(self):
        return 2 * self.U.sigmoid()

    def transitions(self, tree=False):
        if not (self.head.weight.norm(dim=-1) > 1e-12).all():
            raise ValueError("invalid classifier norm")
        q = unit(F.silu(self.Q.permute(2, 0, 1)))
        k = unit(F.silu(self.W.permute(3, 0, 1, 2)))
        steps = torch.cat((k, self.V.permute(3, 0, 1, 2), self.beta().permute(3, 0, 1, 2)), -1)
        return (affine(steps) if tree else steps), q

    def states(self, x, table, path):
        if path == "serial":
            return serial(x, self.start.expand(len(x), -1, -1, -1), table)
        if path == "prefix":
            total = c3.inclusive_scan(table[x], compose)[:, -1]
        elif path == "tree":
            total = c3.reduce_last(table[x], compose)
        else:
            raise ValueError("unknown evaluation path")
        return total[..., :3] @ self.start + total[..., 3:]

    def endpoint(self, x, *, tree=False, operators=None):
        table, q = self.transitions(tree) if operators is None else operators
        return readout(self.states(x, table, "tree" if tree else "serial"), q[x[:, -1]])

    def scan(self, x, operators):
        table, q = operators
        return self.head(readout(self.states(x, table, "prefix"), q[x[:, -1]]))

    def forward(self, x, **kw):
        return self.head(self.endpoint(x, **kw))


def build(arm, plan):
    if arm in REFERENCES:
        return lanes.build(arm, plan)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(plan["seed"] + 1)
        model = DeltaProduct(arm, plan["classes"])
    if sum(p.numel() for p in model.parameters()) != resources(arm, plan["classes"])["parameters"]:
        raise ValueError("parameter drift")
    return model


def restore(arm, plan, weights, device="cpu"):
    model = build(arm, plan)
    model.load_state_dict({k: torch.from_numpy(a) for k, a in weights.items()}, strict=True)
    return model.to(device).eval().requires_grad_(False)
