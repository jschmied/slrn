"""Write-side operators and independent FP64 checks in chronological coordinates."""

import math

import torch

from ..bench import require
from ..interference.states import lift
from ..interference.states import write as scan

RIDGE = 1 / 16
ROUTES = ("reverse", "ridge", "centered")


def centered(k):
    # Subtract a common reference before averaging. A large shared key
    # component otherwise costs precision when neighboring rows are close.
    offset = k - k[:, :1]
    h = offset - offset.mean(dim=1, keepdim=True)
    i, j = torch.triu_indices(k.size(-1), k.size(-1), offset=1, device=k.device)
    cross = (k[..., i] * h[..., j] + k[..., j] * h[..., i]) / math.sqrt(2)
    return torch.cat((k * h, cross), dim=-1)


def factor(k):
    gram = k @ k.mT
    gram.diagonal(dim1=-2, dim2=-1).add_(RIDGE)
    return torch.linalg.cholesky(gram)


def write(route, k, u, chol=None):
    if route == "reverse":
        # Reverse only the scan. The model's causal features stay fixed.
        return scan("delta", k.flip(1), u.flip(1))
    if route == "ridge":
        b = torch.cholesky_solve(u, factor(k) if chol is None else chol)
        return (1 + RIDGE) * (k.mT @ b)
    require(route == "centered", "unknown write")
    return centered(k).mT @ u


def read(route, q, state, mean):
    require(route in ROUTES, "unknown read")
    # Keep the FP32 matrix product visible to the expansion audit even
    # when the mean is much larger. Round once at the decoder boundary.
    product = (lift(q) if route == "centered" else q) @ state
    return product.double() + mean.double()


def expansion(route, k, q):
    """Audit only. The primal ridge solve uses the feature axis, unlike the writer."""
    k, q = k.double(), q.double()
    if route == "ridge":
        gram = k.mT @ k
        gram.diagonal(dim1=-2, dim2=-1).add_(RIDGE)
        return (1 + RIDGE) * (q @ torch.linalg.solve(gram, k.mT))
    a = q @ k.mT
    if route == "reverse":
        upper = (k @ k.mT).triu(1)
        return torch.linalg.solve_triangular(upper, a, upper=True, left=False, unitriangular=True)
    require(route == "centered", "unknown expansion")
    return a * (a - a.mean(dim=-1, keepdim=True))


def permutation_error(k, u, state):
    other = write("ridge", k.flip(1), u.flip(1))
    err = (other - state).flatten(1).norm(dim=1) / state.flatten(1).norm(dim=1).clamp_min(1e-8)
    require((err <= 1e-5).all().item(), "ridge order drift")
    return err


def decompose(a, b, u, v, edited):
    """Each change is the difference of two row contributions, including key drift."""
    diff = b.double()[..., None] * v.double()[:, None] - a.double()[..., None] * u.double()[:, None]
    row = diff[torch.arange(len(a), device=a.device), :, edited]
    total = diff.sum(2)
    rest = total - row
    return {
        "rows": diff.norm(dim=-1),
        "edited": row.norm(dim=-1),
        "rest": rest.norm(dim=-1),
        "total": total.norm(dim=-1),
        "inner": (row * rest).sum(-1),
    }
