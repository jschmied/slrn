"""Matrix-only prediction. Explicit record coefficients are audit outputs only."""

import math

import torch

from ..bench import require

ROUTES = ("delta", "quadratic")


def lift(x):
    """Symmetric vectorization of xx^T preserves its Frobenius inner product."""
    d = x.size(-1)
    i, j = torch.triu_indices(d, d, offset=1, device=x.device)
    return torch.cat((x.square(), (x[..., i] * x[..., j]) * math.sqrt(2)), dim=-1)


def write(route, k, u):
    if route == "quadratic":
        return lift(k).transpose(1, 2) @ u
    require(route == "delta", "unknown write")
    state = k.new_zeros(len(k), k.size(-1), u.size(-1))
    for key, value in zip(k.split(1, dim=1), u.split(1, dim=1), strict=True):
        state.add_(key.transpose(1, 2) * (value - key @ state))
    return state


def read(route, q, state, mean):
    require(route in ROUTES, "unknown read")
    return (lift(q) if route == "quadratic" else q) @ state + mean


def expansion(route, k, q):
    # Independent FP64 audit. With chronological keys K, the residual writes
    # satisfy (I + strictly_lower(KKᵀ)) R = U. Solve for coefficients on U.
    k = k.double()
    a = q.double() @ k.transpose(1, 2)
    if route == "quadratic":
        return a.square()
    require(route == "delta", "unknown expansion")
    lower = (k @ k.transpose(1, 2)).tril(-1)
    return torch.linalg.solve_triangular(lower, a, upper=False, left=False, unitriangular=True)


def audit(prediction, mean, coefficients, u):
    ref = coefficients @ u.double()
    error = (prediction.double() - mean.double() - ref).flatten(1).norm(dim=1)
    error = error / ref.flatten(1).norm(dim=1).clamp_min(1e-8)
    require((error <= 1e-5).all().item(), "matrix expansion drift")
    return error
