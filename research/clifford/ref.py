"""CPU oracle for G-C0. Inputs start after projection and tanh, outputs end before gating.

A channel is (1,i) or (1,i,j,k). Matrices act on column vectors. The direct
path works in FP32 or FP64. The independent real action path requires FP64.
"""

from typing import NamedTuple

import torch
from torch import Tensor


def _check(x: Tensor) -> None:
    if x.device.type != "cpu" or x.dtype not in (torch.float32, torch.float64):
        raise ValueError("expected FP32 or FP64 on CPU")
    if x.ndim == 0 or x.shape[-1] not in (2, 4):
        raise ValueError("expected 2 or 4 real coordinates per channel")


def product(a: Tensor, b: Tensor) -> Tensor:
    """Complex or Hamilton product, broadcasting leading dimensions."""
    _check(a)
    _check(b)
    if a.dtype != b.dtype or a.size(-1) != b.size(-1):
        raise ValueError("product requires identical precision and channel width")
    if a.size(-1) == 2:
        s, x = a.unbind(-1)
        t, u = b.unbind(-1)
        return torch.stack((s * t - x * u, s * u + x * t), -1)
    s, x, y, z = a.unbind(-1)
    t, u, v, w = b.unbind(-1)
    return torch.stack(
        (
            s * t - x * u - y * v - z * w,
            s * u + x * t + y * w - z * v,
            s * v - x * w + y * t + z * u,
            s * w + x * v - y * u + z * t,
        ),
        -1,
    )


def conjugate(x: Tensor) -> Tensor:
    _check(x)
    return torch.cat((x[..., :1], -x[..., 1:]), -1)


def _matrix(q: Tensor, sign: int) -> Tensor:
    _check(q)
    if q.size(-1) == 2:
        s, x = q.unbind(-1)
        rows = ((s, -x), (x, s))
    else:
        s, x, y, z = q.unbind(-1)
        rows = (
            (s, -x, -y, -z),
            (x, s, -sign * z, sign * y),
            (y, sign * z, s, -sign * x),
            (z, -sign * y, sign * x, s),
        )
    return torch.stack([torch.stack(row, -1) for row in rows], -2)


def left(r: Tensor) -> Tensor:
    """L(r) x = r x."""
    return _matrix(r, 1)


def right(k: Tensor) -> Tensor:
    """R(k) x = x k."""
    return _matrix(k, -1)


def safe_unit(x: Tensor) -> tuple[Tensor, Tensor]:
    """Return unit channels and a per-channel flag for the constant fallback."""
    _check(x)
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    small = norm < 1e-6
    identity = torch.zeros_like(x)
    identity[..., 0] = 1
    # Keep the inactive branch finite in backward, even at exactly zero.
    unit = x / norm.masked_fill(small, 1)
    return torch.where(small, identity, unit), small.squeeze(-1)


class Trace(NamedTuple):
    states: Tensor
    reads: Tensor
    fallback: Tensor


def scan(
    key: Tensor,
    value: Tensor,
    rotor: Tensor,
    decay: Tensor,
    *,
    write: Tensor,
    query: Tensor,
    valid: Tensor,
    reset: Tensor,
    matrix64: bool = False,
) -> Trace:
    """Inspect every post-event state, masked read and active key fallback.

    key contains the projected key or query for each event. key and value
    have shape [batch,time,modes,channels,width]. Values are scaled here.
    rotor [modes,width] and decay [modes] are shared across channels.
    Masks are boolean [batch,time]. On valid events reset precedes the
    transition and any write. Padding holds the previous state.
    """
    _check(key)
    if key.ndim != 5 or value.shape != key.shape or min(key.shape) < 1:
        raise ValueError("expected matching nonempty [B,T,M,C,D] inputs")
    if any(x.dtype != key.dtype or x.device != key.device for x in (value, rotor, decay)):
        raise ValueError("use one CPU precision")
    if matrix64 and key.dtype != torch.float64:
        raise ValueError("real matrix oracle requires FP64")
    batch, steps, modes, channels, width = key.shape
    if rotor.shape != (modes, width) or decay.shape != (modes,):
        raise ValueError("expected one rotor and decay per mode")
    for mask in (write, query, valid, reset):
        if mask.shape != (batch, steps) or mask.dtype != torch.bool or mask.device != key.device:
            raise ValueError("expected boolean CPU [B,T] masks")
    if (valid & write & query).any():
        raise ValueError("a query cannot write")

    k, fallback = safe_unit(key)
    v = value / (modes * channels * width) ** 0.5
    if matrix64:
        transition = left(rotor[:, None, :])
        writes = (right(k) @ v.unsqueeze(-1)).squeeze(-1)
    else:
        writes = product(v, k)
    writes = writes.masked_fill(~(valid & write)[..., None, None, None], 0)
    state = torch.zeros_like(key[:, 0])
    history = []
    for t in range(steps):
        previous = state.masked_fill(reset[:, t, None, None, None], 0)
        if matrix64:
            advanced = (transition @ previous.unsqueeze(-1)).squeeze(-1)
        else:
            advanced = product(rotor[:, None, :], previous)
        updated = decay[:, None, None] * advanced + writes[:, t]
        state = torch.where(valid[:, t, None, None, None], updated, state)
        history.append(state)
    states = torch.stack(history, 1)
    if matrix64:
        reads = (right(k).transpose(-1, -2) @ states.unsqueeze(-1)).squeeze(-1)
    else:
        reads = product(states, conjugate(k))
    reads = reads.masked_fill(~(valid & query)[..., None, None, None], 0)
    return Trace(states, reads, fallback & (valid & (write | query))[..., None, None])
