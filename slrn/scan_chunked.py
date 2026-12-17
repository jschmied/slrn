"""Two-pass parity check for a linear recurrence, independent of the reference step."""

import torch
from torch import Tensor

from .scan_ref import Transition


def chunk_scan(
    advance: Transition,
    initial: Tensor,
    writes: Tensor,
    valid: Tensor,
    reset: Tensor,
    size: int = 32,
) -> Tensor:
    """Scan all chunks from zero in parallel, then add each incoming state's response."""
    batch, length = valid.shape
    if size < 1 or length == 0:
        raise ValueError("positive chunk size and length required")
    parts = (length + size - 1) // size
    shape = initial.shape[1:]

    def chunks(x):
        pad = x.new_zeros(batch, parts * size - length, *x.shape[2:])
        return torch.cat((x, pad), 1).reshape(batch * parts, size, *x.shape[2:])

    w = chunks(writes)
    v = chunks(valid).reshape(batch * parts, size, *([1] * len(shape)))
    clear = chunks(valid & reset).view_as(v)
    local = initial.new_zeros(batch * parts, *shape)
    rows = []
    for t in range(size):
        local = torch.where(v[:, t], advance(local.masked_fill(clear[:, t], 0)) + w[:, t], local)
        rows.append(local)
    partial = torch.stack(rows, 1).reshape(batch, parts, size, *shape)
    carry = initial
    result = []
    for j in range(parts):
        for t in range(min(size, length - j * size)):
            mask = v[j::parts, t]
            carry = torch.where(mask, advance(carry).masked_fill(clear[j::parts, t], 0), carry)
            result.append(partial[:, j, t] + carry)
        carry = result[-1]
    return torch.stack(result, 1)
