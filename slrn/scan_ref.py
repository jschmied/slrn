"""FP32 sequential oracle. State at index t includes the write at t."""

from collections.abc import Callable

import torch
from torch import Tensor

Transition = Callable[[Tensor], Tensor]


def step(advance: Transition, state: Tensor, write: Tensor, valid: Tensor, reset: Tensor) -> Tensor:
    mask = (len(state),) + (1,) * (state.ndim - 1)
    previous = state.masked_fill(reset.view(mask), 0)
    return torch.where(valid.view(mask), advance(previous) + write, state)


def scan(
    advance: Transition, state: Tensor, writes: Tensor, valid: Tensor, reset: Tensor
) -> Tensor:
    """Return all states for inspection. Only the last one crosses a chunk boundary."""
    if writes.shape[:2] != valid.shape or reset.shape != valid.shape or not writes.size(1):
        raise ValueError("expected nonempty [batch,time] masks matching writes")
    history = []
    for t in range(writes.size(1)):
        state = step(advance, state, writes[:, t], valid[:, t], reset[:, t])
        history.append(state)
    return torch.stack(history, dim=1)
