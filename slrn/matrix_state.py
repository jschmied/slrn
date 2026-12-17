"""Outer-product binding controls and shared projection conventions."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import filters


def linear(inputs: int, outputs: int) -> nn.Linear:
    """Bias-free projection with the pilot's fan-in initialization."""
    layer = nn.Linear(inputs, outputs, bias=False, dtype=torch.float32)
    nn.init.normal_(layer.weight, std=1 / math.sqrt(inputs))
    return layer


def rmsnorm_fixed(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)


class MatrixState(nn.Module):
    """M0 and M0-d use the same normalized keys for writing and querying."""

    state_shape = (16, 16)

    def __init__(self, variant: str):
        super().__init__()
        if variant not in ("M0", "M0-d"):
            raise ValueError(f"Unknown matrix variant {variant!r}")
        self.variant = variant
        self.W_key = linear(256, 16)
        self.W_value = linear(256, 16)
        self.W_out = linear(16, 256)
        rows = torch.tensor(filters.decays(), dtype=torch.float32)
        self.register_buffer(
            "a_row", rows if variant == "M0-d" else torch.ones_like(rows), persistent=False
        )

    def initial(self, batch: int) -> Tensor:
        return self.W_key.weight.new_zeros(batch, *self.state_shape)

    def _key(self, x: Tensor) -> Tensor:
        return F.normalize(self.W_key(rmsnorm_fixed(x)), dim=-1, eps=1e-6)

    def write(self, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
        """Return one masked outer product per [batch, time] position."""
        key = self._key(k)
        value = self.W_value(rmsnorm_fixed(v)).tanh() / 4
        outer = key.unsqueeze(-1) * value.unsqueeze(-2)
        return outer.masked_fill(~mask[..., None, None], 0)

    def advance(self, state: Tensor) -> Tensor:
        return self.a_row[:, None] * state

    def unprojected(self, state: Tensor, q: Tensor, ell: Tensor, lag: Tensor) -> Tensor:
        # The matrix controls receive the public offset only through the backbone.
        return (self._key(q).unsqueeze(1) @ state).squeeze(1)

    def read(self, state: Tensor, q: Tensor, ell: Tensor, lag: Tensor) -> Tensor:
        return self.W_out(self.unprojected(state, q, ell, lag))
