"""Bounded writes and matched reads for the toy memory blocks.

The scan owns time, resets and padding. At each valid position it adds the
corresponding write to advance(state), then reads only rows with a query.
Fixed dynamics and decoder tables are reconstructed from the configuration.
"""

import math

import numpy as np
import torch
from torch import Tensor, nn

from . import filters
from .matrix_state import MatrixState, linear, rmsnorm_fixed

SINGLE_WRITE_VARIANTS = ("A0-abs", "D1-relative")


def _per_mode(values: np.ndarray) -> np.ndarray:
    """Collapse channel-expanded filters to one coefficient per mode."""
    if values.shape[-1] == 16:
        return values
    channels = values.reshape(*values.shape[:-1], 16, 8)
    if not np.all(channels == channels[..., :1]):
        raise ValueError("Expected identical coefficients across each mode's channels")
    return channels[..., 0]


def _complex_scale(state: Tensor, real: Tensor, imag: Tensor) -> Tensor:
    """Multiply real coordinate pairs by per-mode complex scalars."""
    x, y = state.unbind(-1)
    re, im = real.unsqueeze(-1), imag.unsqueeze(-1)
    return torch.stack((re * x - im * y, im * x + re * y), dim=-1)


class _MatchedMemory(nn.Module):
    """Common low-rank factors, tied query path and gated read projection."""

    def __init__(self, variant: str, payload: int, state_shape: tuple[int, ...]):
        super().__init__()
        self.variant = variant
        self.state_shape = state_shape
        self.U_k1 = linear(256, 32)
        self.U_k2 = linear(32, payload)
        self.U_v1 = linear(256, 32)
        self.U_v2 = linear(32, payload)
        self.W_read_a = linear(256, 32)
        self.W_read_b = linear(32, 256)
        self.W_gate = linear(259, 16) if variant != "D1-U" else None

    def initial(self, batch: int) -> Tensor:
        return self.U_k1.weight.new_zeros(batch, *self.state_shape)

    def _key_factor(self, normalized: Tensor) -> Tensor:
        return self.U_k2(self.U_k1(normalized)).tanh()

    def _payload(self, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
        a = self._key_factor(rmsnorm_fixed(k))
        b = self.U_v2(self.U_v1(rmsnorm_fixed(v))).tanh()
        bound = (a + b) / 2 if self.variant in ("A0", "A0-abs") else a * b
        return (bound / math.sqrt(bound.size(-1))).masked_fill(~mask.unsqueeze(-1), 0)

    def _matched(self, state: Tensor, key: Tensor, lag: Tensor) -> Tensor:
        raise NotImplementedError

    def unprojected(self, state: Tensor, q: Tensor, ell: Tensor, lag: Tensor) -> Tensor:
        """Return all 256 gated coordinates before the rank-32 reduction."""
        normalized = rmsnorm_fixed(q)
        matched = self._matched(state, self._key_factor(normalized), lag)
        if self.W_gate is None:
            return matched.flatten(1) / 16
        logits = self.W_gate(torch.cat((normalized, ell), dim=-1))
        gate = logits.softmax(dim=-1)
        return (matched.reshape(-1, 16, 16) * gate.unsqueeze(-1)).flatten(1)

    def read(self, state: Tensor, q: Tensor, ell: Tensor, lag: Tensor) -> Tensor:
        weighted = self.unprojected(state, q, ell, lag)
        return self.W_read_b(self.W_read_a(weighted))


class SpectralState(_MatchedMemory):
    """Diagonal damped rotations with eight complex channels per mode."""

    def __init__(self, variant: str, permutation: str):
        if variant in SINGLE_WRITE_VARIANTS and permutation != "P1":
            raise ValueError("single-write reads require P1")
        super().__init__(variant, payload=256, state_shape=(16, 8, 2))
        theta = _per_mode(filters.angles(permutation)) if variant.startswith("D1") else np.zeros(16)
        self.register_buffer(
            "a", torch.tensor(filters.decays(), dtype=torch.float32), persistent=False
        )
        self.register_buffer("theta", torch.tensor(theta, dtype=torch.float32), persistent=False)

        if variant in ("D0-L", "D1-L"):
            c = _per_mode(filters.ridge_table(variant, permutation))
            pairs = np.stack((c.real, c.imag), axis=-1)
            self.register_buffer(
                "ridge", torch.tensor(pairs, dtype=torch.float32), persistent=False
            )

    def write(self, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
        return self._payload(k, v, mask).unflatten(-1, self.state_shape)

    def advance(self, state: Tensor) -> Tensor:
        rotated = _complex_scale(state, self.theta.cos(), self.theta.sin())
        return self.a[:, None, None] * rotated

    def aligned(self, state: Tensor, lag: Tensor) -> Tensor:
        """Align before key correlation. Only the time decoders see a lag."""
        if self.variant == "D1-relative":
            re, im = state.mean(dim=-2).unbind(-1)
            norm = (re.square() + im.square() + 1e-6).sqrt()
            return _complex_scale(state, re / norm, -im / norm)
        if self.variant in ("D0-L", "D1-L"):
            re, im = self.ridge.index_select(0, lag).unbind(-1)
            return _complex_scale(state, re, -im)  # conjugate of c(Delta)
        if self.variant == "D1-T-phase":
            phase = lag[:, None] * self.theta
            return _complex_scale(state, phase.cos(), -phase.sin())
        return state

    def _matched(self, state: Tensor, key: Tensor, lag: Tensor) -> Tensor:
        if self.variant == "A0-abs":
            key = key.abs()
        return self.aligned(state, lag) * key.unflatten(-1, self.state_shape)


class LegendreState(_MatchedMemory):
    """L16-L shares a 16-channel payload across the coupled LDN basis."""

    def __init__(self, permutation: str):
        super().__init__("L16-L", payload=16, state_shape=(16, 16))
        A_d, b_d = filters.ldn()
        table = filters.ridge_table(self.variant, permutation)
        self.register_buffer("A_d", torch.tensor(A_d, dtype=torch.float32), persistent=False)
        self.register_buffer("b_d", torch.tensor(b_d, dtype=torch.float32), persistent=False)
        self.register_buffer("ridge", torch.tensor(table, dtype=torch.float32), persistent=False)

    def write(self, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
        return self.b_d[:, None] * self._payload(k, v, mask).unsqueeze(-2)

    def advance(self, state: Tensor) -> Tensor:
        return self.A_d @ state

    def _matched(self, state: Tensor, key: Tensor, lag: Tensor) -> Tensor:
        aligned = state * self.ridge.index_select(0, lag).unsqueeze(-1)
        return aligned * key.unsqueeze(1)


def make_memory(variant: str, permutation: str = "P1") -> nn.Module:
    """Build one memory block. Sequence state is always supplied by the caller."""
    if permutation not in ("P1", "P2"):
        raise ValueError(f"Unknown permutation {permutation!r}")
    if variant in ("M0", "M0-d"):
        return MatrixState(variant)
    if variant == "L16-L":
        return LegendreState(permutation)
    if variant in (
        *SINGLE_WRITE_VARIANTS,
        "A0",
        "D0",
        "D1",
        "D0-L",
        "D1-L",
        "D1-U",
        "D1-T-phase",
        "D1-T-noalign",
    ):
        return SpectralState(variant, permutation)
    raise ValueError(f"Unknown memory variant {variant!r}")
