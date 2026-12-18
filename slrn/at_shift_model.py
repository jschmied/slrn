"""A-T query rotation controls, isolated from the frozen v0.11 modules."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import attention
from .attention import KV
from .model import Cache, ToyModel

# T0/T1 have no spectral permutation. Use this otherwise unused identity
# field so the native checkpoint loader rejects shape-compatible cross-loads.
SHIFT_ID = "at-shift-v1"


class ShiftAttention(nn.Module):
    """Reuse the original projections. Only query coordinates move."""

    def __init__(self, base):
        super().__init__()
        self.window = base.window
        self.qkv = base.qkv
        self.out = base.out

    def forward(
        self,
        x: Tensor,
        valid: Tensor,
        reset: Tensor,
        past: KV | None,
        *,
        query_lag: Tensor | None = None,
    ):
        batch, length, _ = x.shape
        start = torch.zeros(batch, 1, dtype=torch.long, device=x.device)
        if past is not None and past.positions.size(1):
            start = past.positions.amax(1, keepdim=True) + 1
        # A reset belongs to the new document. Padding never consumes a position.
        resets = reset & valid
        doc = resets.cumsum(1)
        count = start + valid.cumsum(1)
        pos = count - torch.where(resets, count - 1, 0).cummax(1).values - 1
        q, k, v = self.qkv(x).view(batch, length, 8, 64).transpose(1, 2).split((4, 2, 2), 1)
        # Only the query phase moves. Visibility and cache coordinates use document time.
        q = attention.rope(q, pos if query_lag is None else pos - query_lag)
        k = attention.rope(k, pos)
        kpos, kdoc, keep = pos, doc, valid
        if past is not None and past.positions.size(1):
            k = torch.cat((past.keys, k), 2)
            v = torch.cat((past.values, v), 2)
            kpos = torch.cat((past.positions, pos), 1)
            kdoc = torch.cat((torch.zeros_like(past.positions), doc), 1)
            keep = torch.cat((past.positions >= 0, valid), 1)
        distance = pos[:, :, None] - kpos[:, None, :]
        allowed = keep[:, None, :] & (doc[:, :, None] == kdoc[:, None, :]) & (distance >= 0)
        if self.window is not None:
            allowed &= distance < self.window
        y = attention.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed[:, None], enable_gqa=True
        )
        # Fully masked queries may yield NaN on some backends. Clear them
        # before projection so they cannot poison the weight gradient.
        y = y.masked_fill(~valid[:, None, :, None], 0)
        y = self.out(y.transpose(1, 2).reshape(batch, length, 256))

        # Retain only the last live document, including its absolute rotary positions.
        keep = keep & (kdoc == doc[:, -1:])
        width = int(keep.sum(1).max())
        if self.window is not None:
            width = min(width, self.window)
        positions, idx = kpos.masked_fill(~keep, -1).topk(width, 1)
        positions = positions.flip(1)
        idx = idx.flip(1)[:, None, :, None].expand(-1, 2, -1, 64)

        def compact(t):
            return t.gather(2, idx).masked_fill(positions[:, None, :, None] < 0, 0)

        return y, KV(compact(k), compact(v), positions)


class ShiftBlock(nn.Module):
    """The memory-free T0/T1 residual path with a public lag input."""

    query_shift = True

    def __init__(self, base):
        super().__init__()
        self.attention = ShiftAttention(base.attention)
        self.norm, self.ff_norm = base.norm, base.ff_norm
        self.up, self.down = base.up, base.down

    def forward(self, x, f, write, query, valid, reset, past, traces, memory_off):
        attended, kv = self.attention(
            self.norm(x), valid, reset, past.kv if past else None, query_lag=f.lag
        )
        local = x + attended
        a, b = self.up(self.ff_norm(local)).chunk(2, -1)
        return local + self.down(F.silu(a) * b), Cache(kv, None, memory_off)


class ShiftModel(ToyModel):
    """Initialize exactly once in native order, preserving parameter names and RNG."""

    def __init__(self, variant: str):
        if variant not in ("T0", "T1"):
            raise ValueError("expected an A-T T0 or T1 control")
        super().__init__(variant, "A-T")
        self.permutation = SHIFT_ID
        self.blocks = nn.ModuleList(ShiftBlock(block) for block in self.blocks)


def is_shifted_control(model):
    """Check the checkpoint namespace and both blocks before accessing streams."""
    return (
        model.task == "A-T"
        and model.variant in ("T0", "T1")
        and model.permutation == SHIFT_ID
        and len(model.blocks) == 2
        and all(getattr(block, "query_shift", False) is True for block in model.blocks)
    )
