"""Causal grouped query attention with an explicit, per-document KV cache."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import scaled_dot_product_attention


@dataclass
class KV:
    keys: Tensor
    values: Tensor
    positions: Tensor  # -1 for an empty slot, otherwise position within the current document


def rope(x: Tensor, positions: Tensor) -> Tensor:
    exponent = torch.arange(0, 64, 2, device=x.device, dtype=torch.float32) / 64
    angle = positions[:, None, :, None] * (10000.0**-exponent)
    c, s = angle.cos(), angle.sin()
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a * c - b * s, a * s + b * c), dim=-1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, window: int | None):
        super().__init__()
        self.window = window
        self.qkv = nn.Linear(256, 512, bias=False)
        self.out = nn.Linear(256, 256, bias=False)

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
        q = rope(q, pos if query_lag is None else pos - query_lag)
        k = rope(k, pos)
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
        y = scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None], enable_gqa=True)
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
