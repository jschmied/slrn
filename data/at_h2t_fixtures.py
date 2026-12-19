"""Shared hand-built examples for H2-T CPU tests and device parity."""

import torch

from .synthetic import QUERY, TIME, WRITE

NEAR = (8, 16, 24, 31)
SEEN = (128, 160, 192, 224)
T = 384


def events(lags=(31, 160), *, n=4):
    # The first document, padding and future write are deliberately observable
    # if either reset handling or the causal mask regresses.
    kind, key, value, lag = torch.zeros(4, len(lags), 512, dtype=torch.long)
    valid = torch.ones_like(kind, dtype=torch.bool)
    reset = torch.zeros_like(valid)
    valid[:, 12:16] = False
    reset[:, 16] = True
    for i, d in enumerate(lags):
        grid = NEAR if d in NEAR else SEEN
        ages = grid[:2] if n == 2 else (*grid[1:], 1)
        assert d in ages and len(ages) == n
        values = (12, 81, 165, 255)[:n]
        for p, v in zip((3, *(T - a for a in ages), T + 1), (6, *values, 7), strict=True):
            kind[i, p], key[i, p], value[i, p] = WRITE, TIME, v
        kind[i, T], key[i, T], lag[i, T] = QUERY, TIME, d
    return {"kind": kind, "key": key, "value": value, "lag": lag, "valid": valid, "reset": reset}


def edit(fields, *positions):
    value = fields["value"].clone()
    for i, p in positions:
        value[i, p] = (value[i, p] + 1) % 256
    return dict(fields, value=value)
