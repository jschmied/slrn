"""Isolated A-T backbone for the ten proposed configurations. No stream or runner."""

from contextvars import ContextVar

import torch

from .at_shift_model import ShiftAttention
from .model import QUERY, ToyModel, configurations

NAMESPACE = "at-h2t-v1"
SEED = 13
CONFIGURATIONS = tuple(configurations("A-T"))

# The frozen Block calls attention with just x, masks and KV. Bind the public
# request for this forward only, without modifying Block or storing it in KV.
_query_lag: ContextVar[torch.Tensor] = ContextVar("at_h2t_query_lag")


class _Attention(ShiftAttention):
    def forward(self, x, valid, reset, past):
        return super().forward(x, valid, reset, past, query_lag=_query_lag.get())


class H2TModel(ToyModel):
    """Reuse the complete native blocks, changing only the query rotation."""

    def __init__(self, family: str, permutation: str = "P1"):
        if (family, permutation) not in CONFIGURATIONS:
            raise ValueError("unregistered H2-T configuration")
        super().__init__(family, "A-T", permutation)
        self.family = family
        # The checkpoint identity is (task, variant, permutation). Preserve P1/P2.
        self.variant = f"{NAMESPACE}/{family}"
        for block in self.blocks:
            block.attention = _Attention(block.attention)
        self.register_buffer(
            "_allowed", torch.tensor([8, 16, 24, 31, 128, 160, 192, 224]), persistent=False
        )

    def forward(
        self,
        kind,
        key,
        value,
        lag,
        *,
        valid=None,
        reset=None,
        cache=None,
        traces=None,
        memory_off=False,
    ):
        query = kind == QUERY
        if valid is not None:
            query &= valid
        if not torch.isin(lag[query], self._allowed).all():
            raise ValueError("H2-T permits only near and seen requests")
        token = _query_lag.set(lag.masked_fill(~query, 0))
        try:
            return super().forward(
                kind,
                key,
                value,
                lag,
                valid=valid,
                reset=reset,
                cache=cache,
                traces=traces,
                memory_off=memory_off,
            )
        finally:
            _query_lag.reset(token)
