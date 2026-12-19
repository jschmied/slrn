"""Independent per-block A-K matrices on the native CG-K backbone."""

import math

from torch import nn

from .aspect_run import FITS, NAMESPACE
from .cg_k import CGModel, _noop
from .delta_model import DeltaMemory, _DeltaBlock
from .matrix_state import linear
from .shared_model import SharedMemory


class LowBetaMemory(DeltaMemory):
    def __init__(self):
        super().__init__()
        self.variant = "Delta-lowbeta"
        self.W_beta.bias = nn.Parameter(self.W_beta.weight.new_full((1,), -math.log(9)))


class AspectMemory(SharedMemory):
    """Reuse the packed sum and M0 outer product without drawing S32 weights."""

    state_shape = (32, 8)

    def __init__(self):
        nn.Module.__init__(self)
        self.variant = "M0-32x8"
        self.W_key = linear(256, 32)
        self.W_value = linear(256, 8)
        self.W_out = linear(8, 256)


class AspectModel(CGModel):
    def __init__(self, name, *, check=_noop):
        if name not in FITS:
            raise ValueError(name)
        super().__init__("T1", check=check)
        self.name = name
        self.variant = f"{NAMESPACE}/{name}"
        memory = LowBetaMemory if name == "Delta-lowbeta" else AspectMemory
        self.blocks = nn.ModuleList(_DeltaBlock(block, memory) for block in self.blocks)
        check()
