"""Sweep arms on the native CG-K backbone. The caller seeds each construction."""

import math
from functools import partial

from torch import nn

from .cg_k import CGModel, _noop
from .delta_model import DeltaMemory, _DeltaBlock
from .matrix_state import MatrixState, linear
from .shared_model import SharedMemory
from .sweep_config import NAMESPACE, SPECTRAL, HalfSpec, Spec
from .train import digest


class MatrixMemory(SharedMemory):
    """Independent packed M0 sums with the specified key and value widths."""

    def __init__(self, spec: Spec):
        k, v = spec.key_dim, spec.value_dim
        if (k, v) == MatrixState.state_shape:
            # Preserve the native M0 nonpersistent buffer and initialization hash.
            MatrixState.__init__(self, "M0")
        else:
            nn.Module.__init__(self)
            self.W_key = linear(256, k)
            self.W_value = linear(256, v)
            self.W_out = linear(v, 256)
        self.state_shape = (k, v)
        self.variant = spec.name


def _logit(p):
    return math.log(p) - math.log1p(-p)


class SweepDelta(DeltaMemory):
    """Keep the original sparse projections and pre-decay prediction error."""

    def __init__(self, spec: Spec):
        super().__init__(state_shape=(spec.key_dim, spec.value_dim))
        self.variant = spec.name
        if isinstance(spec, HalfSpec):
            self.prediction_scale = spec.prediction_scale
        weight = self.W_beta.weight
        if spec.beta is not None:
            self.W_beta.bias = nn.Parameter(weight.new_full((1,), _logit(spec.beta)))
        if spec.alpha is not None:
            self.alpha_logit = nn.Parameter(weight.new_tensor(_logit(spec.alpha)))


class SweepModel(CGModel):
    def __init__(self, spec: Spec, *, calibration=None, check=_noop):
        if spec.family not in ("matrix", "delta"):
            raise ValueError(f"unknown matrix family {spec.family}")
        if (calibration is not None) != spec.calibrated:
            raise ValueError("calibration must match the sweep specification")
        super().__init__("T1", check=check)
        self.name = spec.name
        self.variant = f"{NAMESPACE}/{spec.name}"
        memory = partial(MatrixMemory if spec.family == "matrix" else SweepDelta, spec)
        self.blocks = nn.ModuleList(_DeltaBlock(block, memory) for block in self.blocks)
        if spec.calibrated:
            from .c2_train import _validate_calibration

            _validate_calibration(calibration)
            if calibration.get("family", spec.family) != spec.family:
                raise ValueError("mismatched Delta calibration")
            self.read_gain_record_sha256 = None
            for block in self.blocks:
                block.register_buffer("read_gain", block.memory.W_key.weight.new_ones(()))
            self.set_read_gains(tuple(calibration["gains"]), digest(calibration))
        check()


def make(spec: Spec, *, calibration=None, check=_noop):
    if spec.family in SPECTRAL:
        from .sweep_d0 import normalized

        return normalized(spec, calibration=calibration, check=check)
    return SweepModel(spec, calibration=calibration, check=check)
