"""D0 with tied normalized keys, plus three-pass CPU calibration for sweep arms."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from . import calibrate_gain as pilot
from . import gain
from .c2_gain import _CalibratedBlock
from .cg_k import CGModel, _noop, safe_unit
from .model import ToyModel
from .spectral_state import SpectralState
from .sweep_config import NAMESPACE, SPECTRAL, Spec
from .train import digest

_REFERENCE = ("init_seed", "seeds", "input_sha256", "m0")


class _Normalized(SpectralState):
    """Both the Hadamard write and matched read call this same projection."""

    def _key_factor(self, normalized):
        raw = super()._key_factor(normalized)
        unit, _ = safe_unit(raw.unflatten(-1, (-1, self.width)))
        return unit.flatten(-2)


class _Serial(SpectralState):
    """Independent normalization for the native token-by-token ToyModel."""

    def _key_factor(self, normalized):
        raw = self.U_k2(self.U_k1(normalized)).tanh()
        rows = raw.reshape(-1, self.width)
        identity = rows.new_zeros(self.width)
        identity[0] = 1
        small = rows.norm(dim=-1, keepdim=True) < 1e-6
        return torch.where(small, identity, F.normalize(rows, dim=-1, eps=1e-6)).reshape_as(raw)


def _configure(model, spec, calibration, memory):
    if spec.family not in SPECTRAL:
        raise ValueError("expected a normalized D0 family")
    if not calibration or calibration.get("family", spec.family) != spec.family:
        raise ValueError("missing or mismatched D0 calibration")
    if "pilot_sha256" in calibration:
        original = gain.load_record()
        if calibration["pilot_sha256"] != gain.RECORD_SHA256 or any(
            calibration.get(k) != original[k] for k in _REFERENCE
        ):
            raise ValueError("pilot calibration reference mismatch")
    gains = tuple(calibration["gains"])
    if [pilot.fp32_bits(x) for x in gains] != calibration["fp32_bits"]:
        raise ValueError("calibration bits differ")
    model.name = spec.name
    model.variant = f"{NAMESPACE}/{spec.name}"
    model.read_gain_record_sha256 = None
    # T1 constructs exactly D0's local backbone before either memory draws weights.
    for i, block in enumerate(model.blocks):
        block.memory = memory("D0", "P1")
        block.memory.width = 256 if spec.family == "d0_l2" else 2
        if isinstance(model, CGModel):
            block = model.blocks[i] = _CalibratedBlock(block, block.memory)
        block.register_buffer("read_gain", torch.ones((), dtype=torch.float32))
    model.set_read_gains(gains, digest(calibration))
    return model


def normalized(spec: Spec, *, calibration, check=_noop) -> CGModel:
    model = _configure(CGModel("T1", check=check), spec, calibration, _Normalized)
    check()
    return model


def oracle(spec: Spec, *, calibration) -> ToyModel:
    with torch.device("cpu"):
        return _configure(ToyModel("T1"), spec, calibration, _Serial)


@torch.inference_mode()
def calibrate(check=_noop, *, family="d0_l2", factory=None) -> dict:
    """Use the pinned M0 ratios. Two sequential passes and one replay per family."""
    check()
    if factory is None:
        if family not in SPECTRAL:
            raise ValueError("non-spectral calibration requires a factory")
        factory = partial(normalized, Spec(family, family, seed=pilot.INIT_SEED))
    original = gain.load_record()
    if (pilot.INIT_SEED, list(pilot.SEEDS)) != (original["init_seed"], original["seeds"]):
        raise ValueError("pilot calibration seeds changed")
    with (
        torch.device("cpu"),
        torch.autocast("cpu", enabled=False),
        torch.random.fork_rng(devices=[]),
    ):
        batches, fingerprint = pilot.calibration_inputs()
        if (
            fingerprint != original["input_sha256"]
            or len(batches) != 8
            or any(set(b) != set(pilot.FIELDS) or b["kind"].shape != (8, 512) for b in batches)
        ):
            raise ValueError("changed calibration inputs")
        check()
        torch.default_generator.manual_seed(pilot.INIT_SEED)
        unit = {"gains": [1.0, 1.0], "fp32_bits": ["3f800000"] * 2}
        model = factory(calibration=unit, check=check).eval()
        model.head = nn.Identity()
        if len(model.blocks) != 2 or any(
            b.read_gain.dtype != torch.float32
            or b.read_gain.shape != ()
            or b.read_gain.requires_grad
            or b.read_gain.item() != 1.0
            for b in model.blocks
        ):
            raise ValueError("expected two unit FP32 read gains")
        sequential, gains = [], []
        for i, block in enumerate(model.blocks):
            check()
            ratio = pilot._ratios(model, batches)[i]
            sequential.append(ratio)
            block.read_gain.fill_(original["m0"][i] / ratio)
            gains.append(pilot.positive(block.read_gain.item()))
        check()
        replay = pilot._ratios(model, batches)
        for actual, expected in zip(replay, original["m0"], strict=True):
            if abs(pilot.positive(actual) - expected) > 2e-5 * expected + 1e-8:
                raise ValueError("sweep gain replay mismatch")
    check()
    return {
        "version": NAMESPACE,
        "family": family,
        "arm": model.name,
        "pilot_sha256": gain.RECORD_SHA256,
        **{k: original[k] for k in _REFERENCE},
        "positions": 3 * 64 * 512,
        "sequential": sequential,
        "replay": replay,
        "gains": gains,
        "fp32_bits": [pilot.fp32_bits(x) for x in gains],
    }
