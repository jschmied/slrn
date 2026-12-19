"""Calibrate C2-0 on the original M0 reference histories, without labels or a head."""

import torch

from . import calibrate_gain as pilot
from . import gain
from .cg_k import CGModel, _MemoryBlock, _noop
from .train import digest, prepare

NAMESPACE = "ak-c2-gain-21-22-v1"


class _CalibratedBlock(_MemoryBlock):
    def _scale_read(self, output):
        return output.float() * self.read_gain


class GainModel(CGModel):
    """Identical projections, binding, scan and decoder. One fixed scalar per block."""

    def __init__(self, name, *, calibration, check=_noop):
        if name != "C2-0":
            raise ValueError("expected C2-0")
        super().__init__(name, check=check)
        self.variant = f"{NAMESPACE}/{name}"
        self.read_gain_record_sha256 = None
        for i, block in enumerate(self.blocks):
            scaled = _CalibratedBlock(block, block.memory)
            scaled.register_buffer("read_gain", torch.ones((), dtype=torch.float32))
            self.blocks[i] = scaled
        gains = tuple(calibration["gains"])
        if [pilot.fp32_bits(x) for x in gains] != calibration["fp32_bits"]:
            raise ValueError("calibration bits differ")
        self.set_read_gains(gains, digest(calibration))


@torch.inference_mode()
def calibrate(commit, check=_noop):
    """Run on the original calibration platform. Freeze the result for use on GB10."""
    check()
    original = gain.load_record()
    # Reproduce the archived D0 gains first to verify the M0 reference on this host.
    baseline = pilot.calibrate(commit)
    for k in ("input_sha256", "init_seed", "seeds", "m0", "fp32_bits"):
        if baseline[k] != original[k]:
            raise ValueError(f"pilot calibration mismatch for {k}")
    check()
    with torch.device("cpu"), torch.autocast("cpu", enabled=False):
        batches, fingerprint = pilot.calibration_inputs()
        if fingerprint != original["input_sha256"]:
            raise ValueError("changed calibration inputs")
        prepare(pilot.INIT_SEED, "cpu")
        unit = {"gains": [1.0, 1.0], "fp32_bits": ["3f800000"] * 2}
        model = GainModel("C2-0", calibration=unit, check=check).eval()
        model.head = torch.nn.Identity()
        ratios, gains = [], []
        for i, block in enumerate(model.blocks):
            check()
            ratio = pilot._ratios(model, batches)[i]
            ratios.append(ratio)
            value = pilot.positive(
                torch.tensor(original["m0"][i] / ratio, dtype=torch.float32).item()
            )
            gains.append(value)
            block.read_gain.fill_(value)
        replay = pilot._ratios(model, batches)
        for actual, expected in zip(replay, original["m0"], strict=True):
            if abs(actual - expected) > 2e-5 * expected + 1e-8:
                raise ValueError("C2 gain replay mismatch")
    return {
        "version": NAMESPACE,
        "revision": commit,
        "arm": "C2-0",
        "pilot_sha256": gain.RECORD_SHA256,
        **{k: baseline[k] for k in ("environment", "init_seed", "seeds", "input_sha256", "m0")},
        "c2_sequential": ratios,
        "c2_replay": replay,
        "gains": gains,
        "fp32_bits": [pilot.fp32_bits(x) for x in gains],
    }


def load_record():
    """The GB10 worker uses these exact gains even if its native RNG differs."""
    import json
    from hashlib import sha256
    from pathlib import Path

    raw = Path(__file__).with_name(f"{NAMESPACE}.json").read_bytes()
    if (
        sha256(raw).hexdigest()
        != "9e3ca5a17ccfe63a1cb2925f62d16614028995b28a2bfe649ab3ca372ac12c8f"
    ):
        raise ValueError("C2 calibration file changed")
    record = json.loads(raw)
    if record["input_sha256"] != gain.load_record()["input_sha256"]:
        raise ValueError("C2 calibration input mismatch")
    return record


def preflight(root, check, calibration):
    """Charge a single disposable arm, including two updates and exact restart."""
    from functools import partial

    from . import cg_k_preflight as probe

    plan = probe._Probe(
        model=partial(GainModel, calibration=calibration),
        namespace=NAMESPACE,
        arms=("C2-0",),
        init_seed=21,
        data_seed=22,
        milestones=(977,),
        max_positions=4_022_272,
        read_gains=tuple(calibration["gains"]),
    )
    return probe._preflight(root, check, plan.arms, plan)
