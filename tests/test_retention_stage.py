"""Exercise the actual half-rule and checkpoint binding with disposable CPU fixtures."""

from dataclasses import asdict, dataclass
from types import SimpleNamespace

import pytest
import torch
from test_wide_train import Tiny, _binding, check, streams  # noqa: F401

from slrn import cg_k_preflight as probe
from slrn import retention_run as job
from slrn import retention_stage as stage
from slrn import sweep_model, sweep_preflight, wide_train
from slrn.sweep_config import HalfSpec


def test_precheck_and_serial_oracle(tmp_path, monkeypatch):
    spec = job.SPECS[0]
    with pytest.raises(ValueError, match="archived gains"):
        sweep_preflight.preflight(tmp_path, check, (spec,))
    work = probe._Work(check)
    stage._one_write(spec, work)
    assert work.positions == 320
    calibration = {
        "family": "delta",
        "arm": spec.name,
        "gains": [10.0, 10.0],
        "fp32_bits": ["41200000"] * 2,
    }
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(spec.seed)
        model = sweep_model.make(spec, calibration=calibration)
        oracle = sweep_preflight._oracle(spec, calibration)
        oracle.load_state_dict(model.state_dict(), strict=True)
        assert all(b.memory.prediction_scale == 0.5 for b in model.blocks)
        result = probe._parity(model, oracle, work)
        assert result["gradients"] and result["cache"]
    monkeypatch.setattr(probe, "_DEVICE", "cpu")
    result = sweep_preflight.preflight(
        tmp_path,
        check,
        (spec,),
        reused={spec.name: calibration},
        precheck=lambda *_: {"initial_state_sha256": "bad"},
    )
    assert not result["passed"] and "archived b10" in result["error"]


@dataclass(frozen=True)
class MiniHalf(HalfSpec):
    updates: int = 1

    def __post_init__(self):
        assert self.updates == 1 and self.prediction_scale == 0.5


class Small(Tiny):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for block in self.blocks:
            block.memory = SimpleNamespace(prediction_scale=0.5)


def test_fit_restore_and_scale_binding(tmp_path, streams, monkeypatch):  # noqa: F811
    spec = MiniHalf(**{**asdict(job.SPECS[0]), "updates": 1})
    monkeypatch.setattr(job, "SPECS", (spec,))
    monkeypatch.setattr(sweep_model, "make", Small)
    prepared = wide_train.batches(125, check)
    binding = _binding(spec, prepared)
    record = wide_train.fit(tmp_path, binding, check, spec=spec, prepared=prepared)
    model, receipt = wide_train.restore(tmp_path, binding, check, spec=spec)
    assert receipt == record and not model.training
    binding["spec"]["prediction_scale"] = 1.0
    with pytest.raises(ValueError, match="binding"):
        wide_train.restore(tmp_path, binding, check, spec=spec)
