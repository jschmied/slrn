"""Disposable probes for the calibrated C2 and delta-rule fits."""

from dataclasses import replace
from functools import partial

import torch
from torch import nn

from data.synthetic import WRITE, _events

from . import cg_k_preflight as probe
from .c2_gain import NAMESPACE, GainModel
from .c2_run import FITS, reserved
from .calibrate_gain import _ratios
from .cg_k_train import _state_hash
from .delta_model import DeltaModel, _DeltaMatrix
from .matrix_state import MatrixState, rmsnorm_fixed
from .model import ToyModel


class _SerialMatrix(_DeltaMatrix):
    """Emit the correction at each write for the native token-by-token scan."""

    prediction_scale = 1.0

    def __init__(self, *, bias=False, state_shape=MatrixState.state_shape):
        super().__init__(state_shape=state_shape)
        self.W_beta = nn.Linear(256, 1, bias=bias)

    def write(self, k, v, mask):
        keys = self._key(k)
        values = self.W_value(rmsnorm_fixed(v)).tanh() / 4
        beta = self.W_beta(rmsnorm_fixed(k)).sigmoid()
        corrections = []
        last = None
        for i, doc in enumerate(self.documents):
            if last != doc:
                row, segment = doc
                state = (
                    self.incoming[row]
                    if segment == 0 and self.incoming is not None
                    else k.new_zeros(self.state_shape)
                )
                last = doc
            prediction = keys[i] @ state
            if self.prediction_scale != 1.0:
                prediction = prediction * self.prediction_scale
            delta = torch.outer(keys[i], values[i] - prediction) * beta[i]
            if hasattr(self, "alpha_logit"):
                delta = delta + (self.alpha_logit.sigmoid() - 1) * state
            state = state + delta
            corrections.append(delta)
        return torch.stack(corrections)


class _Oracle(ToyModel):
    def __init__(self, *, bias=False, state_shape=MatrixState.state_shape):
        super().__init__("M0")
        for block in self.blocks:
            block.memory = _SerialMatrix(bias=bias, state_shape=state_shape)

    def forward(self, kind, **kwargs):
        valid = kwargs.get("valid", torch.ones_like(kind, dtype=torch.bool))
        reset = kwargs.get("reset", torch.zeros_like(valid))
        # Only writes before the row's first valid reset can see an incoming cache.
        segments = (reset & valid).cumsum(1)
        rows, times = (valid & (kind == WRITE)).nonzero(as_tuple=True)
        docs = list(zip(rows.tolist(), segments[rows, times].tolist(), strict=True))
        cache = kwargs.get("cache")
        for i, block in enumerate(self.blocks):
            block.memory.documents = docs
            block.memory.incoming = cache[i].state if cache else None
        return super().forward(kind, **kwargs)


@torch.inference_mode()
def _initial_ratios(candidate, native, work):
    # Identical untrained backbones. These eight one-write fixtures
    # consume 2,560 positions from the disposable per-arm allowance.
    cases = [_events(160, {0: (i + 1, 23 * i)}, {144: 0}, "fixture").public() for i in range(8)]
    fields = {k: torch.stack([x[k] for x in cases]) for k in cases[0]}
    result = {}
    for name, model in ((candidate.name, candidate), ("M0", native)):
        work.charge(fields["kind"].numel())
        result[name] = _ratios(model.eval(), [fields])
    return result


def _arm(name, device, batches, check, plan):
    if name == "C2-0":
        return probe._arm(name, device, batches, check, plan)
    work = probe._Work(check)
    torch.manual_seed(plan.init_seed)
    model = DeltaModel(name, check=check)
    torch.manual_seed(plan.init_seed)
    native = ToyModel("M0")
    parameters = dict(model.named_parameters())
    for i in range(2):
        beta = parameters.pop(f"blocks.{i}.memory.W_beta.weight")
        probe._close(beta, torch.zeros(1, 256))
    probe._close(parameters, dict(native.named_parameters()))
    cpu = _Oracle()
    cpu.load_state_dict(model.state_dict(), strict=True)
    params = sum(p.numel() for p in model.parameters())
    if params != 2_910_976 + 512 or model.variant != f"{NAMESPACE}/Delta":
        raise ValueError("unexpected delta model")
    report = {
        "variant": model.variant,
        "initial_state_sha256": _state_hash(model),
        "parameters_trainable": params,
        "initial_read_local_rms": _initial_ratios(model, native, work),
    }
    model.to(device)
    report["parity"] = probe._parity(model, cpu, work)
    report["eval_forward"] = probe._evaluate(model, cpu, batches[0], work)
    report["training"] = probe._training(model, batches, work, replace(plan, model=DeltaModel))
    report["fixture_positions"] = work.positions
    return report


def preflight(root, check, calibration):
    plan = probe._Probe(
        model=partial(GainModel, calibration=calibration),
        namespace=NAMESPACE,
        arms=FITS,
        init_seed=21,
        data_seed=22,
        milestones=(977,),
        max_positions=reserved("screen"),
        read_gains=tuple(calibration["gains"]),
    )
    return probe._preflight(root, check, plan.arms, plan, run_arm=_arm)
