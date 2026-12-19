"""Independent serial write oracles and disposable 21/22 integrity checks."""

import math

import torch
from torch import nn

from . import cg_k_preflight as probe
from .aspect_model import AspectModel
from .aspect_run import FITS, NAMESPACE, reserved
from .c2_preflight import _initial_ratios, _Oracle
from .cg_k_train import _state_hash
from .matrix_state import MatrixState
from .model import ToyModel


class _WideMatrix(MatrixState):
    state_shape = (32, 8)

    def __init__(self, keys=32, values=8):
        nn.Module.__init__(self)
        self.state_shape = (keys, values)
        self.W_key = nn.Linear(256, keys, bias=False)
        self.W_value = nn.Linear(256, values, bias=False)
        self.W_out = nn.Linear(values, 256, bias=False)

    def advance(self, state):
        return state


def _arm(name, device, batches, check, plan):
    work = probe._Work(check)
    torch.manual_seed(plan.init_seed)
    model = AspectModel(name, check=check)
    torch.manual_seed(plan.init_seed)
    native = ToyModel("M0")
    parameters = dict(model.named_parameters())
    expected = dict(native.named_parameters())
    low = name == "Delta-lowbeta"
    if low:
        for i in range(2):
            prefix = f"blocks.{i}.memory.W_beta."
            probe._close(parameters.pop(prefix + "weight"), torch.zeros(1, 256))
            probe._close(parameters.pop(prefix + "bias"), torch.tensor([-math.log(9)]))
        cpu = _Oracle(bias=True)
    else:
        cpu = ToyModel("M0")
        for block in cpu.blocks:
            block.memory = _WideMatrix()
        for key in list(expected):
            if ".memory." in key:
                del expected[key], parameters[key]
    probe._close(parameters, expected)
    cpu.load_state_dict(model.state_dict(), strict=True)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if params != 2_910_976 + 514 * low or model.variant != f"{NAMESPACE}/{name}":
        raise ValueError("unexpected aspect model")
    report = {
        "variant": model.variant,
        "initial_state_sha256": _state_hash(model),
        "parameters_trainable": params,
        "initial_read_local_rms": _initial_ratios(model, native, work),
    }
    model.to(device)
    report["parity"] = probe._parity(model, cpu, work)
    report["eval_forward"] = probe._evaluate(model, cpu, batches[0], work)
    report["training"] = probe._training(model, batches, work, plan)
    report["fixture_positions"] = work.positions
    return report


def preflight(root, check):
    plan = probe._Probe(
        model=AspectModel,
        namespace=NAMESPACE,
        arms=FITS,
        init_seed=21,
        data_seed=22,
        milestones=(977,),
        max_positions=reserved("screen"),
    )
    return probe._preflight(root, check, FITS, plan, run_arm=_arm)
