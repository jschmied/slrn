"""Frozen first-query gradients and the last mixed-batch AdamW update for CG-K v2."""

import math
from copy import deepcopy

import torch
from torch.nn import functional as F

from data.synthetic import WRITE
from slrn import budget
from slrn.cg_k_v2 import ARMS, NAMESPACE
from slrn.matrix_state import MatrixState, rmsnorm_fixed

from .cg_k_signal import _addresses

_STEP = 245


def _parameters(model):
    if (
        model.name not in ARMS[:-2]
        or model.variant != f"{NAMESPACE}/{model.name}"
        or (model.task, model.permutation) != ("A-K", "P1")
        or len(model.blocks) != 2
        or any(hasattr(b, "read_gain") for b in model.blocks)
    ):
        raise ValueError("expected an ungained CG-K v2 memory arm")
    params = dict(model.named_parameters())
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in params.values()):
        raise ValueError("expected CPU FP32 parameters")
    return params


def _norm(tensor):
    value = tensor.detach().norm().item()
    if not math.isfinite(value):
        raise ValueError("nonfinite factor norm")
    return value


def _relative(change, weight, label, base):
    numerator, denominator = _norm(change), _norm(weight)
    return {
        f"{label}_norm": numerator,
        f"{base}_norm": denominator,
        f"{label}_over_{base}": numerator / denominator if denominator else None,
        "zero_denominator": denominator == 0,
    }


def _tanh_stats(logits):
    if not logits.numel() or not logits.isfinite().all():
        raise ValueError("empty or nonfinite active projection")
    raw = logits.tanh()
    return {
        "coordinates": raw.numel(),
        "fraction": int((raw.abs() > 0.99).sum()) / raw.numel(),
        "mean_slope": (1 - raw.square()).mean().item(),
    }


@torch.no_grad()
def _saturation(model, inputs, index):
    # A-K memory factors consume public embeddings independently of the residual.
    # Pool active coordinates, including the tied first query once per history.
    write = (inputs["kind"] == WRITE) & (torch.arange(inputs["kind"].size(1)) < index[1][:, None])
    values = rmsnorm_fixed(model.value(inputs["value"][write]))
    keys = rmsnorm_fixed(model.key(torch.cat((inputs["key"][write], inputs["key"][index]))))
    blocks = []
    for block in model.blocks:
        m = block.memory
        if isinstance(m, MatrixState):
            blocks.append({"value": _tanh_stats(m.W_value(values))})
        else:
            blocks.append(
                {
                    "key": _tanh_stats(m.U_k2(m.U_k1(keys))),
                    "value": _tanh_stats(m.U_v2(m.U_v1(values))),
                }
            )
    return blocks


@torch.inference_mode(False)
@torch.enable_grad()
@torch.autocast("cpu", enabled=False)
def gradients(model, cases):
    """Measure one cell without accumulating into, or unfreezing, caller parameters."""
    if model.training or len(cases) != 8:
        raise ValueError("expected an eval model and eight histories")
    samples = [case.sample for case in cases]
    if len({(s.split, s.n_writes) for s in samples}) != 1 or any(not s.queries for s in samples):
        raise ValueError("expected one cell with first queries")
    for sample in samples:
        _addresses(sample)
    fields = [s.public() for s in samples]
    inputs = {k: torch.stack([f[k] for f in fields]) for k in fields[0]}
    index = torch.arange(len(samples)), torch.tensor([s.queries[0].position for s in samples])
    targets = torch.stack([s.targets for s in samples])[index]

    params = _parameters(model)
    if any(
        p.is_inference() or not p.requires_grad for name, p in params.items() if ".memory." in name
    ):
        model = deepcopy(model)
        params = dict(model.named_parameters())
        for block in model.blocks:
            block.memory.requires_grad_(True)
    factors = {name: p for name, p in params.items() if ".memory." in name}
    logits, _ = model(**inputs)
    loss = F.cross_entropy(logits[index], targets)
    if not loss.isfinite():
        raise ValueError("nonfinite first-query NLL")
    grads = torch.autograd.grad(loss, tuple(factors.values()))
    blocks = _saturation(model, inputs, index)
    return {
        "mean_nll": loss.item(),
        "saturation": blocks,
        "max_saturation": max(stats["fraction"] for block in blocks for stats in block.values()),
        "factors": {
            name: _relative(g, p, "grad", "weight")
            for (name, p), g in zip(factors.items(), grads, strict=True)
        },
    }


def _adamw_group(optimizer_state, lr, count):
    # cg_k_train passes model.parameters() as a single unnamed group. The
    # scheduler has already advanced the group's LR to the next update.
    expected = {
        "params": list(range(count)),
        "initial_lr": budget.PEAK_LR,
        "lr": budget.lr_for_update(_STEP + 1),
        "weight_decay": budget.WEIGHT_DECAY,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "decoupled_weight_decay": True,
        "amsgrad": False,
        "maximize": False,
        "foreach": False,
        "capturable": False,
        "differentiable": False,
        "fused": None,
    }
    if (
        type(lr) is not float
        or lr != budget.lr_for_update(_STEP)
        or optimizer_state.get("param_groups") != [expected]
        or set(optimizer_state.get("state", {})) != set(range(count))
    ):
        raise ValueError("AdamW settings, parameter order or learning rate mismatch")
    return optimizer_state["param_groups"][0]


def _moments(slot, param):
    if set(slot) != {"step", "exp_avg", "exp_avg_sq"}:
        raise ValueError("incomplete or unexpected AdamW state")
    step, first, second = slot["step"], slot["exp_avg"], slot["exp_avg_sq"]
    if (
        any(
            not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or t.device.type != "cpu"
            for t in (step, first, second)
        )
        or step.ndim != 0
        or step.item() != _STEP
        or first.shape != param.shape
        or second.shape != param.shape
        or not first.isfinite().all()
        or not second.isfinite().all()
        or (second < 0).any()
    ):
        raise ValueError("invalid AdamW step or moments")
    return first, second


@torch.no_grad()
def updates(model, optimizer_state, lr):
    """Invert the last AdamW displacement analytically, without an optimizer or a step."""
    params = _parameters(model)
    group = _adamw_group(optimizer_state, lr, len(params))
    beta1, beta2 = group["betas"]
    step_size = lr / (1 - beta1**_STEP)
    correction = math.sqrt(1 - beta2**_STEP)
    decay = lr * group["weight_decay"]
    result = {}
    for i, (name, param) in enumerate(params.items()):
        first, second = _moments(optimizer_state["state"][i], param)
        if ".memory." not in name:
            continue
        # current = (1 - decay) * previous - adaptive. Compute the net
        # displacement directly to avoid subtracting nearly equal FP32 weights.
        denom = second.sqrt() / correction + group["eps"]
        adaptive = step_size * first / denom
        previous = (param + adaptive) / (1 - decay)
        delta = -adaptive - decay * previous
        result[name] = _relative(delta, previous, "update", "previous_weight")
    return result
