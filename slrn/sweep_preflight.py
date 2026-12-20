"""One disposable probe per sweep arm, with a serial oracle and exact restart."""

import math
from dataclasses import replace
from functools import partial

import torch
from torch import nn

from . import cg_k_preflight as probe
from . import sweep_d0
from .aspect_preflight import _WideMatrix
from .c2_preflight import _initial_ratios, _Oracle
from .cg_k_train import _state_hash
from .model import ToyModel
from .shared_train import _backbone
from .sweep_config import NAMESPACE, SPECTRAL, HalfSpec, Spec, limits
from .sweep_model import make
from .train import digest


def _oracle(spec, calibration):
    if spec.family in SPECTRAL:
        return sweep_d0.oracle(spec, calibration=calibration)
    if spec.family == "matrix":
        cpu = ToyModel("M0")
        for b in cpu.blocks:
            b.memory = _WideMatrix(spec.key_dim, spec.value_dim)
        return cpu
    cpu = _Oracle(bias=spec.beta is not None, state_shape=(spec.key_dim, spec.value_dim))
    for b in cpu.blocks:
        if isinstance(spec, HalfSpec):
            b.memory.prediction_scale = 0.5
        if spec.alpha is not None:
            b.memory.alpha_logit = nn.Parameter(torch.zeros(()))
        if calibration is not None:
            b.register_buffer("read_gain", torch.ones(()))
    if calibration is not None:
        cpu.read_gain_record_sha256 = None
        cpu.set_read_gains(tuple(calibration["gains"]), digest(calibration))
    return cpu


def _arm(name, device, batches, check, plan, *, spec, calibration, precheck=None):
    work = probe._Work(check)
    source = precheck(spec, work) if precheck is not None else None
    torch.manual_seed(spec.seed)
    model = plan.model(name, check=check)
    torch.manual_seed(spec.seed)
    native = ToyModel("M0")
    backbone = _backbone(model)
    if backbone != _backbone(native):
        raise ValueError("unmatched sweep backbone")
    initial = _state_hash(model)
    if isinstance(spec, HalfSpec) and (
        source is None
        or initial != source["initial_state_sha256"]
        or backbone != source["backbone_sha256"]
        or any(b.memory.prediction_scale != 0.5 for b in model.blocks)
    ):
        raise ValueError("half probe disagrees with archived b10 initialization")
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    expected = 2886400 + 512 * (spec.key_dim + 2 * spec.value_dim)
    if spec.family in SPECTRAL:
        torch.manual_seed(spec.seed)
        probe._close(dict(model.named_parameters()), dict(ToyModel("D0").named_parameters()))
        expected = 2992992
    elif spec.family == "delta":
        expected += 2 * (256 + int(spec.beta is not None) + int(spec.alpha is not None))
        weights = dict(model.named_parameters())
        for i in range(2):
            prefix = f"blocks.{i}.memory."
            probe._close(weights.pop(prefix + "W_beta.weight"), torch.zeros(1, 256))
            for key, gate in (("W_beta.bias", spec.beta), ("alpha_logit", spec.alpha)):
                if gate is not None:
                    v = weights.pop(prefix + key)
                    probe._close(v, torch.full_like(v, math.log(gate / (1 - gate))), 1e-6)
        # Keep the original M0 for the read/local ratio baseline. Wide Delta
        # must draw the same projections as the matching undamped matrix arm.
        reference = native
        if (spec.key_dim, spec.value_dim) != (16, 16):
            torch.manual_seed(spec.seed)
            reference = make(
                Spec(spec.name, "matrix", key_dim=spec.key_dim, value_dim=spec.value_dim)
                if isinstance(spec, HalfSpec)
                else replace(spec, family="matrix", beta=None, alpha=None, calibrated=False)
            )
        probe._close(weights, dict(reference.named_parameters()))
    elif (spec.key_dim, spec.value_dim) == (16, 16):
        probe._close(dict(model.named_parameters()), dict(native.named_parameters()))
    if params != expected or model.variant != f"{NAMESPACE}/{name}":
        raise ValueError("unexpected sweep parameters")
    cpu = _oracle(spec, calibration)
    cpu.load_state_dict(model.state_dict(), strict=True)
    report = {
        "variant": model.variant,
        "seed": spec.seed,
        "initial_state_sha256": initial,
        "backbone_sha256": backbone,
        "parameters_trainable": params,
        "calibration": calibration,
        "initial_read_local_rms": _initial_ratios(model, native, work),
    }
    model.to(device)
    report["parity"] = probe._parity(model, cpu, work)
    report["eval_forward"] = probe._evaluate(
        model, cpu, batches[0], work, state_bytes=spec.state_bytes
    )
    report["training"] = probe._training(model, batches, work, plan)
    report["fixture_positions"] = work.positions
    return report


def preflight(root, check, specs, *, reused=None, precheck=None):
    reused = reused or {}
    allocations = limits(specs, reused=reused)
    report = {
        "passed": False,
        "arms": {},
        "data_seed": 22,
        "device": probe._DEVICE,
        "reserved_positions": allocations["preflight"][2],
        "fitting_positions": allocations["fit"][2],
    }
    for spec in specs:
        check()
        calibration = reused.get(spec.name)
        if isinstance(spec, HalfSpec) and (calibration is None or precheck is None):
            raise ValueError("half probe requires archived gains and parity check")
        if calibration is None and (spec.calibrated or spec.family in SPECTRAL):
            calibration = sweep_d0.calibrate(check, family=spec.family, factory=partial(make, spec))

        def factory(name, *, check, arm=spec, record=calibration):
            if name != arm.name:
                raise ValueError("incorrect probe arm")
            return make(arm, check=check, calibration=record)

        plan = probe._Probe(
            model=factory,
            namespace=NAMESPACE,
            arms=(spec.name,),
            init_seed=spec.seed,
            data_seed=22,
            milestones=(spec.updates,),
            max_positions=probe.LIMIT + spec.updates * 4096,
        )
        result = probe._preflight(
            root,
            check,
            plan.arms,
            plan,
            run_arm=partial(_arm, spec=spec, calibration=calibration, precheck=precheck),
        )
        if not result["passed"]:
            return dict(report, failed_arm=spec.name, error=result["error"])
        report["arms"].update(result["arms"])
    report["passed"] = True
    return report
