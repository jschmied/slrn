"""Frozen ridge and known-slot inputs, with independent assignment and geometry checks."""

import math

import torch
from torch.nn import functional as F

from ..bench import require
from ..direct_fit.experiment import direct_reads
from ..direct_panel.sites import diagnostics
from ..lm_read.model import geometry, memory, replay
from ..write_order.states import expansion


@torch.no_grad()
def inputs(bank, head, probe, cases):
    # The ridge call receives only the frozen bank, head and train mean.
    ridge, errors = memory(bank, head, probe["v_mean"])
    require(all(torch.isfinite(v).all().item() for v in ridge.values()), "nonfinite ridge read")
    slots = torch.tensor([c.history.queries for c in cases], device=bank.keys.device)
    direct = direct_reads(bank, head, probe["v_mean"], slots)
    return {"D": direct, "R": ridge}, errors


@torch.no_grad()
def alignment(bank, cases):
    # Audit only. No target coefficient is supplied to training or inference.
    ids = torch.tensor([c.history.queries for c in cases], device=bank.keys.device)
    coef = expansion("ridge", bank.keys, bank.query).gather(2, ids[..., None])
    return {
        **geometry(bank, cases),
        "target_mean": coef.mean().item(),
        "target_min": coef.min().item(),
        "target_max": coef.max().item(),
    }


def build(banks, sets, head, probe, arm, old, prior):
    signals, errors = {}, {}
    for k in ("calibration", "train", "dev"):
        signals[k], errors[k] = inputs(banks[k], head, probe, sets[k])
    drift = replay(sets["dev"], arm, signals["dev"]["R"], probe, old)
    require(
        errors["dev"] == prior["errors"] and drift == prior["anchor_drift"], "ridge anchor drift"
    )
    return signals, {"errors": errors, "anchor_drift": drift}


@torch.no_grad()
def calibration(bridge, h, reads):
    d, r = (reads[k]["original"] for k in ("D", "R"))

    def cosine(a, b):
        return F.cosine_similarity(a, b, dim=-1).mean().item()

    return {
        "D": diagnostics(bridge, h, d),
        "R": diagnostics(bridge, h, r),
        "direct_norm": d.norm().item(),
        "ridge_norm": r.norm().item(),
        "signal_cosine": cosine(d, r),
        "delta_cosine": cosine(bridge.delta(d), bridge.delta(r)),
    }


@torch.no_grad()
def norm_check(bridge, h, reads, evaluate):
    """Use one frozen global calibration factor for a single DR pass."""
    base = bridge.scale
    stats = calibration(bridge, h, reads)
    multiplier = stats["D"]["scaled_norm"] / stats["R"]["scaled_norm"]
    try:
        bridge.scale = base * multiplier
        matched = diagnostics(bridge, h, reads["R"]["original"])
        require(
            math.isclose(matched["scaled_norm"], stats["D"]["scaled_norm"], rel_tol=1e-5),
            "calibration norm drift",
        )
        evaluate("matched", bridge)
        return {"multiplier": multiplier, "scale": bridge.scale, "matched": matched}
    finally:
        bridge.scale = base
