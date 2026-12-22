"""Isolated address readers. No answer or target slot enters query construction."""

import math

import torch
from torch.nn.functional import normalize

from ..bench import require
from ..h2_interference.reads import check, coefficients
from ..h2_sensitivity.protocol import FINE
from ..h2_sensitivity.sensitivity import write
from ..selection.probes import swap
from .protocol import ANGLES, CAP, MASS, NOISE_SEED, STATE_BYTES


def budget(k, u):
    require(k.shape[:2] == u.shape[:2] and k.dtype == u.dtype == torch.float32, "KV layout")
    payload = (k[0].numel() + u[0].numel()) * 4
    matrix = k.size(-1) * u.size(-1) * 4
    require(max(payload, matrix) <= STATE_BYTES, "state cap")
    return {"kv": payload, "T": matrix, "slots": k.size(1), "cap": STATE_BYTES}


def calibrate(k, q):
    dots = (q @ k.mT).double().cpu()
    shifted = dots - dots.amax(-1, keepdim=True)

    def mass(beta):
        return (shifted * beta).exp().sum(-1).reciprocal().mean().item()

    lo, hi = 0.0, CAP
    capped = mass(hi) < MASS
    if not capped:
        for _ in range(40):
            mid = (lo + hi) / 2
            if mass(mid) < MASS:
                lo = mid
            else:
                hi = mid
    return {"beta": hi, "achieved": mass(hi), "capped": capped}


def queries(k, q):
    unit = normalize(q, dim=-1)

    def tangent(x):
        return x - (x * unit).sum(-1, keepdim=True) * unit

    rng = torch.Generator(device="cpu").manual_seed(NOISE_SEED)
    z = tangent(torch.randn(q.shape, dtype=torch.float32, generator=rng).to(q.device))
    require((z.norm(dim=-1) > 1e-6).all().item(), "degenerate random tangent")
    runner = (q @ k.mT).argsort(dim=-1, descending=True, stable=True)[..., 1]
    rival = k[torch.arange(len(k), device=k.device)[:, None], runner]
    direction = tangent(rival)
    require((direction.norm(dim=-1) > 1e-6).all().item(), "degenerate runner-up tangent")
    out = {"clean": q}
    for key, v in (("isotropic", z), ("directed", direction)):
        angle = ANGLES[key]
        x = normalize(math.cos(angle) * unit + math.sin(angle) * normalize(v, dim=-1), dim=-1)
        require(((x * unit).sum(-1) - math.cos(angle)).abs().max().item() <= 1e-5, "rotation drift")
        out[key] = x
    return out, runner


def address(k, q, beta):
    dots = q @ k.mT
    weights = (dots * beta).softmax(-1)
    require(
        torch.isfinite(weights).all().item() and (weights.sum(-1) - 1).abs().max().item() < 1e-5,
        "softmax drift",
    )
    return {"hard": dots.argmax(-1), "soft": weights}


def kv(reader, weights, u):
    if reader == "hard":
        return u[torch.arange(len(u), device=u.device)[:, None], weights]
    require(reader == "soft", "unknown reader")
    return weights @ u


def lookup(reader, weights, rows):
    signals = {k: kv(reader, weights["own"][reader], u) for k, u in rows.items()}
    signals["shuffle"] = kv(reader, weights["donor"][reader], swap(rows["original"]))
    return signals


def states(k, rows):
    return {key: write(k, u) for key, u in rows.items()}


def ridge(k, q, rows, state):
    signals = {key: q @ s for key, s in state.items()}
    a = coefficients(k, q, FINE)
    errors = {key: check(signals[key], a, u) for key, u in rows.items()}
    signals["shuffle"] = q @ swap(state["original"])
    errors["shuffle"] = check(
        signals["shuffle"], coefficients(swap(k), q, FINE), swap(rows["original"])
    )
    return signals, errors


def prepare(k, q, calibration, target):
    # Target is used only to describe address correctness after forming all queries.
    beta = calibration["beta"]
    perturbed, runner = queries(k, q)
    raw = {"runner": runner}
    weights, info = {}, {}
    for key, x in perturbed.items():
        w = weights[key] = {"own": address(k, x, beta), "donor": address(swap(k), x, beta)}
        raw[key + "/q"] = x
        for side, mapping in w.items():
            raw.update({key + "/" + side + "/" + r: v for r, v in mapping.items()})
        own = w["own"]
        info[key] = {
            "correct": int((own["hard"] == target).sum().item()),
            "changed": int((own["hard"] != weights["clean"]["own"]["hard"]).sum().item()),
            "target_mass": own["soft"].gather(2, target[..., None]).mean().item(),
        }
    return perturbed, weights, raw, info
