"""Fixed FP64 dual writer, independent primal check and original-read sensitivity."""

import math
from copy import deepcopy

import numpy as np
import torch

from ..bench import require
from ..direct_panel.sites import diagnostics
from ..h2_assignment.protocol import TOL
from ..h2_interference.protocol import LOW, PATHS
from ..h2_interference.reads import check, coefficients, lower, replace_row, split
from ..selection.probes import swap
from .protocol import FINE


def write(keys, u):
    k = keys.double()
    gram = k @ k.mT
    gram.diagonal(dim1=-2, dim2=-1).add_(FINE)
    solution = torch.cholesky_solve(u.double(), torch.linalg.cholesky(gram))
    state = ((1 + FINE) * (k.mT @ solution)).float()
    require(torch.isfinite(state).all().item(), "invalid state")
    return state


def summary(x):
    v = x.double().cpu().numpy()
    require(np.isfinite(v).all(), "invalid sensitivity")
    return dict(
        zip(("median", "p95", "max"), np.percentile(v, [50, 95, 100]).tolist(), strict=True)
    )


def geometry(bank, geo, target):
    k, q = bank.keys, bank.query
    eigen = geo["eigenvalues"].clamp_min(0)
    raw = {"T_coeff": coefficients(k, q, FINE)}
    for label, lam, a in (("L", LOW, geo["low"]), ("T", FINE, raw["T_coeff"])):
        raw[label + "_condition"] = (eigen[:, -1] + lam) / (eigen[:, 0] + lam)
        raw[label + "_operator"] = ((1 + lam) * eigen.sqrt() / (eigen + lam)).amax(1)
        raw[label + "_target"] = a.gather(2, target[..., None]).squeeze(-1)
        raw[label + "_off"] = a.scatter(2, target[..., None], 0).norm(dim=-1)
    return raw, {k: summary(x) for k, x in raw.items() if k != "T_coeff"}


def sensitivity(state, q, direct):
    # For any perturbation of norm epsilon, ||delta q S|| <= epsilon ||S||_2.
    # Work with the actual FP32 state in FP64 on CPU. Keep SVD out of scoring.
    s = state.double().cpu()
    query = q.double().cpu()
    read = query @ s
    gain = torch.linalg.matrix_norm(s, ord=2)
    relative = gain[:, None] * query.norm(dim=-1) / read.norm(dim=-1).clamp_min(1e-8)
    d = direct.double().cpu()
    return {
        "state_gain": gain,
        "relative_gain": relative,
        "state_fro": s.flatten(1).norm(dim=1),
        "direct_gap": (read - d).flatten(1).norm(dim=1) / d.flatten(1).norm(dim=1).clamp_min(1e-8),
    }


def calibrate(bank, head, mean, h, b, norm):
    u = head.value(bank.values["original"].float()) - mean
    x = bank.query @ write(bank.keys, u)
    err = check(x, coefficients(bank.keys, bank.query, FINE), u)
    matched = deepcopy(b["DR"])
    matched.scale = norm / diagnostics(matched, h, x)["raw_norm"]
    stats = diagnostics(matched, h, x)
    require(math.isclose(norm, stats["scaled_norm"], rel_tol=TOL), "matched scale")
    return {"DR": b["DR"], "RR": b["RR"], "DRM": matched}, {
        "scale": matched.scale,
        "matched": stats,
        "error": err,
    }


def intervene(bank, values, e, a, bridges, direct, baseline):
    k, q = bank.keys, bank.query
    u = values["original"]
    m = replace_row(u, values["edited"], e)
    rows = values | {"row": m}
    state = write(k, u)
    ref = lower(k, u)
    require(torch.equal(q @ ref, baseline), "reference state drift")
    reads = {"original": q @ state, "shuffle": q @ swap(state), "zero": q @ torch.zeros_like(state)}
    require(not reads["zero"].any(), "nonzero reset")
    for key, v in rows.items():
        if key != "original":
            reads[key] = q @ write(k, v)
    errors = {key: check(reads[key], a, v) for key, v in rows.items()}
    errors["shuffle"] = check(reads["shuffle"], coefficients(swap(k), q, FINE), swap(u))
    raw = {k: x for k, x in reads.items() if k != "zero"}
    split(raw, "fine", a, u, m, values["edited"], bridges)
    raw = {("T" + k if k.split("/")[0] in PATHS else k): x for k, x in raw.items()}
    stats = {}
    for label, s in (("L", ref), ("T", state)):
        for key, x in sensitivity(s, q, direct).items():
            name = label + "_" + key
            raw[name] = x
            stats[name] = summary(x)
    return reads, raw, {"expansion": errors, "sensitivity": stats}
