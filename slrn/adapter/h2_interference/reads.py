"""Use FP32 ridge states for scoring and independent feature-axis solves for audits."""

import math
from copy import deepcopy

import torch

from ..bench import require
from ..direct_panel.sites import diagnostics
from ..h2_assignment.protocol import TOL
from ..interference.states import audit
from ..selection.probes import swap
from ..write_order.states import RIDGE, write
from .protocol import LOW, PATHS


def lower(keys, u):
    # Fixed high-precision dual solve for the more ill-conditioned penalty.
    keys = keys.double()
    gram = keys @ keys.mT
    gram.diagonal(dim1=-2, dim2=-1).add_(LOW)
    solution = torch.cholesky_solve(u.double(), torch.linalg.cholesky(gram))
    state = ((1 + LOW) * (keys.mT @ solution)).float()
    require(state.dtype == torch.float32 and torch.isfinite(state).all().item(), "invalid state")
    return state


def coefficients(keys, q, penalty):
    k = keys.double()
    gram = k.mT @ k
    gram.diagonal(dim1=-2, dim2=-1).add_(penalty)
    return (1 + penalty) * (q.double() @ torch.linalg.solve(gram, k.mT))


def geometry(bank, cases):
    k, q = bank.keys, bank.query
    target = torch.tensor([c.history.queries for c in cases], device=k.device)
    e = torch.tensor([c.history.queries[c.row.change] for c in cases], device=k.device)
    ids = torch.arange(len(k), device=k.device)[:, None]
    gram = k.double() @ k.double().mT
    eigen = torch.linalg.eigvalsh(gram)
    cross = gram[:, ~torch.eye(16, device=k.device, dtype=torch.bool)].abs()
    raw = {"edit_slot": e, "eigenvalues": eigen}
    info = {
        "max_query_key_distance": (q - k[ids, target]).norm(dim=-1).max().item(),
        "abs_cross_p95": torch.quantile(cross, 0.95).item(),
    }
    for key, lam in (("base", RIDGE), ("low", LOW)):
        a = coefficients(k, q, lam)
        raw[key] = a
        off = a.scatter(2, target[..., None], 0).norm(dim=-1)
        info[key] = {
            "max_condition": ((eigen[:, -1] + lam) / (eigen[:, 0] + lam)).max().item(),
            "median_off_l2": torch.quantile(off, 0.5).item(),
        }
    return raw, info


def replace_row(u, edited, e):
    before = torch.arange(u.size(1), device=u.device)[None, :] < e[:, None]
    require(torch.equal(u[before], edited[before]), "noncausal projected rows")
    m = u.clone()
    i = torch.arange(len(u), device=u.device)
    m[i, e] = edited[i, e]
    return m


def check(x, a, u):
    return audit(x, x.new_zeros(()), a, u).max().item()


def calibrate(bank, head, mean, h, bridges, norm):
    u = head.value(bank.values["original"].float()) - mean
    x = bank.query @ lower(bank.keys, u)
    err = check(x, coefficients(bank.keys, bank.query, LOW), u)
    b = deepcopy(bridges["DR"])
    b.scale = norm / diagnostics(b, h, x)["raw_norm"]
    stats = diagnostics(b, h, x)
    require(math.isclose(norm, stats["scaled_norm"], rel_tol=TOL), "lower matched scale")
    bridges.update(LDR=bridges["DR"], LRR=bridges["RR"], LDRM=b)
    return {"scale": b.scale, "matched": stats, "error": err}


def norms(raw, prefix, x, y):
    raw[prefix + "/row_norm"] = x.norm(dim=-1)
    raw[prefix + "/tail_norm"] = y.norm(dim=-1)
    raw[prefix + "/total_norm"] = (x + y).norm(dim=-1)
    raw[prefix + "/inner"] = (x * y).sum(-1)


def split(raw, prefix, a, u, m, edited, bridges):
    x = a @ (m.double() - u.double())
    y = a @ (edited.double() - m.double())
    total = a @ (edited.double() - u.double())
    require(torch.allclose(x + y, total, atol=1e-10, rtol=1e-10), "edit split drift")
    raw[prefix + "/row_term"] = x
    raw[prefix + "/tail_term"] = y
    norms(raw, prefix, x, y)
    for path in PATHS:
        cell = ("L" if prefix == "low" else "") + path
        b = bridges[cell]
        norms(raw, cell, b.delta(x.float()), b.delta(y.float()))


def intervene(bank, values, geo, bridges, reference):
    k, q = bank.keys, bank.query
    u, edited = values["original"], values["edited"]
    m = replace_row(u, edited, geo["edit_slot"])
    row = q @ write("ridge", k, m)
    states = {key: lower(k, v) for key, v in {**values, "row": m}.items()}
    low = {key: q @ v for key, v in states.items()}
    low["shuffle"] = q @ swap(states["original"])
    low["zero"] = q @ torch.zeros_like(states["original"])
    require(not low["zero"].any(), "nonzero reset")
    errors = {
        "row": check(row, geo["base"], m),
        "shuffle": check(low["shuffle"], coefficients(swap(k), q, LOW), swap(u)),
    }
    for key, v in {**values, "row": m}.items():
        errors["low/" + key] = check(low[key], geo["low"], v)
    raw = {
        "U_edited": edited,
        "U_wrong": values["wrong"],
        "row": row,
        "edited": reference["edited"],
    }
    raw.update({"low/" + key: x for key, x in low.items() if key != "zero"})
    for key in ("base", "low"):
        split(raw, key, geo[key], u, m, edited, bridges)
    return row, low, raw, errors
