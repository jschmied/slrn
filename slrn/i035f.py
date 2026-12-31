"""I-035f. T1 conditioning, isolated defect transport and matched cross-plane tests."""

import itertools
import json
from copy import copy
from pathlib import Path

import numpy as np
import torch

from slrn import frozen_study as fs
from slrn import i035c as c
from slrn import i035o as o
from slrn import orth_validation as val
from slrn.frozen_study import check
from slrn.i035c import mv64, norm, stats
from slrn.orth_validation import T1, fp, mv

FORMAL_SEED = 891837
SMOKE_SEED = 891823
C_SHA = "0fc29b20a854681949e45a6ca15d69251a689869bdd4dd3a7c9ea21c05f64fe6"
EPS = 1e-6
ARMS = ("full", "decoupled", "polar", "true_phase")


def summarize(x):
    return stats(x) if x.size else None


def angular(y, target):
    check(np.isfinite(y).all(), "nonfinite decode")
    zero = norm(y) < EPS
    err = np.where(zero, 180.0, abs(val.signed(y, target)))
    return {"abs_deg": stats(err), "zero": int(zero.sum()), "norm": stats(norm(y))}, err


def sensitivity(y, v, target):
    """Bias is already in y. Never add a second decoder bias to a defect."""
    predicted = y + v
    row, err = angular(predicted, target)
    ny = norm(y)
    valid = (ny >= EPS) & (norm(predicted) >= EPS)
    a, b = y[valid], v[valid]
    transverse = abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / ny[valid]
    ratio = transverse / ny[valid]
    angle = np.deg2rad(abs(val.signed(predicted[valid], a)))
    row.update(
        undefined=int((~valid).sum()),
        transverse=summarize(transverse),
        local_rad=summarize(ratio),
        exact_rad=summarize(angle),
        absolute_gap_rad=summarize(abs(angle - ratio)),
        decoded_defect=stats(norm(v)),
    )
    return row, err


def audit(q):
    check(np.isfinite(q).all(), "nonfinite operator")
    t = q.swapaxes(-1, -2)
    sv = np.linalg.svd(q, compute_uv=False)
    high, low = sv[:, 0], sv[:, -1]
    check((low > 0).all(), "singular operator")

    def op(x):
        values = np.linalg.norm(x, ord=2, axis=(-2, -1))
        return {**stats(values), "max": float(values.max())}

    return {
        "min_sv": {**stats(low), "min": float(low.min())},
        "max_sv": {**stats(high), "max": float(high.max())},
        "condition": {**stats(high / low), "max": float((high / low).max())},
        "orthogonality": op(t @ q - np.eye(q.shape[-1])),
        "non_normality": op(t @ q - q @ t),
        "flagged": int((abs(sv - 1) > 1e-4).any(axis=1).sum()),
    }


def controls(x, y):
    shear = np.eye(8)[None]
    shear[0, 0, 1] = 1.0
    check(audit(shear)["flagged"] == 1, "shear")
    w = np.eye(8)[:, :2]
    u = np.eye(8)[2:3]
    q = np.eye(8)[None]
    q[:, 1:3, 1:3] = o.rot2(np.array([-np.pi / 2]))
    v = mv64(q, u)
    err = max(float(norm(u @ w)[0]), abs(float(norm(v)[0]) - 1), abs(float(norm(v @ w)[0]) - 1))
    check(err < 1e-9 and not audit(q)["flagged"], "quarter turn")
    return {
        "rotation_bias_mixing": c.controls(x, y),
        "quarter_turn_error": err,
        "shear": audit(shear),
    }


def ladder(q, m, h, theta):
    b = m.T @ q @ m
    u, s, vt = np.linalg.svd(b)
    polar = u @ vt
    outside = h @ q @ h
    return (q, *(m @ a @ m.T + outside for a in (b, polar, o.rot2(theta)))), int(
        ((s[:, -1] < 1e-6) | (np.linalg.det(b) <= 0)).sum()
    )


def split_paths(parts, p, h, u, w):
    paths = {a + b: v @ proj for a, v in parts.items() for b, proj in (("P", p), ("H", h))}
    err = float(abs(sum(paths.values()) - u).max())
    check(err < 1e-8, "isolated defect split")
    return {
        "closure": err,
        **{k: {"latent": stats(norm(a)), "decoded": stats(norm(a @ w))} for k, a in paths.items()},
    }


def advance(model, state, q, x, target, u, parts, p, h, w, bias):
    prev = state["actual"]
    state["actual"] = model._cast_state(mv(fp(q), prev))
    check(torch.equal(state["actual"], model.step_state(prev, fp(x))), "step parity")
    old = state["truth"]
    e = model.encode_init(fp(target)).double().numpy()
    state["truth"] = e
    actual = state["actual"].double().numpy()
    delta = mv64(q, old) - e
    rho = actual - mv64(q, prev.double().numpy())
    local = state["local"] = mv64(q, state["local"]) + delta
    numeric = state["numeric"] = mv64(q, state["numeric"]) + rho
    gap = actual - e - local - numeric
    closure = max(float(abs(gap).max()), float(abs(gap @ w).max()))
    check(closure < 1e-8, "accounting closure")
    if u is None:
        u = delta
        state["first_norm"] = norm(u)
        parts = {"P": u @ p, "H": u @ h}
    else:
        u = mv64(q, u)
        parts = {key: mv64(q, a) for key, a in parts.items()}
    den = state["first_norm"]
    valid = den > 0
    y = e @ w + bias
    full, errs = c.record(model, state["actual"], target)[:2]
    reconstruction, re = angular(y, target)
    one, oe = sensitivity(y, u @ w, target)
    learned, le = sensitivity(y, local @ w, target)
    row = {
        "full": full,
        "reconstruction": reconstruction,
        "isolated": one,
        "learned": learned,
        "numeric_decoded": stats(norm(numeric @ w)),
        "closure": closure,
        "latent": stats(norm(u)),
        "zero_first": int((~valid).sum()),
        "gain": summarize(norm(u)[valid] / den[valid]),
        "split": split_paths(parts, p, h, u, w),
    }
    return u, parts, row, {"actual": errs, "reconstruction": re, "isolated": oe, "learned": le}


@torch.no_grad()
def analyze(model, x, y, t, idx, previous):
    m, fit = c.plane(model, t, y[0])
    p = m @ m.T
    h = np.eye(8) - p
    w = model.dec.weight.double().numpy().T
    bias = model.dec.bias.double().numpy()
    copies = {"native": model, "shadow": copy(model)}
    copies["shadow"].state_bits = 32
    states = {}
    rows = []
    initial = {}
    for name, net in copies.items():
        start = net.encode_init(fp(y[0]))
        e = start.double().numpy()
        states[name] = {
            "actual": start,
            "truth": e,
            "local": np.zeros_like(e),
            "numeric": np.zeros_like(e),
            "parts": {},
            "u": None,
        }
        initial[name] = c.record(net, start, y[0])[0]
    shared = states["shadow"]["truth"]
    arms = dict.fromkeys(ARMS, shared)
    initial["ladder"] = angular(shared @ w + bias, y[0])[0]
    prefix = np.broadcast_to(np.eye(8), (len(x), 8, 8))
    flags = 0
    for j, op in enumerate(x.swapaxes(0, 1), 1):
        q = o.gen(model, op)[1]
        prefix = q @ prefix
        row = {"depth": j, "step": audit(q), "prefix": audit(prefix), "ladder": {}}
        errors = {}
        for name, net in copies.items():
            state = states[name]
            state["u"], state["parts"], row[name], err = advance(
                net, state, q, op, y[j], state["u"], state["parts"], p, h, w, bias
            )
            errors.update({name + "_" + k: v for k, v in err.items()})
        mats, bad = ladder(q, m, h, 2 * np.pi * op[:, 0])
        flags += bad
        for key, a in zip(ARMS, mats, strict=True):
            arms[key] = mv64(a, arms[key])
            row["ladder"][key], errors[key] = angular(arms[key] @ w + bias, y[j])
        rows.append(row)
    comparisons = [
        ("native_actual", "shadow_actual"),
        ("full", "shadow_actual"),
        *itertools.pairwise(ARMS),
    ]
    for name in copies:
        comparisons.extend(
            (name + "_actual", name + "_" + k) for k in ("reconstruction", "isolated", "learned")
        )
    return {
        "plane": fit,
        "original_reliable": previous,
        "bad_compressions": flags,
        "plane_eligible": bool(previous and fit["reliable"] and not flags),
        "d0": initial,
        "rows": rows,
        "d64": {a + "_vs_" + b: c.contrast(errors[a], errors[b], idx) for a, b in comparisons},
    }


def run(out, smoke=False, exposure_log=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path = Path(__file__).resolve().parents[1] / "docs/results/i035c-2026-12-31/study.json"
    check(fs.sha(path) == C_SHA, "I-035c report")
    prior = json.loads(path.read_text())
    models, pins = val.pinned([T1])
    check(pins[T1] == prior["pins"][T1], "checkpoint mismatch")
    r = fs.start(
        out,
        smoke,
        exposure_log,
        study="I-035f",
        source=__file__,
        smoke_seed=SMOKE_SEED,
        formal_seed=FORMAL_SEED,
    )
    n = 16 if smoke else 512
    rng = np.random.default_rng(r["seed"])
    s = val.starts(T1, rng, n)
    x = val.draw(T1, rng, (n, 64))
    t = val.draw(T1, rng, (n,))
    y = val.truth(T1, s, x)
    idx = rng.integers(n, size=(32 if smoke else 2000, n))
    r.update(
        n=n,
        pins=pins,
        prior_sha256=C_SHA,
        helper_c_sha256=fs.sha(c.__file__),
        panel_sha256=fs.digest(s, x, t),
        models={},
    )
    fs.save(out, r)
    r["controls"] = controls(x, y)
    for seed, model in models[T1].items():
        previous = prior["models"][str(seed)]["plane"]["reliable"]
        r["models"][str(seed)] = analyze(model, x, y, t, idx, previous)
        fs.save(out, r)
    r["complete"] = True
    fs.save(out, r)
    return r


if __name__ == "__main__":
    print(run(**fs.args())["panel_sha256"])
