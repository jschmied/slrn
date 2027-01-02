"""RD-J1A evaluator. Fitters never receive worlds, targets, thresholds or rankings."""

import math
from time import perf_counter

import numpy as np

from . import rdj1a_fit as fit
from . import rdj1a_world as world


def scale(rows):
    x = rows.reshape(-1, 18)[:, :8]
    return max(1e-8, float(np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean())))


def rate(values, q=0.95):
    return float(np.sort(values)[math.ceil(q * len(values)) - 1])


def finite(x):
    return float(x) if math.isfinite(x) else None


def summary(error, threshold):
    valid = np.isfinite(error)
    error = np.where(valid, error, np.inf)
    hit = int((error <= threshold).sum())
    return {
        "median": finite(rate(error, 0.5)),
        "p95": finite(rate(error)),
        "worst": finite(max(error)),
        "covered": int(valid.sum()),
        "within": hit,
        "n": len(error),
        "risk": float(1 - hit / valid.sum()) if valid.any() else None,
        "pass": bool(hit >= math.ceil(0.95 * len(error)) and rate(error) <= threshold),
    }


def functions(m):
    if isinstance(m, tuple):
        encode, decode, coef = m
        if callable(coef):
            return encode, decode, coef
        return encode, decode, lambda h, a: h + fit.cross(h, a, 3) @ coef
    if isinstance(m, str):
        return (lambda x: x if m == "persist" else np.zeros_like(x)), lambda x: x, lambda x, a: x
    return lambda x: fit.encode(m, x), lambda h: fit.decode(m, h), lambda h, a: fit.step(m, h, a)


def distances(r, pred, target, unit):
    z = r.inverse(pred)
    valid = np.isfinite(pred).all(1) & np.isfinite(z).all(1) & (abs(z) <= 4).all(1)
    err = np.linalg.norm(pred - r.render(target), axis=1) / unit
    return np.where(valid, err, np.inf), z


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def validation(cell, m, unit):
    x, a, y = cell.dev
    r = cell.renderer
    h = fit.encode(m, r.render(x).astype(np.float32))
    value = 0.0
    alive = np.ones(len(x), bool)
    for i, op in enumerate(a.astype(np.float32).transpose(1, 0, 2)):
        h = fit.step(m, h, op)
        err, _ = distances(r, fit.decode(m, h).astype(float), y[:, i], unit)
        alive &= np.isfinite(err) & np.isfinite(h).all(1)
        if i + 1 in (1, 4):
            value += 0.5 * rate(np.where(alive, err, np.inf)) / world.DEPTHS[i + 1]
    return value


def goals(ends, truth, unit, unreachable):
    report = {}
    for key, goal in {**truth, "unreachable": unreachable}.items():

        def possible(table, goal=goal):
            return np.column_stack(
                [np.linalg.norm(table[k] - goal, axis=1) / unit <= 0.01 for k in ("ab", "ba")]
            )

        expected, actual = possible(truth), possible(ends)
        if key == "unreachable" and expected.any():
            raise ValueError("reachable impossible goal")
        ok = (
            (expected == actual).all(1)
            & np.isfinite(ends["ab"]).all(1)
            & np.isfinite(ends["ba"]).all(1)
        )
        report[key] = {
            "matched": int(ok.sum()),
            "pass": bool(ok.sum() >= 122),
            "both_acceptable": int(expected.all(1).sum()),
        }
    return report


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def evaluate(cell, m, unit, relabel=False):
    encode, decode, step = functions(m)
    tp = float if isinstance(m, tuple) else np.float32
    r = cell.renderer
    scores = {}
    ends = {}
    truth = {}
    seconds = perf_counter()
    for name, (x, actions, states) in cell.panels.items():
        a = actions @ world.LABEL if relabel else actions
        observed = r.render(x).astype(tp)
        h = encode(observed)
        first = decode(h).astype(float)
        recon, _ = distances(r, first, x, unit)
        alive = np.isfinite(recon)
        if name == "ab":
            start_codes = h.copy()
            common = witness_future(cell, x, actions[0, 0])
        for depth, op in enumerate(a.astype(tp).transpose(1, 0, 2)):
            h = step(h, op)
            pred = decode(h).astype(float)
            error, z = distances(r, pred, states[:, depth], unit)
            alive &= np.isfinite(error) & np.isfinite(h).all(1)
        error[~alive] = np.inf
        threshold = 0.01 if len(a[0]) == 2 else world.DEPTHS[len(a[0])]
        row = summary(error, threshold)
        row["initial"] = summary(recon, 0.005)
        row["hidden_worst"] = finite(np.linalg.norm(z - states[:, -1], axis=1).max())
        row["rerender_worst"] = finite(np.linalg.norm(pred - r.render(z), axis=1).max() / unit)
        row["state_bytes"] = h.shape[1] * h.itemsize
        scores[name] = row
        if name in ("ab", "ba"):
            ends[name] = np.where(alive[:, None], pred, np.nan)
            truth[name] = r.render(states[:, -1])
    decision = goals(ends, truth, unit, np.tile(r.render(np.array([3.0, 3.0])), (128, 1)))
    i, j = np.triu_indices(128, k=1)
    norm = np.linalg.norm(start_codes, axis=1)
    close = np.linalg.norm(start_codes[i] - start_codes[j], axis=1) <= 1e-6 * np.maximum(
        1.0, np.maximum(norm[i], norm[j])
    )
    far = np.linalg.norm(common[i] - common[j], axis=1) / unit > 0.02
    collisions = int((close & far).sum())
    passed = all(
        (k in ("ab", "ba") or v["pass"]) and v["initial"]["pass"] for k, v in scores.items()
    ) and all(v["pass"] for v in decision.values())
    return {
        "panels": scores,
        "goals": decision,
        "collisions": collisions,
        "predicted_gap_min": finite(np.linalg.norm(ends["ab"] - ends["ba"], axis=1).min() / unit),
        "true_gap_min": float(np.linalg.norm(truth["ab"] - truth["ba"], axis=1).min() / unit),
        "pass": passed,
        "seconds": perf_counter() - seconds,
    }


def witness_future(cell, x, action):
    a = np.tile(action, (len(x), 1, 1))
    return cell.renderer.render(world.w.truth(cell.law, x, a, cell.frame)[:, 0])
