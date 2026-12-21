"""Replay the frozen selection receipt before computing new development scores."""

import numpy as np
import torch

from ..addressing.polarity import ARMS
from ..bench import require
from ..s1_data import BATCH
from ..selection.data import SIDES
from ..selection.experiment import evaluate, record
from ..selection.probes import directions, swap
from .states import ROUTES, audit, expansion, read, write


def compare(data, previous):
    require(set(data) == set(previous), "anchor fields changed")
    drift = {"slots": 0.0, "scores": 0.0, "error": 0.0}
    for key, old in previous.items():
        new = data[key]
        require(old.shape == new.shape and old.dtype == new.dtype, "anchor schema drift")
        if old.dtype.kind != "f":
            require(np.array_equal(new, old), f"anchor prediction or assignment drift {key}")
        else:
            group = (
                "slots" if key.startswith("slots/") else "error" if "/error/" in key else "scores"
            )
            diff = float(np.max(np.abs(new - old)))
            require(diff <= 1e-5, f"anchor numeric drift {key}")
            drift[group] = max(drift[group], diff)
    return drift


def reset_check(route, k, u, state):
    # Interpose an unrelated history batch, then change just the first row.
    write(route, k.flip(1), u.flip(1))
    require(torch.equal(state, write(route, k, u)), "state reset drift")
    other_k, other_u = k.clone(), u.clone()
    other_k[0].zero_()
    other_u[0].zero_()
    other = write(route, other_k, other_u)
    require(torch.equal(state[1:], other[1:]) and not other[0].any(), "predecessor drift")


def apply(route, side, k, q, u, mean, coefficients):
    # Keep lifted matrices transient. Whole donor pairs stay inside each batch.
    predictions = {side: []}
    if side == "original":
        predictions.update(donor=[], zero=[])
    for start in range(0, len(k), BATCH):
        sl = slice(start, start + BATCH)
        state = write(route, k[sl], u[sl])
        predictions[side].append(read(route, q[sl], state, mean))
        if side == "original":
            if start == 0:
                reset_check(route, k[sl], u[sl], state)
            predictions["donor"].append(read(route, q[sl], swap(state), mean))
            predictions["zero"].append(read(route, q[sl], torch.zeros_like(state), mean))
        del state
    for variant, parts in predictions.items():
        pred = torch.cat(parts)
        if variant == "zero":
            require(torch.equal(pred, mean.expand_as(pred)), "zero-state drift")
            error = pred.new_zeros(len(pred))
        else:
            rows = swap(u) if variant == "donor" else u
            error = audit(pred, mean, coefficients[variant], rows)
        yield variant, pred, error


@torch.no_grad()
def panel(features, cases, heads, probes, previous, log):
    data = evaluate(features, cases, heads, probes)
    drift = compare(data, previous)
    log.event("anchor", "verified", drift=drift)
    for side in SIDES:
        pre, values = features[side].unbind(1)
        k, q = directions(probes["address"], pre, features["query"])
        for route in ROUTES:
            coefficients = {side: expansion(route, k, q)}
            if side == "original":
                coefficients["donor"] = expansion(route, swap(k), q)
            for variant, c in coefficients.items():
                # LAPACK may return strided solutions. Match the NPZ reduction
                # order exactly, including floating-point quarter means.
                data[f"{route}/slots/{variant}"] = c.contiguous().cpu().numpy()
            for arm in ARMS:
                p = probes[arm]
                mean = p["v_mean"]
                u = heads[arm].value(values.float()) - mean
                for variant, pred, error in apply(route, side, k, q, u, mean, coefficients):
                    record(data, f"{arm}/{route}", variant, p["value"], pred)
                    data[f"{arm}/{route}/error/{variant}"] = error.cpu().numpy()
            log.event("panel", "progress", side=side, route=route)
    return data, drift
