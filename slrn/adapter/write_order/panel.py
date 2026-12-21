"""Share frozen features and ridge factorizations across heads, never across prefixes."""

import torch

from ..addressing.polarity import ARMS
from ..bench import require
from ..interference.panel import compare
from ..interference.panel import panel as replay
from ..interference.states import audit
from ..s1_data import BATCH
from ..selection.data import SIDES
from ..selection.experiment import record
from ..selection.probes import directions, swap
from .states import ROUTES, decompose, expansion, factor, permutation_error, read, write


def reset_check(route, k, u, state):
    write(route, k.flip(1), u.flip(1))
    require(torch.equal(state, write(route, k, u)), "state reset drift")
    keys, values = k.clone(), u.clone()
    keys[0].zero_()
    values[0].zero_()
    other = write(route, keys, values)
    require(torch.equal(other[1:], state[1:]) and not other[0].any(), "predecessor drift")


def apply(data, route, side, k, q, rows, probes, coeff):
    parts = {a: {s: [] for s in coeff} for a in ARMS}
    errors = {a: [] for a in ARMS}
    if side == "original":
        for arm in ARMS:
            parts[arm]["zero"] = []
    for start in range(0, len(k), BATCH):
        sl = slice(start, start + BATCH)
        keys = k[sl]
        chol = factor(keys) if route == "ridge" else None
        for arm in ARMS:
            u, mean = rows[arm][sl], probes[arm]["v_mean"]
            state = write(route, keys, u, chol)
            if route == "ridge":
                errors[arm].append(permutation_error(keys, u, state))
            if side == "original":
                if start == 0:
                    reset_check(route, keys, u, state)
                parts[arm]["donor"].append(read(route, q[sl], swap(state), mean))
                parts[arm]["zero"].append(read(route, q[sl], torch.zeros_like(state), mean))
            parts[arm][side].append(read(route, q[sl], state, mean))
            del state
    for arm in ARMS:
        key = f"{arm}/{route}"
        if route == "ridge":
            data[f"{key}/permutation/{side}"] = torch.cat(errors[arm]).cpu().numpy()
        for variant, chunks in parts[arm].items():
            pred = torch.cat(chunks)
            mean = probes[arm]["v_mean"]
            if variant == "zero":
                require(torch.equal(pred, mean.expand_as(pred)), "zero-state drift")
                err = pred.new_zeros(len(pred))
            else:
                u = swap(rows[arm]) if variant == "donor" else rows[arm]
                err = audit(pred, mean, coeff[variant], u)
            data[f"{key}/error/{variant}"] = err.cpu().numpy()
            record(data, key, variant, probes[arm]["value"], pred.float())


def edit_drift(data, original, edited):
    # This audit runs only after every prediction is final.
    device = original[ARMS[0]].device
    position = data["target"][range(len(data["change"])), data["change"]]
    position = torch.as_tensor(position, device=device)
    for route in ("fixed", "delta", "quadratic", *ROUTES):
        prefix = "" if route == "fixed" else route + "/"
        a, b = [
            torch.as_tensor(data[prefix + "slots/" + s], device=device)
            for s in ("original", "edited")
        ]
        for arm in ARMS:
            pieces = []
            for start in range(0, len(a), BATCH):
                sl = slice(start, start + BATCH)
                pieces.append(
                    decompose(a[sl], b[sl], original[arm][sl], edited[arm][sl], position[sl])
                )
            for name in pieces[0]:
                data[f"{arm}/{route}/drift/{name}"] = (
                    torch.cat([z[name] for z in pieces]).cpu().numpy()
                )


@torch.no_grad()
def panel(features, cases, heads, probes, previous, prior, log):
    data, drift = replay(features, cases, heads, probes, previous, log)
    prior_drift = compare(data, prior)
    log.event("interference", "verified", drift=prior_drift)
    rows = {}
    for side in SIDES:
        pre, values = features[side].unbind(1)
        k, q = directions(probes["address"], pre, features["query"])
        rows[side] = {a: heads[a].value(values.float()) - probes[a]["v_mean"] for a in ARMS}
        for route in ROUTES:
            coeff = {side: expansion(route, k, q)}
            if side == "original":
                coeff["donor"] = expansion(route, swap(k), q)
            for variant, c in coeff.items():
                data[f"{route}/slots/{variant}"] = c.contiguous().cpu().numpy()
            apply(data, route, side, k, q, rows[side], probes, coeff)
            log.event("write_order", "progress", side=side, route=route)
    edit_drift(data, rows["original"], rows["edited"])
    return data, drift, prior_drift
