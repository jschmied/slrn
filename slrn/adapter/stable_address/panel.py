"""Matrix-only predictions followed by explicit coefficient and crossed-read audits."""

import numpy as np
import torch

from ..addressing.polarity import ARMS
from ..bench import require
from ..interference.panel import compare
from ..interference.states import audit
from ..s1_data import BATCH
from ..selection.data import SIDES
from ..selection.experiment import record
from ..selection.probes import swap, unit
from ..write_order.panel import panel as replay
from ..write_order.states import decompose, expansion, factor, permutation_error, write

ROUTES = ("shared_add", "shared_ridge")
CROSSED = ("ridge", "centered")


def build(route, keys, values, chol=None):
    if route == "shared_add":
        return keys.mT @ values
    require(route == "shared_ridge", "unknown address route")
    return write("ridge", keys, values, chol)


def check_reset(route, keys, values, state):
    build(route, keys.flip(1), values.flip(1))
    require(torch.equal(state, build(route, keys, values)), "address reset drift")
    changed = values.clone()
    changed[0].zero_()
    fresh = build(route, keys, changed)
    require(not fresh[0].any() and torch.equal(fresh[1:], state[1:]), "address predecessor drift")


def read(query, state):
    return query @ state


def predict(data, keys, q, rows, probes):
    # Write operators take no query, labels or slot indices. Only S reaches read().
    chol = factor(keys)
    predictions = {}
    for route in ROUTES:
        for arm in ARMS:
            key = f"{arm}/{route}"
            for side in SIDES:
                u = rows[side][arm]
                state = build(route, keys, u, chol)
                if route == "shared_ridge":
                    data[f"{key}/permutation/{side}"] = (
                        permutation_error(keys, u, state).cpu().numpy()
                    )
                variants = {side: state}
                if side == "original":
                    check_reset(route, keys, u, state)
                    variants.update(donor=swap(state), zero=torch.zeros_like(state))
                for label, s in variants.items():
                    signal = read(q, s)
                    if label == "zero":
                        require(not signal.any(), "nonzero empty read")
                    predictions[key, label] = signal
                    record(data, key, label, probes[arm]["value"], signal + probes[arm]["v_mean"])
                del state, variants, s
    return predictions


def geometry(data, keys, q):
    c = keys.double()
    cos = q.double() @ c.mT
    data["address/spectrum"] = np.linalg.eigvalsh((c @ c.mT).cpu().numpy())

    def at(field):
        idx = torch.as_tensor(data[field], device=c.device)
        return cos.gather(2, idx[..., None]).squeeze(-1)

    target = at("target")
    data["address/cosine"] = target.cpu().numpy()
    for foil in ("name", "relation"):
        data["address/margin_" + foil] = (target - at(foil)).cpu().numpy()
    return cos


def save_drift(data, key, a, b, u, v, position):
    pieces = []
    for start in range(0, len(a), BATCH):
        sl = slice(start, start + BATCH)
        pieces.append(decompose(a[sl], b[sl], u[sl], v[sl], position[sl]))
    for name in pieces[0]:
        data[f"{key}/drift/{name}"] = torch.cat([p[name] for p in pieces]).cpu().numpy()


def verify_reads(data, keys, q, rows, predictions, position):
    cos = geometry(data, keys, q)
    for route in ROUTES:
        if route == "shared_add":
            coeff = cos
            donor = q.double() @ swap(keys).double().mT
        else:
            coeff = expansion("ridge", keys, q)
            donor = expansion("ridge", swap(keys), q)
        # One invariant address per record was checked before the writer ran.
        for side in (*SIDES, "donor"):
            a = donor if side == "donor" else coeff
            data[f"{route}/slots/{side}"] = a.contiguous().cpu().numpy()
            for arm in ARMS:
                key = f"{arm}/{route}"
                u = swap(rows["original"][arm]) if side == "donor" else rows[side][arm]
                pred = predictions[key, side]
                err = audit(pred, pred.new_zeros(()), a, u)
                data[f"{key}/error/{side}"] = err.cpu().numpy()
        for arm in ARMS:
            save_drift(
                data,
                f"{arm}/{route}",
                coeff,
                coeff,
                rows["original"][arm],
                rows["edited"][arm],
                position,
            )


def crossed(data, rows, probes, position):
    # Post-prediction audit only. Neither crossed assignment is eligible.
    for route in CROSSED:
        a, b = [
            torch.as_tensor(data[f"{route}/slots/{side}"], device=position.device)
            for side in ("original", "edited")
        ]
        for arm in ARMS:
            u, v = rows["original"][arm], rows["edited"][arm]
            p = probes[arm]
            for label, coeff, values in (("aV", a, v), ("bU", b, u)):
                key = f"cross/{arm}/{route}/{label}"
                pred = (coeff @ values.double() + p["v_mean"].double()).float()
                record(data, f"cross/{arm}/{route}", label, p["value"], pred)
                # Change one input at a time from the original aU endpoint.
                save_drift(data, key, a, coeff, u, values, position)


@torch.no_grad()
def panel(features, cases, heads, probes, previous, prior, order, keys, log):
    data, drift, prior_drift = replay(features, cases, heads, probes, previous, prior, log)
    order_drift = compare(data, order)
    log.event("write_order_anchor", "verified", drift=order_drift)
    address = probes["address"]
    q = unit(features["query"], address["query_mean"], address["query"])
    rows = {
        s: {a: heads[a].value(features[s][:, 1].float()) - probes[a]["v_mean"] for a in ARMS}
        for s in SIDES
    }
    predictions = predict(data, keys, q, rows, probes)
    log.event("shared", "predicted")
    position = torch.as_tensor(
        data["target"][np.arange(len(cases)), data["change"]], device=q.device
    )
    verify_reads(data, keys, q, rows, predictions, position)
    crossed(data, rows, probes, position)
    log.event("shared", "audited")
    return data, drift, prior_drift, order_drift
