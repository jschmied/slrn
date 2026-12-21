"""Fit once on train, then evaluate isolated reads on unchanged development draws."""

import torch
from safetensors.torch import save_file

from ..addressing.inputs import indices
from ..addressing.polarity import ARMS
from ..bench import require
from ..s1_data import BATCH
from .data import SIDES
from .probes import (
    canary,
    checked_read,
    clean_read,
    directions,
    fit_head,
    matrices,
    oracle,
    ridge,
    scores,
    swap,
    train_address,
)


def fit(features, heads, cases, out, log):
    require(set(features) == {"original", "query"} and set(heads) == set(ARMS), "train inputs")
    query = features["query"]
    pre, values = features["original"].unbind(1)
    target = torch.tensor([c.history.queries for c in cases], device=query.device)
    y = torch.tensor([c.row.targets for c in cases], device=query.device)
    dim = heads[ARMS[0]].key.out_features
    address, _ = log.measure(
        "slot_fit", train_address, pre, query, target, dim, out / "steps.jsonl"
    )
    probes = {"address": address}
    probes["raw"], _ = log.measure("ridge_raw", ridge, oracle(values, target), y)
    probes["suffix"], _ = log.measure("ridge_suffix", ridge, query, y)
    for arm in ARMS:
        probes[arm], _ = log.measure(
            "ridge_head", fit_head, heads[arm], features, address, target, y, arm=arm
        )

    def tensors(node, prefix=""):
        for name, val in node.items():
            if isinstance(val, dict):
                yield from tensors(val, prefix + name + ".")
            else:
                yield prefix + name, val.contiguous()

    save_file(dict(tensors(probes)), out / "probes.safetensors")
    return probes


def record(data, key, side, decoder, x):
    s = scores(decoder, x)
    require(torch.isfinite(s).all().item(), "nonfinite scores")
    if side == "zero":
        require(torch.equal(s, s[0, 0].expand_as(s)), "zero-state predictions vary")
    prefix = f"{key}/{side}/"
    data[prefix + "top"] = s.argmax(-1).cpu().numpy()
    data[prefix + "max"] = s.amax(-1).cpu().numpy()
    for label in ("y", "z", "edited"):
        idx = torch.as_tensor(data[label], device=x.device)
        data[prefix + label] = s.gather(2, idx[..., None]).squeeze(2).cpu().numpy()


def variants(side, x):
    yield side, x
    if side == "original":
        yield "donor", swap(x)
        yield "zero", torch.zeros_like(x)


@torch.no_grad()
def evaluate(features, cases, heads, probes):
    data = indices(cases)
    query = features["query"]
    target = torch.as_tensor(data["target"], device=query.device)
    data["edited"] = torch.tensor([c.targets("edited") for c in cases]).numpy()
    data["change"] = torch.tensor([c.row.change for c in cases]).numpy()
    for side in SIDES:
        pre, values = features[side].unbind(1)
        k, q = directions(probes["address"], pre, query)
        # This slot array is an audit output only. No decoder consumes it.
        data["slots/" + side] = (q @ k.transpose(1, 2)).cpu().numpy()
        for variant, rows in variants(side, values):
            record(data, "raw", variant, probes["raw"], oracle(rows, target))
            # The question is unchanged by a donor swap, edit or derangement.
            suffix = torch.zeros_like(query) if variant == "zero" else query
            record(data, "suffix", variant, probes["suffix"], suffix)
        for arm in ARMS:
            head = heads[arm]
            p = probes[arm]
            mean = p["v_mean"]
            if side == "original":
                canary(head, k[:BATCH], values[:BATCH], query[:BATCH], q[:BATCH], mean)
            stock, clean, v = matrices(head, values, k, mean)
            read, error = checked_read(q, clean, mean, k, v)
            data[arm + "/error/" + side] = error.cpu().numpy()
            for variant, rows in variants(side, v):
                record(data, arm + "/value", variant, p["value"], oracle(rows, target))
            for variant, state in variants(side, stock):
                record(data, arm + "/stock", variant, p["stock"], head.read(query, state))
            for variant, state in variants(side, clean):
                x = read if variant == side else clean_read(q, state, mean)
                record(data, arm + "/fixed", variant, p["value"], x)
                record(data, arm + "/refit", variant, p["refit"], x)
    return data
