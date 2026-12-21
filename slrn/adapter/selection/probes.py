"""Fit on original train rows only. State reads have no slot-index argument."""

import json
import math

import torch
from torch.nn import functional as F

from ..bench import require
from ..s1_data import BATCH, SEEDS

EPOCHS = 4
RIDGE = 0.001


def unit(x, mean, weight):
    return F.normalize(F.linear(x.float() - mean, weight), dim=-1, eps=1e-6)


def directions(address, pre, query):
    k = unit(pre, address["pre_mean"], address["key"])
    q = unit(query, address["query_mean"], address["query"])
    return k, q


def train_address(pre, query, slots, dim, path):
    require(
        len(pre) % BATCH == 0 and len(pre) == len(query) == len(slots), "incomplete train batches"
    )
    generator = torch.Generator().manual_seed(SEEDS["train"])
    init = torch.nn.init.orthogonal_(torch.empty(dim, pre.size(-1)), generator=generator)
    key = torch.nn.Parameter(init.to(pre.device).clone())
    read = torch.nn.Parameter(key.detach().clone())
    address = {
        "key": key,
        "query": read,
        "pre_mean": pre.float().mean((0, 1)),
        "query_mean": query.float().mean((0, 1)),
    }
    opt = torch.optim.AdamW([key, read], lr=0.001, weight_decay=0.01)
    target = F.one_hot(slots, num_classes=pre.shape[1]).float()
    steps = EPOCHS * (len(pre) // BATCH)
    with path.open("x") as stream:
        for i in range(steps):
            start = (i * BATCH) % len(pre)
            batch = slice(start, start + BATCH)
            lr = 0.0005 * (1 + math.cos(math.pi * i / steps))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            k, q = directions(address, pre[batch], query[batch])
            loss = ((q @ k.transpose(1, 2) - target[batch]) ** 2).sum(-1).mean()
            loss.backward()
            step = {
                "step": i + 1,
                "start": start,
                "lr": lr,
                "loss": loss.item(),
                "key_grad": key.grad.norm().item(),
                "query_grad": read.grad.norm().item(),
            }
            print(json.dumps(step, allow_nan=False), file=stream, flush=True)
            opt.step()
    require(all(torch.isfinite(x).all().item() for x in address.values()), "invalid projections")
    return {k: x.detach() for k, x in address.items()}


def ridge(features, labels):
    x = features.flatten(0, 1).double()
    y = F.one_hot(labels.flatten(), num_classes=512).double()
    require(len(x) == len(y) and len(x) > 0, "invalid ridge data")
    mean = x.mean(0)
    scale = x.std(0, correction=0).clamp_min(1e-6)
    intercept = y.mean(0)
    z = (x - mean) / scale
    gram = z.T @ z / len(x)
    gram.diagonal().add_(RIDGE)
    rhs = z.T @ (y - intercept) / len(x)
    w = torch.linalg.solve(gram, rhs)
    require(
        torch.isfinite(w).all().item()
        and (gram @ w - rhs).norm().item() <= 1e-8 * max(1.0, rhs.norm().item()),
        "ridge solve failed",
    )
    return {"mean": mean, "scale": scale, "intercept": intercept, "weight": w.contiguous()}


def scores(probe, x):
    return ((x.double() - probe["mean"]) / probe["scale"]) @ probe["weight"] + probe["intercept"]


def oracle(rows, slots):
    return rows[torch.arange(len(rows), device=rows.device)[:, None], slots]


def swap(x):
    require(len(x) % 2 == 0, "donors need pairs")
    return x.reshape(-1, 2, *x.shape[1:]).flip(1).reshape_as(x)


def clean_read(query, state, mean):
    return query @ state + mean


def matrices(head, values, k, mean):
    # Both scans start from empty state. There is no softmax over records.
    items = head.extract(values)
    centered = items[1] - mean
    return head.scan(items), k.transpose(1, 2) @ centered, items[1]


def fit_head(head, train, address, slots, y):
    pre, values = train["original"].unbind(1)
    k, q = directions(address, pre, train["query"])
    mean = head.value(values.float()).mean((0, 1))
    stock, clean, v = matrices(head, values, k, mean)
    return {
        "v_mean": mean,
        "value": ridge(oracle(v, slots), y),
        "stock": ridge(head.read(train["query"], stock), y),
        "refit": ridge(clean_read(q, clean, mean), y),
    }


def checked_read(q, matrix, mean, k, v):
    # The explicit expansion is an audit only. Prediction consumes qS.
    read = clean_read(q, matrix, mean)
    direct = (q @ k.transpose(1, 2)) @ (v - mean)
    error = (read - mean - direct).flatten(1).norm(dim=1) / direct.flatten(1).norm(dim=1).clamp_min(
        1e-8
    )
    require((error <= 1e-5).all().item(), "mixture reconstruction failed")
    return read, error


def canary(head, k, values, query, q, mean):
    # Change the immediate predecessor, keep the current row and shapes fixed.
    values = values.contiguous()

    def reads(keys, rows):
        a, b, _ = matrices(head, rows, keys, mean)
        return head.read(query, a), clean_read(q, b, mean)

    start = reads(k, values)
    # Exercise an arbitrary prior state, then test a single predecessor substitution.
    alt_k, alt_v = k.clone(), values.clone()
    alt_k[0], alt_v[0] = k[-1], values[-1]
    alt = reads(alt_k, alt_v)
    again = reads(k, values)
    for x, y, z in zip(start, again, alt, strict=True):
        require(torch.equal(x, y) and torch.equal(x[1:], z[1:]), "state reset or predecessor drift")
