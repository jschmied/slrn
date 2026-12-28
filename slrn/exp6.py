"""Exp 6 public observations, static decoders and online NumPy traversal."""

import hashlib
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from data.e1 import permutation_table
from data.e1_floor import graphs, twins

from . import c3
from .routing import Controller

DEV = 891200
TEST = (891201, 891202, 891203, 891204)
WEIGHTS = {
    891103: "23570c8d8f6e73345061d59d8dc3a734e7e44e2d3fa885eca23bc5a942c0786b",
    891104: "4d7283cc58ab077d5c53b9c8de8552e15646b813ddba6559ac80103f409a3dc6",
    891105: "6f42ca0ab6f4fbe6602903c940a28361c8abda296cb2f3f49020a308af20aa08",
    891106: "4d635a71f9857eaa74dac6c63dbec46dc15f8aa6cdd5bbc8d40afa410987d03b",
}
K, WIDTH, BATCH, CAP = 40, 48, 128, 42
STORES = ("m8b", "hard", "soft", "pair", "demix", "compiled")
ARMS = tuple(f"{e}-{s}" for e in ("scalar", "explicit") for s in STORES)
CONDITIONS = ("clean", "mixed")


class Public(NamedTuple):
    keys: np.ndarray
    labels: np.ndarray
    query: np.ndarray
    pointers: np.ndarray
    halt: np.ndarray
    start: np.ndarray


class Truth(NamedTuple):
    route: np.ndarray
    length: np.ndarray
    answer: np.ndarray
    ordinary: np.ndarray
    pairs: np.ndarray
    op: np.ndarray


class Trace(NamedTuple):
    path: np.ndarray
    decoded: np.ndarray
    steps: np.ndarray
    answer: np.ndarray
    tied: np.ndarray
    stopped: np.ndarray


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def block(seed, index):
    rng = np.random.default_rng([seed, index, 601])
    common = np.repeat(rng.standard_normal((8, WIDTH)), 5, axis=0)
    keys = unit(np.sqrt(0.7) * common + np.sqrt(0.3) * rng.standard_normal((K, WIDTH))).astype("f4")
    labels = rng.permutation(np.repeat(np.arange(8, dtype="u1"), 5))
    a = graphs([seed, index, 602], "D4", K, np.repeat(np.arange(1, 9), 12), True)
    b = twins([seed, index, 603], "D4", K, 3, True)
    first = rng.choice(64, 16, replace=False)
    subset = np.r_[first, first + 64]
    order = rng.permutation(BATCH)
    inverse = np.argsort(order)

    def combine(name):
        return np.concatenate([getattr(a, name), getattr(b, name)[subset]])

    fields = combine("fields")
    op = fields[:, :, 0]
    aliases = np.argsort(labels).reshape(8, 5)
    others = np.array([np.flatnonzero(labels != i) for i in range(8)])
    clean = keys[aliases[op, rng.integers(5, size=op.shape)]]
    secondary = keys[others[op, rng.integers(35, size=op.shape)]]
    mixed = (
        0.6 * clean + 0.4 * secondary + 0.02 * unit(rng.standard_normal(clean.shape)).astype("f4")
    )
    same = op[96:112] == op[112:]
    for q in (clean, mixed):
        q[112:][same] = q[96:112][same]
    pointers = fields[order, :, 1:3].astype("u1")
    halt = fields[order, :, 3].astype("u1")
    start = combine("start")[order].astype("u1")
    inputs = {
        name: Public(keys, labels, q[order], pointers, halt, start)
        for name, q in zip(CONDITIONS, (clean, mixed), strict=True)
    }
    truth = Truth(
        combine("route")[order],
        combine("lengths")[order],
        combine("answer")[order],
        inverse[:96].reshape(8, 12),
        inverse[96:].reshape(2, 16),
        op[order],
    )
    return inputs, truth


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint(grid, fit):
    path = Path(grid) / f"grid-confirm-D4-{fit}-scalar-B-all-mixed-cold" / "final.pt"
    if sha(path) != WEIGHTS[fit]:
        raise ValueError(f"checkpoint drift {fit}")
    model = Controller("D4", "scalar")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


@torch.no_grad()
def compile_model(model):
    # The input to op_head is one-hot, so its eight decisions can be cached.
    z = model.op_head(torch.eye(8))
    ranked = z.topk(2).values
    halt = model.halt_head.net
    return {
        k: v.contiguous().numpy().copy()
        for k, v in {
            "start": model.start,
            "ops": c3.table(model.raw, "SO4x3")[z.argmax(1)],
            "tie": ranked[:, 0] == ranked[:, 1],
            "decoder": 4 * torch.nn.functional.normalize(model.decoder.weight, dim=1).T,
            "branch": model.branch_head.weight[0],
            "bias": model.branch_head.bias,
            "halt": halt.weight[0],
            "offset": halt.bias,
        }.items()
    }


def executors(grid, fit):
    return {
        "scalar": compile_model(checkpoint(grid, fit)),
        "explicit": {"table": permutation_table(4).astype("u1")},
    }


def build(store, keys, labels):
    """Return all arrays used by the online lookup, including label caches."""
    if store == "hard":
        return keys.T, labels
    if store == "pair":
        # Exact two-source fit with squared error, including the clean singleton.
        i, j = np.nonzero(labels[:, None] != labels)
        choices = np.concatenate((keys, 0.6 * keys[i] + 0.4 * keys[j]))
        return choices.T, np.r_[labels, labels[i]], -0.5 * np.einsum("ij,ij->i", choices, choices)
    values = np.eye(8, dtype="f4")[labels]
    if store == "soft":
        return keys.T, values
    q, r = np.linalg.qr(keys.T, mode="reduced")
    if store == "demix":
        return q @ np.linalg.solve(r.T, np.eye(K, dtype="f4")), values
    if store in ("m8b", "compiled"):
        return (q @ np.linalg.solve(r.T, values),)
    raise ValueError(store)


def choose(scores):
    index = scores.argmax(1)
    best = np.take_along_axis(scores, index[:, None], axis=1)
    return index, (scores == best).sum(1) != 1


def decode(store, bank, query, beta):
    scores = query @ bank[0]
    if store in ("hard", "pair"):
        if store == "pair":
            scores += bank[2]
        i, tie = choose(scores)
        return bank[1][i], tie
    if store == "soft":
        scores -= scores.max(1, keepdims=True)
        scores *= beta
        np.exp(scores, out=scores)
        # Shared positive normalizer cancels for the label argmax.
    if store in ("demix", "soft"):
        scores = scores @ bank[1]
    return choose(scores)


def tune(dev, truth):
    counts = {}
    for beta in (1, 4, 8, 16, 32, 64, 128):
        hits = 0
        for x in dev.values():
            bank = build("soft", x.keys, x.labels)
            pred, tie = decode("soft", bank, x.query.reshape(-1, WIDTH), beta)
            hits += int(((pred == truth.op.ravel()) & ~tie).sum())
        counts[str(beta)] = hits
    return int(max(counts, key=counts.get)), counts


def traverse(x, arm, models, beta):
    """Timed boundary. The dictionary and compact graph arrays are common inputs."""
    executor, store = arm.split("-")
    m = models[executor]
    learned = executor == "scalar"
    bank = build(store, x.keys, x.labels)
    n = len(x.start)
    pc = x.start.copy()
    state = np.tile(m["start"], (n, 1)) if learned else np.zeros(n, dtype="u1")
    live = np.arange(n)
    path = np.full((n, CAP), -1, dtype="i1")
    decoded = np.full_like(path, -1)
    steps = np.full(n, CAP, dtype="u1")
    stopped = np.zeros(n, dtype=bool)
    tied = stopped.copy()
    for t in range(CAP):
        current = pc[live]
        path[live, t] = current
        token, tie = decode(store, bank, x.query[live, current], beta)
        decoded[live, t] = token
        bit = x.halt[live, current]
        if learned:
            old = state[live].reshape(-1, 3, 4, 1)
            h = (m["ops"][token] @ old).reshape(-1, 12)
            branch = h @ m["branch"] + m["bias"]
            tie |= m["tie"][token] | (branch == 0)
            side = (branch >= 0).astype(np.intp)
            stop = h @ m["halt"][1:] + bit * m["halt"][0] + m["offset"] >= 0
        else:
            h = m["table"][token, state[live]]
            side = h & 1
            stop = bit == 1
        state[live] = h
        tied[live] |= tie
        done = live[stop]
        steps[done] = t + 1
        stopped[done] = True
        if len(done) == len(live):
            break
        keep = ~stop
        live = live[keep]
        pc[live] = x.pointers[live, current[keep], side[keep]]
    if learned:
        answer, tie = choose(state @ m["decoder"])
        tied |= tie
    else:
        answer = state
    return Trace(path, decoded, steps, answer.astype("u1"), tied, stopped)


def metrics(tr, truth):
    answer = tr.answer == truth.answer
    stop = tr.stopped & (tr.steps == truth.length)
    needed = np.arange(CAP) < truth.length[:, None]
    route = ((tr.path == truth.route) | ~needed).all(1)
    joint = answer & stop & route & ~tr.tied

    def counts(mask):
        return mask[truth.ordinary].sum(1).tolist()

    def pairs(mask):
        return int(mask[truth.pairs].all(0).sum())

    return {
        "answer": counts(answer),
        "route": counts(route),
        "stop": counts(stop),
        "joint": counts(joint),
        "both": pairs(answer),
        "pair_joint": pairs(joint),
        "ties": int(tr.tied.sum()),
        "cap_misses": int((~tr.stopped).sum()),
        "reads": int(tr.steps.sum()),
    }
