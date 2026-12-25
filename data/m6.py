"""Paired serial tasks for the M6 exploratory study."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from data.dihedral import ORDERS, alphabet, inverse, multiply, streams
from slrn.lanes_run import protocol


class Batch(NamedTuple):
    x: np.ndarray
    y: np.ndarray


def interleave(a, b):
    return np.stack((a, b), 1).reshape(-1, *a.shape[1:])


def flat(mode, law, rep):
    plan = protocol(mode, law, rep)
    _, train, _, test = streams(plan)
    cases = {}
    for length, b in test.items():
        n = len(b["site"])

        def twins(x, n=n):
            return interleave(x[:n], x[n : 2 * n])

        cases[f"L{length}"] = Batch(twins(b["x"]), twins(b["group"]))
    return [Batch(b["x"], b["group"]) for b in train], cases


@lru_cache(None)
def splits(n, d):
    return [
        (k, i, j)
        for k in range(1, n)
        for i in range(d)
        for j in range(d)
        if max(i, j) == d - 1 and i + 1 <= k <= 2**i and j + 1 <= n - k <= 2**j
    ]


def shape(n, d, rng):
    if n == 1:
        return (0,)
    options = splits(n, d)
    k, i, j = options[rng.integers(len(options))]
    return (6, *shape(k, i, rng), *shape(n - k, j, rng), 7)


@lru_cache(None)
def pool(n, d):
    rng = np.random.default_rng([810, n, d])
    shapes = sorted({shape(n, d, rng) for _ in range(128)})
    if len(shapes) < 2:
        raise ValueError("unique shape")
    return np.array(shapes, dtype=np.uint8)


def expression(words, forms, law):
    # Evaluate an entire batch in parallel with a generator-only stack.
    n = ORDERS[law]
    x = forms.copy()
    x[x == 0] = words.ravel()
    stack = np.zeros_like(words, dtype=int)
    top = np.zeros(len(words), dtype=int)
    for token in x.T:
        push = np.flatnonzero(token < 6)
        stack[push, top[push]] = alphabet(n)[0][token[push]]
        top[push] += 1
        pop = np.flatnonzero(token == 7)
        top[pop] -= 1
        a = top[pop] - 1
        stack[pop, a] = multiply(stack[pop, a], inverse(stack[pop, a + 1], n), n)
    if not (top == 1).all():
        raise ValueError("bad expression")
    return Batch(x, stack[:, 0])


def bracket(rng, law, n, d, count, blocked, reserve):
    shapes = pool(n, d)
    rows = []
    for _ in range(32):
        size = max(32, 2 * (count - len(rows)))
        words = rng.integers(6, size=(size, n), dtype=np.uint8)
        i = rng.integers(len(shapes), size=size)
        j = (i + rng.integers(1, len(shapes), size=size)) % len(shapes)
        a, b = (expression(words, shapes[index], law) for index in (i, j))
        for k in np.flatnonzero(a.y != b.y):
            key = words[k].tobytes()
            if key in blocked:
                continue
            if reserve:
                blocked.add(key)
            rows.append((a.x[k], b.x[k], a.y[k], b.y[k]))
            if len(rows) == count:
                x, z, y, w = map(np.array, zip(*rows, strict=True))
                return Batch(interleave(x, z), interleave(y, w))
    raise RuntimeError("pair rejection exhausted")


def brackets(law, seed, smoke):
    blocked = set()
    test = {}
    for i, (n, d) in enumerate(((8, 4), (8, 6), (12, 4), (12, 7), (24, 9))):
        test[f"n{n}d{d}"] = bracket(
            np.random.default_rng([seed, 21, i]), law, n, d, 12 if smoke else 1024, blocked, True
        )
    train = []
    for i in range(4 if smoke else 1250):
        n, d = ((5, 3), (6, 3), (7, 3), (8, 4))[i % 4]
        train.append(
            bracket(
                np.random.default_rng([seed, 20, i]), law, n, d, 8 if smoke else 96, blocked, False
            )
        )
    return train, test
