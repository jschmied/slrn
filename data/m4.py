"""M4 paired event streams. Each adjacent pair shares a nuisance draw."""

from dataclasses import dataclass

import numpy as np

from data.dihedral import ORDERS, alphabet, multiply

CENTERS = {"A": (0.25, 0.75), "B": (0.25, 0.5, 0.75)}
CELLS = {
    "train": (16, 0.5, False, 0.0),
    "interpolation": (16, 0.5, False, 0.0),
    "gap": (16, 0.5, True, 0.0),
    "jitter01": (16, 0.5, False, 0.01),
    "jitter03": (16, 0.5, False, 0.03),
    "jitter06": (16, 0.5, False, 0.06),
    "long64": (64, 0.5, False, 0.0),
    "long128": (128, 0.5, False, 0.0),
    "dense": (16, 0.8, False, 0.0),
}


@dataclass
class Panel:
    time: np.ndarray  # anchor followed by T physical timestamps
    token: np.ndarray  # opaque pulse payloads
    choices: np.ndarray  # externally fixed operation table indices
    clean: np.ndarray  # 0 idle, 1..m-1 action, m STOP
    observed: np.ndarray
    stop: np.ndarray
    answer: np.ndarray


def classify(task, time):
    intervals = time[:, 1:] - time[:, :1] if task == "A" else np.diff(time, axis=1)
    near = np.abs((intervals[..., None] - CENTERS[task] + 0.5) % 1 - 0.5) <= 0.08
    return np.where(near.any(-1), near.argmax(-1) + 1, 0)


def book(plan):
    rng = np.random.default_rng(plan["seed"])
    return rng.permutation(6), rng.permutation(plan["classes"])


def product(law, task, action, ops):
    n = ORDERS[law]
    factors = alphabet(n)[0]
    state = np.zeros(len(action), dtype=int)
    alive = np.ones(len(action), dtype=bool)
    for a, o in zip(action.T, ops.T, strict=True):
        alive &= a != len(CENTERS[task])
        factor = factors[o if task == "A" else np.where(a == 1, 0, 2)]
        state = np.where(alive & (a > 0), multiply(factor, state, n), state)
    return state


def sample(plan, task, cell, pairs, seed):
    length, density, far, sigma = CELLS[cell]
    rng = np.random.default_rng(seed)
    law = plan["task"]
    tokens, labels = book(plan)
    centers = np.array(CENTERS[task])
    m = len(centers)
    i = np.arange(pairs)
    stop = rng.integers(max(10, length // 3), length - 2, pairs)
    t = np.arange(length)[None, :]
    count = np.floor((1 - density) * stop + rng.random(pairs)).astype(int)
    # Reserve two sites in the prefix, then randomly choose other active sites.
    j = (rng.random(pairs) * (stop - (task == "B"))).astype(int)
    k = j + 1
    if task == "A":
        k = (j + 1 + (rng.random(pairs) * (stop - 1)).astype(int)) % stop
    sites = rng.random((pairs, length))
    sites[t >= stop[:, None]] = 2
    sites[i, j] = sites[i, k] = 3
    active = sites.argsort(1).argsort(1) < (count - (m - 1))[:, None]
    active |= (t > stop[:, None]) & (rng.random(sites.shape) >= density)
    active[i, stop + 1 + rng.integers(length - stop - 1)] = True
    a = np.where(active, rng.integers(1, m, sites.shape), 0)
    a[i, stop] = m
    a[i, j] = 1
    a[i, k] = 0 if task == "A" else 2
    # Training offsets bracket each held-out magnitude, including near misses.
    train = cell == "train"
    inside = [0.005, 0.035, 0.065, 0.078] if train else [0.02, 0.05, 0.072]
    outside = [0.083, 0.097, 0.115, 0.124] if train else [0.089, 0.106, 0.12]
    sign = rng.choice([-1, 1], sites.shape)
    off = rng.choice(outside, sites.shape)
    wide = rng.choice([0.16, 0.19, 0.22, 0.24] if train else [0.175, 0.205, 0.23], sites.shape)
    outward = (a == 0) & (rng.random(sites.shape) < 0.5)
    idle = np.where(
        outward,
        np.where(sign < 0, 0.25 - wide, 0.75 + wide),
        rng.choice(centers, sites.shape) + off * sign,
    )
    phase = np.where(a == 0, idle, centers[a - 1] + sign * rng.choice(inside, sites.shape))
    # Swap phases within the same cycles in A, full intervals in B.
    gap = rng.integers(2, 5, sites.shape)
    swapped = phase.copy()
    swapped[i, j], swapped[i, k] = phase[i, k], phase[i, j]
    if task == "B":
        other = gap.copy()
        other[i, j], other[i, k] = gap[i, k], gap[i, j]
    else:
        other = gap
    order = rng.integers(2, size=pairs)

    def pair(x, y):
        return np.stack((x, y), 1)[i[:, None], order[:, None] ^ np.arange(2)].reshape(-1, length)

    phase = pair(phase, swapped)
    gap = pair(gap, other) + (5 if far else 0)
    origin = np.repeat(rng.random(pairs) if task == "B" else np.zeros(pairs), 2)[:, None]
    elapsed = gap.cumsum(1) + phase if task == "A" else (gap + phase).cumsum(1)
    time = np.column_stack((origin, origin + elapsed))
    clean = classify(task, time)
    ops = rng.integers(6, size=sites.shape)
    for _ in range(64):
        payload = ops.repeat(2, 0)
        answer = product(law, task, clean, payload)
        same = answer[::2] == answer[1::2]
        if not same.any():
            break
        if task == "B":
            raise AssertionError("commuting twin")
        ops[same] = rng.integers(6, size=(same.sum(), length))
    else:
        raise RuntimeError("no distinguishable twin")
    time[:, 1:] += np.repeat(rng.normal(0, sigma, size=sites.shape), 2, 0)
    if np.any(np.diff(time, axis=1) <= 0):
        raise ValueError("nonmonotone")
    choices = (
        tokens[payload][..., None]
        if task == "A"
        else np.broadcast_to(tokens[[0, 2]], (*payload.shape, 2)).copy()
    )
    return Panel(
        time, tokens[payload], choices, clean, classify(task, time), stop.repeat(2), labels[answer]
    )
