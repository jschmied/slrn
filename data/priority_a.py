"""Private finite-group interpreter and opaque streams for Priority A."""

from dataclasses import dataclass

import numpy as np

from data.dihedral import alphabet, multiply
from slrn.m7 import GEN, MUL, P

LAWS = ("D4", "S3", "S5")
CONDITIONS = ("clean", "sparse", "corrupt")
LENGTHS = (32, 64, 128, 256, 512, 1024, 2048)
FILL = (0, 50, 90)


@dataclass
class World:
    action: np.ndarray
    labels: np.ndarray
    symbols: np.ndarray
    orbit: np.ndarray
    operators: np.ndarray
    swaps: np.ndarray
    inv: np.ndarray


def world(law, seed):
    rng = np.random.default_rng(seed)
    if law == "S5":
        mult, letters, perms = MUL, GEN, P
    elif law in ("D4", "S3"):
        d = 4 if law == "D4" else 3
        ids = np.arange(2 * d)
        mult = multiply(ids[:, None], ids[None, :], d)
        letters = alphabet(d)[0]
        perms = np.array([((i // 2) + (-1) ** (i % 2) * np.arange(d)) % d for i in ids])
    else:
        raise ValueError(law)
    count, d = perms.shape
    ops = np.r_[0, rng.permutation(letters[letters != 0])]
    action = mult[ops]
    swaps = np.argwhere(action[:, ops] != action[:, ops].T)
    inv = (action[:, ops] == 0).argmax(1)
    q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    matrices = q @ np.eye(d)[perms].transpose(0, 2, 1) @ q.T
    start = np.array([1.0, -2.0, 4.0, 3.0, -5.0])[:d]
    orbit = matrices @ (start / np.linalg.norm(start))
    if np.linalg.matrix_rank(orbit) != d or len(np.unique(orbit.round(9), axis=0)) != count:
        raise ValueError("orbit")
    np.testing.assert_allclose(
        matrices[ops, None] @ matrices[None, :], matrices[action], atol=1e-12
    )
    return World(
        action, rng.permutation(count), rng.permutation(count), orbit, matrices[ops], swaps, inv
    )


def interpret(w, x):
    states = np.zeros(len(x), dtype=int)
    for token in x.T:
        states = w.action[token, states]
    return w.labels[states]


def triples(w, seed, condition):
    """Same sampled pairs for continuous and anonymous inputs. Identity is public."""
    if condition not in CONDITIONS:
        raise ValueError(condition)
    rng = np.random.default_rng(seed)
    k, n = w.action.shape
    count = n // 2 if condition == "sparse" else n
    before = np.stack([rng.permutation(n)[:count] for _ in range(k - 1)])
    after = w.action[np.arange(1, k)[:, None], before].copy()
    if condition == "corrupt":
        # One observation per source, with roughly 25% wrong successors per operator.
        bad = max(1, round(n / 4))
        after[:, :bad] = (after[:, :bad] + rng.integers(1, n, size=(k - 1, bad))) % n
        shuffle = rng.random(before.shape).argsort(1)
        before = np.take_along_axis(before, shuffle, axis=1)
        after = np.take_along_axis(after, shuffle, axis=1)
    return (w.orbit[before], w.orbit[after]), (w.symbols[before], w.symbols[after])


def training(w, seed, cycles):
    """Balanced reachable endpoints via the finite-state backward sampler."""
    rng = np.random.default_rng(seed)
    _k, n = w.action.shape
    prev = w.action.argsort(1).T
    dist = [np.eye(n)[0]]
    for _ in range(24):
        dist.append(dist[-1][prev].mean(1))

    def batch(length, count):
        y = rng.permutation(np.resize(rng.permutation(np.flatnonzero(dist[length] > 0)), count))
        state = y.copy()
        x = np.empty((count, length), dtype=int)
        for i in reversed(range(length)):
            c = dist[i][prev[state]].cumsum(1)
            letter = (c <= rng.random(count)[:, None] * c[:, [-1]]).sum(1)
            x[:, i] = letter
            state = prev[state, letter]
        np.testing.assert_array_equal(interpret(w, x), w.labels[y])
        return x, w.labels[y]

    schedule = [1, 2, 4, 8] * cycles + [12, 16, 24] * cycles
    return [batch(i, 120) for i in schedule], batch(16, 8 * n)


def panels(w, seed, smoke=False):
    """Pair A/B by one adjacent noncommuting swap. Preserve repeat/inverse context."""
    rng = np.random.default_rng(seed)
    for n in (32, 64) if smoke else LENGTHS:
        for filler in FILL:
            active = n - round(n * filler / 100)
            count = 12 if smoke else 120
            x = rng.integers(1, len(w.action), size=(count, active))
            # Randomly position the adjacent twin; reserve a disjoint two-op context.
            site = rng.integers(active - 1, size=count)
            typ = np.arange(count) % 3
            if active < 4:
                typ[:] = 0
            else:
                site[(site == 1) & (active == 4)] = 0
                context = np.where(site >= 2, 0, active - 2)
                for i in np.flatnonzero(typ):
                    j = context[i]
                    x[i, j + 1] = x[i, j] if typ[i] == 1 else w.inv[x[i, j]]
            pair = w.swaps[rng.integers(len(w.swaps), size=count)]
            slots = site[:, None] + np.arange(2)
            x[np.arange(count)[:, None], slots] = pair
            y = x.copy()
            y[np.arange(count)[:, None], slots] = pair[:, ::-1]
            raw = np.stack([x, y], 1).reshape(-1, active)
            # Sample real filler locations, keeping the altered two letters adjacent.
            positions = np.sort(rng.random((count, n - 1)).argsort(1)[:, : active - 1], axis=1)
            pos = np.arange(active)[None, :]
            where = np.take_along_axis(positions, pos - (pos > site[:, None]), axis=1) + (
                pos > site[:, None]
            )
            full = np.zeros((2 * count, n), dtype=int)
            full[np.arange(len(full))[:, None], where.repeat(2, axis=0)] = raw
            labels = interpret(w, full)
            if np.any(labels[::2] == labels[1::2]):
                raise ValueError("commuting twin")
            yield f"{n}-{filler}", full, labels, typ
