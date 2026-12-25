"""Exploratory E1a-2 schedules. The curriculum permutes whole examples within K."""

import hashlib

import numpy as np

from data.e1 import Batch, generate, panels

SCHEDULES = ("reference", "curriculum", "anneal", "hold", "long")
KS = (8, 12, 16)
SHORT = 600
LONG = 12000
RAMP = SHORT // 4
COST = 0.001


def ladder():
    yield from panels()
    for novel in (False, True):
        for k in (8, 16, 32, 64):
            for depth in (1, 2):
                yield k, depth, "ordinary", novel


def step_cost(schedule, i):
    return COST * min(i / (RAMP - 1), 1.0) if schedule == "anneal" else COST


def first_op(batch):
    return batch.fields[np.arange(len(batch.start)), batch.start, 0]


def update_hash(h, batch):
    for x in vars(batch).values():
        h.update(x.tobytes())


def permutation(lengths, size, rng):
    """First 30, 30 and 60 global updates introduce depths through 1, 2 and 4."""
    left = rng.permutation(len(lengths))
    parts = []
    for bound, batches in ((1, 10), (2, 10), (4, 20)):
        count = size * batches
        selected = np.flatnonzero(lengths[left] <= bound)[:count]
        if len(selected) != count:
            raise ValueError("insufficient curriculum examples")
        parts.append(left[selected])
        left = np.delete(left, selected)
    order = np.concatenate([*parts, left])
    if not np.array_equal(np.sort(order), np.arange(len(lengths))):
        raise ValueError("curriculum must use every example once")
    return order


class Curriculum:
    def __init__(self, seed, law, size):
        self.banks = {}
        self.order = {}
        self.size = size
        original = hashlib.sha256()
        batches = {k: [] for k in KS}
        for i in range(SHORT):
            k = KS[i % len(KS)]
            b = generate([seed, 0, i], law, size, k)
            update_hash(original, b)
            batches[k].append(b)
        for k, group in batches.items():
            bank = Batch(
                **{
                    name: np.concatenate([getattr(b, name) for b in group])
                    for name in vars(group[0])
                }
            )
            rng = np.random.default_rng([seed, 3, k])
            self.order[str(k)] = permutation(bank.lengths, size, rng).reshape(-1, size)
            self.banks[k] = bank
        self.original_hash = original.hexdigest()

    def batch(self, i):
        k = KS[i % len(KS)]
        index = self.order[str(k)][i // len(KS)]
        return Batch(**{name: x[index] for name, x in vars(self.banks[k]).items()})
