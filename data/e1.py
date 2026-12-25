"""E1a record machine. The indexed checker never supplies features to the model."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .dihedral import ORDERS, multiply

WIDTH = 48
SPLITS = ("ordinary", "pattern", "cycle", "fork")


@dataclass(frozen=True)
class Batch:
    ids: np.ndarray
    fields: np.ndarray  # op, left row, right row, halt
    start: np.ndarray
    route: np.ndarray  # padding -1
    lengths: np.ndarray
    answer: np.ndarray


@lru_cache
def dictionary():
    # Fixed disjoint identity pools across all seeds and laws.
    x = np.random.default_rng(103801).standard_normal((1024, WIDTH))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32)


def public(batch):
    """Three key vectors, op one-hot, halt bit. Only the start vector is queried."""
    keys = dictionary()[batch.ids]
    row = np.arange(len(keys))
    op, left, right, halt = batch.fields.transpose(2, 0, 1)
    records = np.concatenate(
        (
            keys,
            keys[row[:, None], left],
            keys[row[:, None], right],
            np.eye(8, dtype=np.float32)[op],
            halt[..., None].astype(np.float32),
        ),
        -1,
    )
    return records, keys[row, batch.start]


@lru_cache
def permutation_table(n):
    # Independent action on polygon vertices, composed as permutations.
    vertex = np.arange(n)
    actions = [(r + sign * vertex) % n for r in range(n) for sign in (1, -1)]
    index = {tuple(p): i for i, p in enumerate(actions)}
    return np.array([[index[tuple(a[b])] for b in actions] for a in actions])


def cap(k):
    # Split-wide public bound, including one revisit and one spare step.
    return k + 2


def interpret(fields, start, law):
    """Indexed CPU oracle. Execute the terminal op before checking HALT."""
    b, k, _ = fields.shape
    table = permutation_table(ORDERS[law])
    op, left, right, halt = fields.transpose(2, 0, 1)
    if (
        fields.min() < 0
        or op.max() >= len(table)
        or max(left.max(), right.max()) >= k
        or halt.max() > 1
        or (left == right).any()
        or start.min() < 0
        or start.max() >= k
    ):
        raise ValueError("invalid graph")
    trace = np.full((b, cap(k)), -1, dtype=np.int64)
    g = np.zeros(b, dtype=np.int64)
    lengths = np.zeros_like(g)
    pc = start.copy()
    for t in range(cap(k)):
        rows = np.flatnonzero(lengths == 0)
        if not len(rows):
            break
        trace[rows, t] = pc[rows]
        code, a, c, stop = fields[rows, pc[rows]].T
        g[rows] = table[code, g[rows]]
        pc[rows] = np.where(g[rows] % 2, c, a)
        lengths[rows[stop == 1]] = t + 1
    if not lengths.all():
        raise ValueError("did not halt by cap")
    return trace, lengths, g


def generate(seed, law, size, k, length=None, split="ordinary", novel=False):
    """Plant an executed path in shuffled rows. Distractors need not form a DAG."""
    n = ORDERS[law]
    if split not in SPLITS or not 8 <= k <= 64 or size < 1:
        raise ValueError("split or shape")
    paired = split == "fork"
    if paired and (size % 2 or length != 3):
        raise ValueError("fork requires pairs at length 3")
    if length is None and split != "ordinary":
        raise ValueError("specify length")
    minimum = {"ordinary": 1, "cycle": 4, "pattern": 5, "fork": 3}[split]
    if length is not None and not minimum <= length <= k + (split == "cycle"):
        raise ValueError("length")
    rng = np.random.default_rng(seed)
    b = size // 2 if paired else size
    i = np.arange(b)
    ids = np.stack([rng.choice(512, k, replace=False) for _ in i])
    if novel:
        ids += 512
    lengths = rng.integers(1, 9, b) if length is None else np.full(b, length)
    path = rng.permuted(np.broadcast_to(np.arange(k), (b, k)), axis=1)
    path = np.pad(path, ((0, 0), (0, 2)), constant_values=-1)
    if split == "cycle":
        path[:, 3 : k + 1] = path[:, 2:k].copy()
        path[:, 2] = path[:, 0]  # 0 -> 1 -> 0; second visit must take opposite edge
    fields = rng.integers(2 * n, size=(b, k, 4))
    fields[:, :, 1] = rng.integers(k, size=(b, k))
    fields[:, :, 2] = (fields[:, :, 1] + rng.integers(1, k, size=(b, k))) % k
    fields[:, :, 3] = rng.random((b, k)) < 0.2
    # Hold out the branch prefix 0101. Each ordinary training label remains
    # uniform because the terminal op is independent of branch constraints.
    if split == "cycle":
        first, second = path[:, 0], path[:, 1]
        fields[i, second, 0] = 2 * rng.integers(n, size=b) + 1 - fields[i, first, 0] % 2
    elif split == "pattern":
        for t, bit in enumerate((0, 1, 1, 1)):
            fields[i, path[:, t], 0] = 2 * rng.integers(n, size=b) + bit
    elif split == "ordinary":
        bits = np.bitwise_xor.accumulate(fields[i[:, None], path[:, :4], 0] % 2, axis=1)
        reject = ((bits == (0, 1, 0, 1)).all(1)) & (lengths >= 5)
        fields[i[reject], path[reject, 3], 0] ^= 1

    g = np.zeros(b, dtype=np.int64)
    for t in range(int(lengths.max())):
        r = i[lengths > t]
        slot = path[r, t]
        g[r] = multiply(fields[r, slot, 0], g[r], n)
        fields[r, slot, 3] = lengths[r] == t + 1
        if t + 1 == lengths.max():
            break
        r = i[lengths > t + 1]
        slot, dest = path[r, t], path[r, t + 1]
        edge = 1 + g[r] % 2
        fields[r, slot, edge] = dest
        if split != "cycle" or t != 2:
            fields[r, slot, 3 - edge] = (dest + rng.integers(1, k, size=len(r))) % k

    if paired:
        # Change only the branch record's successor order. Both alternative
        # terminal rows have HALT set and distinct operations.
        fork, end, alt = path[:, 1], path[:, 2], path[:, 3]
        branch = (fields[i, path[:, 0], 0] ^ fields[i, fork, 0]) % 2
        fields[i, fork, 2 - branch] = alt
        fields[i, alt, 3] = 1
        fields[i, alt, 0] = (fields[i, end, 0] + rng.integers(1, 2 * n, b)) % (2 * n)
        twin = fields.copy()
        twin[i, fork, 1:3] = fields[i, fork, 1:3][:, ::-1]
        before = multiply(fields[i, fork, 0], fields[i, path[:, 0], 0], n)
        g = np.r_[g, multiply(fields[i, alt, 0], before, n)]
        ids, fields = np.vstack((ids, ids)), np.vstack((fields, twin))
        path = np.vstack((path, path))
        path[b:, 2] = alt
        lengths = np.tile(lengths, 2)
    start = path[:, 0].copy()
    path[np.arange(cap(k)) >= lengths[:, None]] = -1
    for actual, expected in zip(interpret(fields, start, law), (path, lengths, g), strict=True):
        if not np.array_equal(actual, expected):
            raise ValueError("oracle disagreement")
    return Batch(ids, fields, start, path, lengths, g)


def panels():
    for novel in (False, True):
        for k in (8, 16, 32, 64):
            for depth in (4, 8, 16, 32, 64):
                if depth <= k:
                    yield k, depth, "ordinary", novel
        yield 16, 17, "cycle", novel
        for split, depth in (("cycle", 8), ("pattern", 8), ("fork", 3)):
            yield 16, depth, split, novel
