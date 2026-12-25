"""M6 supplied-read diagnostic. Never exposes answer, depth or LCA markers."""

import numpy as np

from data.m6 import Batch

N = 32
SEP = N


def walk(parent, node):
    path = []
    while node != -1:
        if node in path or node < 0 or node >= N:
            raise ValueError("invalid tree")
        path.append(node)
        node = int(parent[node])
    return path


def twin(seed, depth, fanout):
    # The topology RNG cannot affect the identities or query skeleton.
    rng = np.random.default_rng(seed)
    topology = np.random.default_rng([*seed, 99, fanout])
    keys = rng.permutation(N)
    low = int(rng.integers(depth - 1))
    high = int(rng.integers(low + 1, depth))
    candidate = int(rng.integers(low + 1, high + 1))
    parents = [-1]
    levels = [0]

    def child(p):
        levels.append(levels[p] + 1)
        parents.append(p)
        return len(parents) - 1

    left = [0]
    for _ in range(depth):
        left.append(child(left[-1]))
    right = left[: low + 1]
    while len(right) <= depth:
        right.append(child(right[-1]))
    spare = child(right[high])
    # Reserve the requested maximum fanout at the root, then fill other
    # parent slots uniformly at random. All 32 records have unique keys.
    while parents.count(0) < fanout:
        child(0)
    while len(parents) < N:
        available = [
            i for i, d in enumerate(levels) if d < max(5, depth) and parents.count(i) < fanout
        ]
        if not available:
            raise ValueError("depth/fanout impossible at N=32")
        child(available[topology.integers(len(available))])
    p = np.full(N, -1, dtype=int)
    p[keys[1:]] = keys[parents[1:]]
    q = p.copy()
    i, j = keys[left[high + 1]], keys[spare]
    q[i], q[j] = p[j], p[i]
    order = int(rng.integers(2))
    return (
        (p, q)[:: 1 - 2 * order],
        int(keys[left[-1]]),
        int(keys[right[-1]]),
        int(keys[right[candidate]]),
    )


def read_pair(seed, depth, fanout, task):
    parents, x, y, candidate = twin(seed, depth, fanout)
    rows = []
    for parent in parents:
        a, b = walk(parent, x), walk(parent, y)
        if task == "lca":
            answer = next(node for node in a if node in b)
            rows.append((a + [SEP] + b, answer))
        elif task == "ancestor":
            rows.append(([candidate, SEP] + a, int(candidate in a)))
        else:
            raise ValueError(task)
    if rows[0][1] == rows[1][1]:
        raise ValueError("identical twins")
    return rows


def trees(task, seed, smoke):
    # Depth denotes query endpoints. Decoys may reach depth 5 even for shallow queries.
    def draw(split, i, depth, fanout, count):
        rows = [
            row for j in range(count) for row in read_pair([seed, split, i, j], depth, fanout, task)
        ]
        x, y = zip(*rows, strict=True)
        return Batch(np.array(x, dtype=np.uint8), np.array(y))

    train = [
        draw(40, i, 2 + i % 3, 2 + i % 2, 8 if smoke else 96) for i in range(6 if smoke else 1250)
    ]
    cases = {}
    for d in (2, 3, 4, 5, 6, 8):
        for f in (2, 3, 4, 5):
            cases[f"d{d}b{f}"] = draw(41, d, d, f, 12 if smoke else 1024)
    return train, cases
