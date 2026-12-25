"""E1a-3. Equal HALT bits for both children of every reachable branch."""

import numpy as np

from .dihedral import ORDERS, multiply
from .e1 import Batch, cap, generate, interpret


def checked(ids, fields, start, lengths, law):
    """Compare arithmetic execution with the independent permutation interpreter."""
    n = ORDERS[law]
    b, k = ids.shape
    route = np.full((b, cap(k)), -1, dtype=np.int64)
    g = np.zeros(b, dtype=np.int64)
    current = start.copy()
    for t in range(int(lengths.max())):
        i = np.flatnonzero(lengths > t)
        route[i, t] = current[i]
        op, left, right, halt = fields[i, current[i]].T
        if not np.array_equal(halt, lengths[i] == t + 1):
            raise ValueError("unexpected HALT")
        if ((halt == 0) & (fields[i, left, 3] != fields[i, right, 3])).any():
            raise ValueError("branch leaks through HALT")
        g[i] = multiply(op, g[i], n)
        current[i] = np.where(g[i] % 2, right, left)
    for expected, actual in zip((route, lengths, g), interpret(fields, start, law), strict=True):
        if not np.array_equal(expected, actual):
            raise ValueError("interpreter disagreement")
    return Batch(ids, fields, start, route, lengths, g)


def graphs(seed, law, k, depths, novel=False):
    """Generate a root and two exchangeable rows per later layer before execution."""
    rng = np.random.default_rng(seed)
    lengths = np.asarray(depths, dtype=np.int64)
    b = len(lengths)
    if not b or lengths.min() < 1 or 2 * lengths.max() - 1 > k or not 8 <= k <= 64:
        raise ValueError("insufficient records for paired layers")
    ids = np.stack([rng.choice(512, k, replace=False) for _ in range(b)])
    if novel:
        ids += 512
    slots = rng.permuted(np.broadcast_to(np.arange(k), (b, k)), axis=1)
    f = np.empty((b, k, 4), dtype=np.int64)
    f[:, :, 0] = rng.integers(2 * ORDERS[law], size=(b, k))
    f[:, :, 1] = rng.integers(k, size=(b, k))
    f[:, :, 2] = (f[:, :, 1] + rng.integers(1, k, size=(b, k))) % k
    f[:, :, 3] = rng.random((b, k)) < 0.2
    start = slots[:, 0]
    f[np.arange(b), start, 3] = lengths == 1
    for level in range(1, int(lengths.max())):
        i = np.flatnonzero(lengths > level)
        child = slots[i, 2 * level - 1 : 2 * level + 1]
        f[i[:, None], child, 3] = (lengths[i] == level + 1)[:, None]
        parents = slots[i, max(0, 2 * level - 3) : 2 * level - 1]
        for parent in parents.T:
            flip = rng.integers(2, size=len(i)).astype(bool)
            f[i, parent, 1:3] = np.where(flip[:, None], child[:, ::-1], child)
    return checked(ids, f, start, lengths, law)


def twins(seed, law, k, depth, novel=False):
    """Pair rows j and j+C² with one occurrence of each prefix in each half."""
    if depth not in (2, 3):
        raise ValueError("fork depth")
    n = ORDERS[law]
    c = 2 * n
    b = c * c
    rng = np.random.default_rng(seed)
    base = graphs(rng, law, k, np.full(b, depth), novel)
    f = base.fields.copy()
    i = np.arange(b)
    root = base.start
    first, second = divmod(rng.permutation(b), c)
    f[i, root, 0] = first
    child = f[i, root, 1 + first % 2]
    f[i, child, 0] = second
    if depth == 2:
        # A nonzero cyclic shift per root op preserves full ordered-pair coverage.
        other = f[i, root, 2 - first % 2]
        f[i, other, 0] = (second + rng.integers(1, c, size=c)[first]) % c
    else:
        # Reverse the incoming parity, leaving the entire middle record fixed.
        past = multiply(second, first, n)
        revised = multiply(second, first ^ 1, n)
        a = f[i, child, 1 + past % 2]
        z = f[i, child, 2 - past % 2]
        last = f[i, a, 0]
        options = np.arange(c)[None, :]
        allowed = (options != last[:, None]) & (
            multiply(options, revised[:, None], n) != multiply(last, past, n)[:, None]
        )
        f[i, z, 0] = np.where(allowed, rng.random((b, c)), -1).argmax(1)
    twin = f.copy()
    twin[i, root, 1:3] = f[i, root, 1:3][:, ::-1]
    if depth == 3:
        twin[i, root, 0] ^= 1
    result = checked(
        np.tile(base.ids, (2, 1)),
        np.vstack((f, twin)),
        np.tile(root, 2),
        np.full(2 * b, depth),
        law,
    )
    if (result.answer[:b] == result.answer[b:]).any():
        raise ValueError("twins must disagree")
    return result


def shortcuts(batch, law):
    """Start-only, left child and HALT child. Latter two stop after at most two ops."""
    i = np.arange(len(batch.start))
    op, left, right, halt = batch.fields[i, batch.start].T
    children = batch.fields[i[:, None], np.stack((left, right), axis=1)]
    product = multiply(children[:, :, 0], op[:, None], ORDERS[law])
    prediction = np.where(halt[:, None], op[:, None], product)
    ok = prediction == batch.answer[:, None]
    flags = children[:, :, 3]
    tie = flags[:, 0] == flags[:, 1]
    pick = np.where(tie, ok.mean(1), ok[i, flags.argmax(1)])
    return {"first_op": op == batch.answer, "succ0": ok[:, 0], "halt_child": pick}


def training(seed, law, i, k, size, stage):
    rng = np.random.default_rng([seed, 30, i, k])
    if stage is None:  # exactly half of each floor batch at each depth
        if size % 2:
            raise ValueError("even floor batch")
        depths = np.repeat([1, 2], size // 2)
    elif stage == 0:  # fixed stream, equally many of each depth
        if size % 8:
            raise ValueError("fixed batch multiple of eight")
        depths = np.repeat(np.arange(1, 9), size // 8)
    elif stage == 1:
        depths = np.ones(size, dtype=int)
    elif 2 <= stage <= 8:
        depths = np.r_[np.full(size // 2, stage), rng.integers(1, stage, size=size - size // 2)]
    else:
        raise ValueError("invalid stage")
    return graphs(rng, law, k, rng.permutation(depths))


def legacy(seed, law, spec):
    k, depth, kind, novel = spec
    return generate(
        [seed, 2, k, depth, ("ordinary", "cycle", "pattern", "fork").index(kind)],
        law,
        96,
        k,
        depth,
        kind,
        novel,
    )
