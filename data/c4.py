"""C4 event streams. Positions count OPs before each chronologically ordered WRITE."""

import numpy as np

from .dihedral import alphabet, legal_pairs, multiply

LOADS = (1, 2, 4)
WARM = tuple(range(5))
MAIN = (8, 12, 16, 24, 32)
FINAL = (8, 32, 64, 128, 256, 512)
LAWS = ("group", "cyclic")
PUBLIC = ("keys", "values", "at", "ops", "query")
TOKENS, STEPS = alphabet(4)
PAIRS = legal_pairs(4)
VERTICES = np.array(
    [[(a + (-1) ** b * x) % 4 for x in range(4)] for a in range(4) for b in range(2)]
)


def codebook(seed):
    rng = np.random.default_rng(seed)
    return {k: rng.permutation(n) for k, n in (("op", 6), ("value", 8), ("answer", 8))}


def oracles(ops, at, values):
    """Update all live values forwards, then independently compose vertex maps backwards."""
    batch, length = ops.shape
    # Extra binding at time zero tracks the full product even before any writes.
    pos = np.column_stack((np.zeros(batch, dtype=int), at))
    initial = np.column_stack((np.zeros(batch, dtype=int), values))
    g, z = initial.copy(), initial.copy()
    for i, t in enumerate(ops.T):
        live = pos <= i
        g = np.where(live, multiply(TOKENS[t, None], g, 4), g)
        z = np.where(live, (z + STEPS[t, None]) % 8, z)

    # Explicit actions of r, r^-1 and the four reflections on 0,1,2,3.
    maps = np.array(
        [[1, 2, 3, 0], [3, 0, 1, 2], [0, 3, 2, 1], [1, 0, 3, 2], [2, 1, 0, 3], [3, 2, 1, 0]]
    )
    suffix = np.empty((batch, length + 1, 4), dtype=np.int8)
    suffix[:, -1] = np.arange(4)
    for i in reversed(range(length)):
        suffix[:, i] = np.take_along_axis(suffix[:, i + 1], maps[ops[:, i]], axis=1)
    row = np.arange(batch)[:, None]
    result = np.take_along_axis(suffix[row, pos], VERTICES[initial], axis=2)
    sums = np.zeros((batch, length + 1), dtype=int)
    sums[:, :length] = np.cumsum(np.array([2, 6, 1, 3, 5, 7])[ops[:, ::-1]], axis=1)[:, ::-1]
    if not np.array_equal(result, VERTICES[g]) or not np.array_equal(
        z, (initial + sums[row, pos]) % 8
    ):
        raise ValueError("oracle disagreement")
    return g[:, 0], g[:, 1:], z[:, 1:]


def draw(rng, n, length, swaps, targets, warm):
    count = len(targets)
    row = np.arange(count)

    def sample(k, width):
        return rng.permuted(np.broadcast_to(np.arange(k), (count, k)), axis=1)[:, :width].copy()

    keys = sample(24, n)
    values = rng.integers(8, size=(count, n))
    query = np.take_along_axis(keys, sample(n, n), axis=1)
    ops = rng.integers(6, size=(count, length), dtype=np.uint8)
    tail = 128 if length in (256, 512) else 0
    free = length - tail - 2 * swaps
    # Stars and bars on residual OPs, then restore two OPs per selected gap.
    bars = np.sort(sample(free + n, n), axis=1)
    at = bars - np.arange(n)
    if warm:
        at.fill(0)
    for i in range(swaps):
        at += 2 * (np.arange(n) >= (targets - i)[:, None])
    edges = np.column_stack((np.zeros(count, dtype=int), at, np.full(count, length - tail)))
    sites = np.full((count, 2), -1, dtype=int)
    for i in range(swaps):
        gap = targets - i
        site = rng.integers(edges[row, gap], edges[row, gap + 1] - 1)
        sites[:, i] = site
        ops[row, site], ops[row, site + 1] = PAIRS[rng.integers(len(PAIRS), size=count)].T
    data = {
        "keys": keys,
        "values": values,
        "at": at,
        "query": query,
        "ops": ops,
        "target": targets,
        "sites": sites,
    }
    if swaps:
        twin = ops.copy()
        for site in sites[:, :swaps].T:
            twin[row, site], twin[row, site + 1] = ops[row, site + 1], ops[row, site]
        flip = rng.integers(2, size=count).astype(bool)
        ops[flip], twin[flip] = twin[flip], ops[flip]
        data = {k: np.concatenate((v, twin if k == "ops" else v)) for k, v in data.items()}
    return data


def panel(rng, book, seen, n, length, count, swaps=0, *, warm=False, exhaustive=False):
    """Balance the planted target before rejection. Discard both halves on collision."""
    width = max(1, n - 1) if swaps == 1 else n
    targets = (
        rng.permutation(width)[rng.permutation(np.arange(count) % width)] + 1
        if swaps
        else np.zeros(count, dtype=int)
    )
    data = draw(rng, n, length, swaps, targets, warm)
    if exhaustive:
        if (n, length, count, swaps) != (1, 0, 192, 0):
            raise ValueError("lookup enumeration")
        data["keys"][:, 0] = data["query"][:, 0] = np.arange(192) // 8
        data["values"][:, 0] = np.arange(192) % 8
    elif not warm:
        pending = np.arange(count)
        for _ in range(50):
            reject = []
            for i in pending:
                indices = (i, i + count) if swaps else (i,)
                signatures = [
                    (n, length, *(data[k][j].tobytes() for k in ("keys", "values", "at", "ops")))
                    for j in indices
                ]
                if len(set(signatures)) != len(indices) or any(x in seen for x in signatures):
                    reject.append(i)
                else:
                    seen.update(signatures)
            if not reject:
                break
            pending = np.asarray(reject)
            replacement = draw(rng, n, length, swaps, targets[pending], False)
            slots = np.r_[pending, pending + count] if swaps else pending
            for k, v in replacement.items():
                data[k][slots] = v
        else:
            raise ValueError("duplicate exhaustion")

    p, g, z = oracles(data["ops"], data["at"], data["values"])
    if swaps:
        positions = np.arange(1, n + 1)
        changed = positions <= targets[:, None] if swaps == 1 else positions == targets[:, None]
        if (
            not np.array_equal(g[:count] ^ g[count:], 4 * changed)
            or not np.array_equal(z[:count], z[count:])
            or not np.all((p[:count] ^ p[count:]) == (4 if swaps == 1 else 0))
        ):
            raise ValueError("swap invariant")
    slots = (data["query"][:, :, None] == data["keys"][:, None, :]).argmax(-1)
    for law, labels in zip(LAWS, (g, z), strict=True):
        data[law] = book["answer"][np.take_along_axis(labels, slots, axis=1)]
    data["ops"] = book["op"][data["ops"]].astype(np.uint8)
    data["values"] = book["value"][data["values"]]
    return data


def streams(plan):
    seed, size = plan["seed"], plan["batch"]
    book, seen = codebook(seed), set()
    rng = np.random.default_rng(seed + 2)
    train = [
        panel(rng, book, seen, 1, l, size, warm=True) for _ in range(plan["warm"]) for l in WARM
    ]
    grid = [(n, l) for n in LOADS for l in MAIN]
    for _ in range(plan["main"]):
        for slot in rng.permutation(len(grid)):
            n, l = grid[slot]
            parts = [
                panel(rng, book, seen, n, l, size // divisor, i)
                for i, divisor in enumerate((3, 6, 6))
            ]
            order = rng.permutation(size)
            train.append({k: np.concatenate([a[k] for a in parts])[order] for k in parts[0]})

    diag, final = {}, {}
    if plan["mode"] != "probe":
        rng = np.random.default_rng(seed + 3)
        for n in LOADS:
            for l in (8, 32):
                diag[f"{n}-{l}-0"] = panel(rng, book, seen, n, l, plan["diag"])
        diag["4-0-0"] = panel(rng, book, seen, 4, 0, plan["diag"])
    rng = np.random.default_rng(seed + 4)
    for n in LOADS:
        for l in (0, *FINAL):
            for swaps in range(1 if not l or plan["mode"] == "probe" else 3):
                singleton = n == 1 and not l
                final[f"{n}-{l}-{swaps}"] = panel(
                    rng,
                    book,
                    seen,
                    n,
                    l,
                    192 if singleton else plan["count"],
                    swaps,
                    exhaustive=singleton,
                )
    return book, train, diag, final
