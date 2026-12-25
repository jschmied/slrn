"""Private roles and twin structure stay out of the public instruction stream."""

from itertools import combinations

import numpy as np

from .c4 import FINAL, MAIN, PAIRS, STEPS, TOKENS, VERTICES, WARM, codebook
from .dihedral import multiply

PUBLIC = ("keys", "values", "targets", "ops", "query")
LOADS = (1, 3)
KINDS = ("ordinary", "order-idle", "order-mixed", "cross-idle", "cross-mixed")
MAPS = np.array(
    [[1, 2, 3, 0], [3, 0, 1, 2], [0, 3, 2, 1], [1, 0, 3, 2], [2, 1, 0, 3], [3, 2, 1, 0]]
)


def pools(seed):
    triples = np.array(list(combinations(range(24), 3)))
    np.random.default_rng(seed + 6).shuffle(triples)
    return np.split(triples, [1536, 1768])


def kinds(n, length):
    if not length:
        return ("ordinary",)
    return ("ordinary", "order") if n == 1 else KINDS


def oracles(keys, values, targets, ops):
    """Integer forward actions vs reverse compositions of explicit vertex permutations."""
    if (
        not (targets[:, :, None] == keys[:, None, :]).sum(2).all()
        or (np.diff(np.sort(keys), axis=1) == 0).any()
    ):
        raise ValueError("invalid key")
    g, z = values.copy(), values.copy()
    product = np.zeros(len(keys), dtype=int)
    for k, t in zip(targets.T, ops.T, strict=True):
        hit = keys == k[:, None]
        token = TOKENS[t]
        product = multiply(token, product, 4)
        g = np.where(hit, multiply(token[:, None], g, 4), g)
        z = np.where(hit, (z + STEPS[t, None]) % 8, z)
    # Include the full key-blind product as an extra column.
    perm = np.broadcast_to(np.arange(4), (len(keys), keys.shape[1] + 1, 4)).copy()
    for k, t in zip(targets.T[::-1], ops.T[::-1], strict=True):
        hit = np.column_stack((np.ones(len(keys), bool), keys == k[:, None]))
        perm = np.where(hit[..., None], np.take_along_axis(perm, MAPS[t, None, :], axis=2), perm)
    v = np.take_along_axis(perm[:, 1:], VERTICES[values], axis=2)
    steps = np.array([2, 6, 1, 3, 5, 7])[ops]
    sums = ((targets[:, :, None] == keys[:, None, :]) * steps[:, :, None]).sum(1)
    if not (
        np.array_equal(v, VERTICES[g])
        and np.array_equal(perm[:, 0], VERTICES[product])
        and np.array_equal((values + sums) % 8, z)
    ):
        raise ValueError("oracle disagreement")
    return product, g, z


def draw(rng, pool, n, length, count, kind, final):
    if kind not in kinds(n, length) or (kind.endswith("mixed") and length < 3):
        raise ValueError("panel type")

    def shuffled(a):
        return rng.permuted(a, axis=1)

    roles = (
        rng.integers(24, size=(count, 1))
        if n == 1
        else shuffled(pool[rng.integers(len(pool), size=count)])
    )
    keys, query = shuffled(roles), shuffled(roles)
    values = rng.integers(8, size=(count, n))
    ops = rng.integers(6, size=(count, length), dtype=np.uint8)
    routes = rng.integers(2 if kind.endswith("idle") else n, size=(count, length))
    site = np.full(count, -1)
    if kind != "ordinary":
        tail = 128 if length in (256, 512) else 0
        site = rng.integers(length - 1 - tail, size=count)
        rows = np.arange(count)[:, None]
        block = site[:, None] + np.arange(2)
        tokens = (
            np.array([0, 2]) if final and n == 3 else PAIRS[rng.integers(len(PAIRS), size=count)]
        )
        ops[rows, block] = tokens
        cross = kind.startswith("cross")
        routes[rows, block] = [0, int(cross)]
        if kind.endswith("mixed"):
            while (missing := ~(routes == 2).any(1)).any():
                routes[missing] = rng.integers(3, size=(int(missing.sum()), length))
                routes[rows, block] = [0, int(cross)]
        swap = routes if cross else ops
        twin = swap.copy()
        twin[rows, block] = swap[rows, block[:, ::-1]]
        flip = rng.integers(2, size=count).astype(bool)
        swap[flip], twin[flip] = twin[flip], swap[flip]
        ops = np.concatenate((ops, ops if cross else twin))
        routes = np.concatenate((routes, twin if cross else routes))
        keys, values, query, roles, site = [
            np.concatenate((a, a)) for a in (keys, values, query, roles, site)
        ]
    return {
        "keys": keys,
        "values": values,
        "query": query,
        "roles": roles,
        "site": site,
        "targets": np.take_along_axis(roles, routes, 1),
        "ops": ops,
    }


def invariant(d, kind, p, g, z):
    n = len(p) // 2
    cross = kind.startswith("cross")

    def same(a):
        return np.array_equal(a[:n], a[n:])

    roles = d["roles"][:n]
    keys = d["keys"][:n]
    site = d["site"][:n]
    expected = keys == roles[:, 0:1]
    if cross:
        expected |= keys == roles[:, 1:2]
    targets, ops = d["targets"], d["ops"]
    x, y = (targets, ops) if cross else (ops, targets)
    reversed_block = x[:n].copy()
    rows = np.arange(n)[:, None]
    slots = site[:, None] + np.arange(2)
    reversed_block[rows, slots] = x[rows, slots[:, ::-1]]
    if not (
        all(same(d[k]) for k in ("keys", "roles", "values", "query", "site"))
        and same(y)
        and np.array_equal(reversed_block, x[n:])
        and np.array_equal(g[:n] != g[n:], expected)
        and np.array_equal(z[:n] != z[n:], expected & cross)
        and np.all((p[:n] ^ p[n:]) == (0 if cross else 4))
        and (cross or np.array_equal(g[:n] ^ g[n:], 4 * expected))
    ):
        raise ValueError("twin invariant")
    if roles.shape[1] == 3 and not np.all(
        (targets[:n] == roles[:, 2:3]).any(1) == kind.endswith("mixed")
    ):
        raise ValueError("background")


def signatures(d):
    # Sort complete bindings. QUERY order, orientation and role names are private.
    binding = d["keys"] * 8 + d["values"]
    event = d["targets"] * 6 + d["ops"]
    return np.column_stack((np.sort(binding, axis=1), event)).astype(np.uint8)


def panel(rng, book, seen, pool, n, length, count, kind="ordinary", *, final=False, warm=False):
    def generate(m):
        return draw(rng, pool, n, length, m, kind, final)

    d = generate(count)
    if n == 1 and not length and final:
        if count != 192:
            raise ValueError("singleton lookup support")
        d["keys"][:, 0] = d["roles"][:, 0] = d["query"][:, 0] = np.arange(192) // 8
        d["values"][:, 0] = np.arange(192) % 8
    elif not warm:
        pending = np.arange(count)
        for _ in range(50):
            sig = signatures(d)
            reject = []
            for i in pending:
                indices = (i,) if kind == "ordinary" else (i, i + count)
                codes = {(n, sig[j].tobytes()) for j in indices}
                if len(codes) != len(indices) or not seen.isdisjoint(codes):
                    reject.append(i)
                else:
                    seen.update(codes)
            if not reject:
                break
            pending = np.array(reject)
            ix = pending if kind == "ordinary" else np.r_[pending, pending + count]
            for k, a in generate(len(pending)).items():
                d[k][ix] = a
        else:
            raise ValueError("duplicate exhaustion")
    p, g, z = oracles(*(d[k] for k in PUBLIC[:4]))
    if kind != "ordinary":
        invariant(d, kind, p, g, z)
    ix = (d["keys"][:, None, :] == d["query"][:, :, None]).argmax(-1)
    for law, labels in (("group", g), ("cyclic", z)):
        d[law] = book["answer"][np.take_along_axis(labels, ix, axis=1)]
    for k in ("ops", "values"):
        d[k] = book["op" if k == "ops" else "value"][d[k]].astype(np.uint8)
    return d


def streams(plan):
    seed, size = plan["seed"], plan["batch"]
    book, seen = codebook(seed), set()
    main, diagnostic, test = pools(seed)
    rng = np.random.default_rng(seed + 2)
    train = [
        panel(rng, book, seen, main, 1, l, size, warm=True)
        for _ in range(plan["warm"])
        for l in WARM
    ]
    grid = [(n, l) for n in (1, 3, 3) for l in MAIN]
    for _ in range(plan["main"]):
        for slot in rng.permutation(len(grid)):
            n, l = grid[slot]
            parts = [
                panel(
                    rng,
                    book,
                    seen,
                    main,
                    n,
                    l,
                    size // (3 if n == 1 or kind == "ordinary" else 12),
                    kind,
                )
                for kind in kinds(n, l)
            ]
            order = rng.permutation(size)
            train.append({k: np.concatenate([p[k] for p in parts])[order] for k in parts[0]})
    rng = np.random.default_rng(seed + 3)
    diag = {
        f"{n}-{l}-ordinary": panel(rng, book, seen, diagnostic, n, l, plan["diag"])
        for n, l in [(1, 8), (1, 32), (3, 0), (3, 8), (3, 32)]
    }
    rng = np.random.default_rng(seed + 4)
    final = {}
    for n in LOADS:
        for l in (0, *FINAL):
            for kind in kinds(n, l):
                if plan["mode"] == "probe" and kind != "ordinary":
                    continue
                count = 192 if (n, l) == (1, 0) else plan["count"]
                final[f"{n}-{l}-{kind}"] = panel(
                    rng, book, seen, test, n, l, count, kind, final=True
                )
    return book, train, diag, final
