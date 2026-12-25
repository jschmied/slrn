"""Two disjoint chains. Only triples, query and start ID cross the model boundary."""

import numpy as np

from .dihedral import alphabet, legal_pairs, multiply

PUBLIC = ("triples", "query", "start")
DEPTHS = (0, 1, 2, 3, 4, 7)
ALLOCATION = ((16, 32, 16), (0, 32, 32), (0, 0, 64))
TOKENS = np.r_[alphabet(4)[0], 0]
# Images of square vertices under r^a s^b, with s fixing vertices 0 and 2.
VERTICES = np.array([[(a + sign * x) % 4 for x in range(4)] for a in range(4) for sign in (1, -1)])


def codebook(seed):
    rng = np.random.default_rng(seed)
    return {
        "token": np.r_[rng.permutation(6), 6],
        "start": rng.permutation(8),
        "label": rng.permutation(8),
    }


def check(condition, name):
    if not np.all(condition):
        raise ValueError(name)


def oracle(book, triples, query, start, chains, depth, seen):
    """Follow public links with D4 arithmetic. Cross-check via planted path permutations."""
    row = np.arange(len(query))
    keys, successor, token = triples.transpose(2, 0, 1)
    check(np.sort(keys, axis=1) == np.arange(16), "keys")
    order = keys.argsort(1)
    link = np.take_along_axis(successor, order, 1)
    op = np.take_along_axis(token, order, 1)
    check(np.sort(chains.reshape(len(query), 16), axis=1) == np.arange(16), "chains")
    check(link[row[:, None, None], chains] == chains[:, :, [1, 2, 3, 4, 5, 6, 7, 7]], "link")
    check((op == 6) == (link == np.arange(16)), "stop")
    for bank in np.stack((link, op), axis=-1).astype(np.uint8):
        key = bank.tobytes()
        if key in seen:
            raise ValueError("duplicate bank")
        seen.add(key)
    canonical = np.argsort(book["token"])[op]
    g = np.argsort(book["start"])[start]
    images = VERTICES[g]
    cursor = query
    path = []
    for j in range(9):
        intended = chains[row, 0, np.minimum(7, 7 - depth + j)]
        check(cursor == intended, "path")
        path.append(cursor)
        if j == 8:
            break
        t = canonical[row, cursor]
        check((t == 6) == (j >= depth), "depth")
        g = multiply(TOKENS[t], g, 4)
        vertices = VERTICES[TOKENS[canonical[row, intended]]]
        images = np.take_along_axis(vertices, images, 1)
        cursor = link[row, cursor]
    check(VERTICES[g] == images, "permutation oracle")
    return book["label"][g], np.stack(path, axis=1), op


def panel(rng, book, seen, depth, kind="ordinary"):
    depth = np.asarray(depth)
    n = len(depth)
    row = np.arange(n)

    # By exchangeability the first chain of a uniform permutation is the queried one.
    def perm():
        return rng.permuted(np.broadcast_to(np.arange(16), (n, 16)), axis=1)

    chains = perm().reshape(n, 2, 8)
    q = chains[row, 0, 7 - depth]
    y = book["start"][rng.integers(8, size=n)]
    order = perm()
    token = rng.integers(6, size=(n, 16))
    token[:, [7, 15]] = 6
    if kind != "ordinary":
        if kind == "order" and (depth >= 2).all():
            a, b = 5, 6
            pairs = legal_pairs(4)
            token[:, [a, b]] = pairs[rng.integers(len(pairs), size=n)]
        elif kind == "irrelevant" or (kind == "last" and (depth >= 1).all()):
            a, b = (8, 9) if kind == "irrelevant" else (6, 14)
            token[:, b] = (token[:, a] + rng.integers(1, 6, size=n)) % 6
        else:
            raise ValueError("inapplicable intervention")
        twin = token.copy()
        twin[:, [a, b]] = token[:, [b, a]]
        first = rng.integers(2, size=(n, 1)).astype(bool)
        token = np.concatenate([np.where(first, token, twin), np.where(first, twin, token)])
        chains, q, y, order, depth = [np.concatenate((v, v)) for v in (chains, q, y, order, depth)]
    keys = chains.reshape(-1, 16)
    links = chains[:, :, [1, 2, 3, 4, 5, 6, 7, 7]].reshape(-1, 16)
    triples = np.stack((keys, links, book["token"][token]), axis=-1)
    triples = np.take_along_axis(triples, order[:, :, None], axis=1)
    target, path, op = oracle(book, triples, q, y, chains, depth, seen)
    if kind != "ordinary":
        check(triples[:n, :, :2] == triples[n:, :, :2], "paired links")
        check(np.sort(op[:n], axis=1) == np.sort(op[n:], axis=1), "token counts")
        expected = np.zeros_like(op[:n], dtype=bool)
        expected[row[:, None], keys[:n, [a, b]]] = True
        check((op[:n] != op[n:]) == expected, "swap sites")
        check((target[:n] == target[n:]) == (kind == "irrelevant"), "intervention")
    return {
        k: v.astype(np.uint8)
        for k, v in {
            "triples": triples,
            "query": q,
            "start": y,
            "target": target,
            "path": path,
            "depth": depth,
        }.items()
    }


def streams(plan):
    seed = plan["seed"]
    book = codebook(seed)
    seen = set()
    rng, final, assign = [np.random.default_rng(seed + i) for i in (2, 4, 6)]
    train = []
    for _ in range(plan["batches"]):
        depth = rng.permutation(np.repeat(np.arange(3), 64))
        batch = panel(rng, book, seen, depth)
        k = np.empty(192, dtype=np.uint8)
        for d, counts in enumerate(ALLOCATION):
            k[depth == d] = assign.permutation(np.repeat(np.arange(3), counts))
        batch["k"] = k
        train.append(batch)
    panels = {}
    for d in DEPTHS:
        for kind, minimum in (("ordinary", 0), ("last", 1), ("order", 2), ("irrelevant", 0)):
            if d >= minimum:
                panels[f"{d}-{kind}"] = panel(final, book, seen, np.full(plan["count"], d), kind)
    return book, train, panels
