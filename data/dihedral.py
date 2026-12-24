"""Balanced ordered-product and matched cyclic streams for the D4/S3 screen."""

import numpy as np

from data.c3 import LENGTHS, LONG, WARM

ORDERS = {"D4": 4, "S3": 3}
LAWS = ("group", "cyclic")


def alphabet(n):
    if n == 4:
        return np.array([2, 6, 1, 3, 5, 7]), np.array([2, -2, 1, 3, 5, 7])
    if n == 3:
        return np.array([2, 4, 1, 3, 5, 0]), np.array([2, -2, 3, 5, 1, 0])
    raise ValueError("unsupported group")


def multiply(left, right, n):
    a, b = left // 2, left % 2
    return 2 * ((a + (1 - 2 * b) * (right // 2)) % n) + (b ^ (right % 2))


def inverse(g, n):
    return 2 * ((2 * (g % 2) - 1) * (g // 2) % n) + g % 2


def labels(words, n):
    tokens, steps = alphabet(n)
    g = np.zeros(len(words), dtype=np.int64)
    for t in words.T:
        g = multiply(tokens[t], g, n)
    z = steps[words].sum(1) % (2 * n)
    if np.any(g % 2 != z % 2):
        raise ValueError("parity")
    return g, z


def legal_pairs(n):
    tokens, _ = alphabet(n)
    table = multiply(tokens[:, None], tokens[None, :], n)
    return np.argwhere(table != table.T)


def quotas(n, paired, count, cycle=None):
    """Flatten bins as z * width + edge (or rotation for unpaired)."""
    width = 2 if paired and n == 4 else n
    bins = 2 * n * width
    each, extra = divmod(count, bins)
    q = np.full((2 * n, width), each, dtype=int)
    if extra:
        if not (n == 3 and paired and cycle is not None and count == 96):
            raise ValueError("unbalanced quota")
        z = np.arange(6)
        q[z, (z // 2 + cycle) % 3] += 1
    return q.ravel()


def bin_ids(g, z, n, twin=None):
    if twin is None:
        return n * z + g // 2
    if np.any(g == twin) or np.any(g % 2 != twin % 2):
        raise ValueError("commuting swap")
    if n == 4:
        if np.any((g ^ twin) != 4):
            raise ValueError("D4 edge")
        return 2 * z + (g // 2) % 2
    return 3 * z + 3 - g // 2 - twin // 2


def sample(rng, seen, n, length, quota, *, paired=True, early=None):
    buckets = [[] for _ in quota]
    need = int(sum(quota))
    legal = legal_pairs(n)
    for _ in range(200):
        if not need:
            break
        size = max(128, 2 * need)
        x = rng.integers(6, size=(size, length), dtype=np.uint8)
        row = np.arange(size)
        if paired:
            lo = length // 4 - 1 if early is False else 1
            hi = length // 4 - 1 if early is True else length - 2
            j = rng.integers(lo, hi, size=size)
            pair = legal[rng.integers(len(legal), size=size)]
            x[row, j], x[row, j + 1] = pair.T
            y = x.copy()
            y[row, j], y[row, j + 1] = pair[:, ::-1].T
            g2, z2 = labels(y, n)
        g, z = labels(x, n)
        if paired and not np.array_equal(z, z2):
            raise ValueError("cyclic swap")
        ids = bin_ids(g, z, n, g2 if paired else None)
        for i, k in enumerate(ids):
            if len(buckets[k]) >= quota[k]:
                continue
            word = x[i].tobytes()
            if word in seen:
                continue
            if paired:
                alt = y[i].tobytes()
                if alt in seen:
                    continue
                if rng.integers(2):
                    word, alt = alt, word
                seen.add(alt)
                entry = (word, alt, int(j[i]))
            else:
                entry = word
            seen.add(word)
            buckets[k].append(entry)
            need -= 1
    if need:
        raise ValueError("sampler exhausted")
    for bucket in buckets:
        rng.shuffle(bucket)
    return buckets


def draw(rng, buckets, q, length, paired=True):
    rows = [bucket.pop() for bucket, count in zip(buckets, q, strict=True) for _ in range(count)]
    rng.shuffle(rows)

    def array(words):
        return np.frombuffer(b"".join(words), np.uint8).reshape(-1, length)

    if not paired:
        return array(rows)
    a, b, sites = zip(*rows, strict=True)
    return np.stack((array(a), array(b))), np.array(sites)


def encode(x, book, n, balanced=True):
    g, z = labels(x, n)
    if balanced and any(np.ptp(np.bincount(y, minlength=2 * n)) for y in (g, z)):
        raise ValueError("marginal imbalance")
    return {
        "x": book["tokens"][x].astype(np.uint8),
        "group": book["group"][g],
        "cyclic": book["cyclic"][z],
    }


def panel(rng, seen, n, length, count, book):
    strata = (True, False) if length in LONG else (None,)
    blocks = []
    for early in strata:
        q = quotas(n, True, count // len(strata))
        buckets = sample(rng, seen, n, length, q, early=early)
        blocks.append(draw(rng, buckets, q, length))
    left, right = np.concatenate([a for a, _ in blocks], 1)
    sites = np.concatenate([j for _, j in blocks])
    q = quotas(n, False, count)
    other = draw(rng, sample(rng, seen, n, length, q, paired=False), q, length, False)
    pairs = np.concatenate((left, right))
    encode(pairs, book, n)
    encode(other, book, n)
    return dict(encode(np.concatenate((pairs, other)), book, n), site=sites)


def streams(plan):
    seed = plan["seed"]
    n = ORDERS[plan["task"]]
    rng = np.random.default_rng(seed)
    book = {"tokens": rng.permutation(6), **{law: rng.permutation(2 * n) for law in LAWS}}
    seen = set()
    rng = np.random.default_rng(seed + 2)
    qs = [quotas(n, True, 96, c) for c in range(plan["cycles"])]
    blocks = {}
    for length in LENGTHS:
        buckets = sample(rng, seen, n, length, np.sum(qs, 0))
        blocks[length] = []
        for q in qs:
            pairs, _ = draw(rng, buckets, q, length)
            x = pairs.reshape(-1, length)
            blocks[length].append(encode(x[rng.permutation(len(x))], book, n))
    main = [blocks[length][c] for c in range(len(qs)) for length in rng.permutation(LENGTHS)]
    short = np.random.default_rng(seed + 6)
    warm = [
        encode(short.integers(6, size=(192, length), dtype=np.uint8), book, n, False)
        for _ in range(plan["warm_cycles"])
        for length in WARM
    ]

    def panels(offset, lengths, key):
        rng = np.random.default_rng(seed + offset)
        return {length: panel(rng, seen, n, length, plan[key], book) for length in lengths}

    return book, warm + main, panels(3, LENGTHS, "diagnostic"), panels(4, plan["lengths"], "test")
