"""C3 paired word streams. Canonical labels stay outside the model."""

import numpy as np

WARM = (1, 2, 3, 4)
WARM_CYCLES = 125
MAIN_CYCLES = 150
LENGTHS = (8, 12, 16, 24, 32)
LONG = (64, 128, 256, 512)
LAWS = ("Q8", "Z8")
# 2 * basis + sign, basis in (1, i, j, k). Row acts on column from the left.
LEFT = np.array([[0, 2, 4, 6], [2, 1, 6, 5], [4, 7, 1, 2], [6, 4, 3, 1]])
STEPS = np.array([1, -1, 2, -2, 3, -3])


def labels(words):
    q = np.zeros(len(words), dtype=np.int64)
    for x in words.T:
        q = LEFT[1 + x // 2, q // 2] ^ (q & 1) ^ (x & 1)
    return q, STEPS[words].sum(1) % 8


def codebook(seed):
    rng = np.random.default_rng(seed)
    return {"tokens": rng.permutation(6), **{law: rng.permutation(8) for law in LAWS}}


def sample(rng, seen, length, count, *, paired, early=None):
    """Rejection sample each feasible joint bin. A pair contributes both Q signs."""
    bins = 16 if paired else 32
    if count <= 0 or count % bins:
        raise ValueError("unbalanced panel size")
    quota = count // bins
    buckets = [[] for _ in range(bins)]
    remaining = count
    for _ in range(100):
        size = max(256, 2 * remaining)
        x = rng.integers(6, size=(size, length), dtype=np.uint8)
        row = np.arange(size)
        lo = length // 4 - 1 if early is False else 1
        hi = length // 4 - 1 if early is True else length - 2
        site = rng.integers(lo, hi, size=size)
        if paired:
            # Uniformly choose either other axis and either sign.
            x[row, site + 1] = 2 * ((x[row, site] // 2 + rng.integers(1, 3, size=size)) % 3) + (
                x[row, site + 1] & 1
            )
        q, z = labels(x)
        group = (q // 2 if paired else q) * 4 + z // 2
        for i, k in enumerate(group):
            if len(buckets[k]) == quota:
                continue
            word = x[i].tobytes()
            if word in seen:
                continue
            pos = int(site[i])
            if paired:
                alt = word[:pos] + word[pos : pos + 2][::-1] + word[pos + 2 :]
                if alt in seen:
                    continue
                seen.add(alt)
            seen.add(word)
            buckets[k].append((word, pos))
            remaining -= 1
        if not remaining:
            break
    if remaining:
        raise ValueError("word sampler exhausted")
    # Interleave bins so consecutive blocks of 96 pairs are balanced.
    rows = [item for block in zip(*buckets, strict=True) for item in block]
    words = np.frombuffer(b"".join(w for w, _ in rows), np.uint8).reshape(count, length)
    if not paired:
        return words[rng.permutation(count)]
    sites = np.array([j for _, j in rows])
    twin = words.copy()
    idx = np.arange(count)
    twin[idx, sites], twin[idx, sites + 1] = words[idx, sites + 1], words[idx, sites]
    return np.concatenate([words, twin]), sites


def encode(words, book):
    q, z = labels(words)
    if not np.all((q // 2) % 2 == z % 2):
        raise ValueError("quotient parity")
    return {"x": book["tokens"][words].astype(np.uint8), "Q8": book["Q8"][q], "Z8": book["Z8"][z]}


def panel(rng, seen, length, count, book):
    groups = (True, False) if length in LONG else (None,)
    blocks = [sample(rng, seen, length, count // len(groups), paired=True, early=g) for g in groups]
    pairs = np.concatenate([x.reshape(2, -1, length) for x, _ in blocks], 1)
    sites = np.concatenate([j for _, j in blocks])
    left, right = pairs
    delta = left != right
    if not (
        np.all(delta.sum(1) == 2)
        and np.array_equal(delta.argmax(1), sites)
        and np.array_equal(np.sort(left, axis=1), np.sort(right, axis=1))
    ):
        raise ValueError("swap mismatch")
    unpaired = sample(rng, seen, length, count, paired=False)
    words = np.concatenate([left, right, unpaired])
    q, z = labels(words)
    if not (
        np.array_equal(q[:count] ^ 1, q[count : 2 * count])
        and np.array_equal(z[:count], z[count : 2 * count])
    ):
        raise ValueError("target mismatch")
    for section in (slice(0, 2 * count), slice(2 * count, None)):
        freq = np.bincount(8 * q[section] + z[section], minlength=64)
        if np.count_nonzero(freq) != 32 or np.ptp(freq[freq > 0]):
            raise ValueError("joint histogram")
    return dict(encode(words, book), site=sites)


def streams(plan):
    seed = plan["seed"]
    book = codebook(seed)
    seen = set()
    rng = np.random.default_rng(seed + 2)
    cycles = plan["cycles"]
    per = plan["pairs"]
    blocks = {}
    for length in LENGTHS:
        words, _ = sample(rng, seen, length, cycles * per, paired=True)
        a, b = np.split(words, 2)
        blocks[length] = [
            encode(np.concatenate([l, r])[rng.permutation(2 * per)], book)
            for l, r in zip(np.split(a, cycles), np.split(b, cycles), strict=True)
        ]
    train = [blocks[n][i] for i in range(cycles) for n in rng.permutation(LENGTHS)]
    # These very short words necessarily repeat. Preserve the independent
    # deduplication set for all main, diagnostic and evaluation lengths.
    short = np.random.default_rng(seed + 6)
    warm = [
        encode(short.integers(6, size=(2 * per, n), dtype=np.uint8), book)
        for _ in range(plan["warm_cycles"])
        for n in WARM
    ]
    rng = np.random.default_rng(seed + 3)
    diagnostic = {n: panel(rng, seen, n, plan["diagnostic"], book) for n in LENGTHS}
    rng = np.random.default_rng(seed + 4)
    test = {n: panel(rng, seen, n, plan["test"], book) for n in plan["lengths"]}
    return book, warm + train, diagnostic, test
