"""AS-4 independent verifier. Enumerate completions first, then test graph isomorphism."""

from functools import lru_cache
from itertools import permutations, product

S = tuple(range(8))
V = tuple(
    tuple((1 if j == k else 0) * sign for j in range(4)) for k in range(4) for sign in (1, -1)
)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def ham(a, b):
    w, x, y, z = a
    d, e, f, g = b
    return (
        w * d - x * e - y * f - z * g,
        w * e + x * d + y * g - z * f,
        w * f - x * g + y * d + z * e,
        w * g + x * f - y * e + z * d,
    )


def op(left, right):
    w, x, y, z = V[right]
    return tuple(V.index(ham(V[left], ham(q, (w, -x, -y, -z)))) for q in V)


def law(s, t):
    # Explicit cycles for a right coset decomposition of a group of order eight.
    a = (2, 3, 4, 5, 6, 7, 0, 1)
    b = {
        (1, 0): (1, 0, 3, 2, 5, 4, 7, 6),
        (1, 2): (1, 4, 3, 6, 5, 0, 7, 2),
        (3, 0): (1, 0, 7, 6, 5, 4, 3, 2),
        (3, 2): (1, 4, 7, 2, 5, 0, 3, 6),
    }
    return a, b[s, t]


def cycle_lengths(row):
    seen = set()
    counts = []
    for i in S:
        if i in seen:
            continue
        n = 0
        while i not in seen:
            n += 1
            seen.add(i)
            i = row[i]
        counts.append(n)
    return tuple(sorted(counts))


def fingerprint(pair):
    a, b = pair
    return cycle_lengths(a), cycle_lengths(b), cycle_lengths(tuple(b[x] for x in a))


def conjugate(source, target):
    # Propagate one proposed vertex match across both colors. Restart in
    # every unvisited component. No identity anchor or assumed transitivity.
    def extend(mapping):
        if len(mapping) == 8:
            return True
        x = next(i for i in S if i not in mapping)
        for y in S:
            if y in mapping.values():
                continue
            f = mapping.copy()
            queue = [(x, y)]
            while queue:
                u, v = queue.pop()
                if u in f:
                    if f[u] != v:
                        break
                    continue
                if v in f.values():
                    break
                f[u] = v
                queue.extend((source[a][u], target[a][v]) for a in range(2))
            else:
                if extend(f):
                    return True
        return False

    return extend({})


@lru_cache(None)
def classes(prior):
    if prior == "relation":
        candidates = [law(s, t) for s, t in product((1, 3), (0, 2))]
    else:
        moves = sorted({op(i, j) for i in S for j in ((0,) if prior == "left" else S)})
        check(len(moves) == (8 if prior == "left" else 32), "group size")
        candidates = product(moves, repeat=2)
    result = {}
    for pair in candidates:
        bucket = result.setdefault(fingerprint(pair), [])
        if not any(conjugate(pair, r) for r in bucket):
            bucket.append(pair)
    return result


def accepted(pair, prior):
    if prior == "direct":
        return True
    if prior == "even":
        return all(len(cycle_lengths(r)) % 2 == 0 for r in pair)
    return any(conjugate(pair, r) for r in classes(prior).get(fingerprint(pair), ()))


def completions(rows, prior):
    def candidates(row):
        return [row + tail for tail in permutations(i for i in S if i not in row)]

    return {pair for pair in product(*map(candidates, rows)) if accepted(pair, prior)}


def mathematical(data, prior):
    # Parse the wire format independently of the executable loader.
    tags = {
        "direct": (0, 20),
        "even": (1, 20),
        "relation": (2, 14),
        "left": (3, 16),
        "both": (4, 16),
    }
    tag, n = tags[prior]
    check(len(data) == n and data[:3] == bytes([65, 71, 1]) and data[3] == tag, "record type")
    p = tuple(data[4:])
    if tag < 2:
        pair = p[:8], p[8:]
        check(all(tuple(sorted(row)) == S for row in pair) and accepted(pair, prior), "table")
        return pair
    chart = p[:8]
    check(chart[0] == 0 and tuple(sorted(chart)) == S, "coordinate labels")
    if prior == "relation":
        check(p[8] in (1, 3) and p[9] in (0, 2), "relations")
        target = law(*p[8:])
    else:
        check(
            all(k in S for k in p[8:])
            and all(k in ((0,) if tag == 3 else (0, 2, 4, 6)) for k in p[9::2]),
            "unit factors",
        )
        target = op(*p[8:10]), op(*p[10:])
    return tuple(tuple(chart.index(row[x]) for x in chart) for row in target)


def parity(pair, step):
    for a in (0, 1):
        for x in S:
            y = pair[a][x]
            check(step(a, x) == y and step(a, y, True) == x, "export or inverse mismatch")


def distances(pair):
    d = [[0 if x == y else 1 if y in (pair[0][x], pair[1][x]) else 99 for y in S] for x in S]
    for k, i, j in product(S, repeat=3):
        d[i][j] = min(d[i][j], d[i][k] + d[k][j])
    return d
