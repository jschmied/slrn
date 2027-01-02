"""Finite AS-4 priors. Each fit sees only two prefixes of named permutations."""

from itertools import permutations, product

DOMAIN = tuple(range(8))
PRIORS = ("direct", "even", "relation", "left", "both")
HEADER = b"AG\x01"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inverse(row):
    require(tuple(sorted(row)) == DOMAIN, "permutation")
    return tuple(row.index(i) for i in DOMAIN)


def even(row):
    return sum(a > b for j, a in enumerate(row) for b in row[j + 1 :]) % 2 == 0


def multiply(x, y):
    # Signed basis (+1,-1,+i,-i,+j,-j,+k,-k).
    a, b = x >> 1, y >> 1
    sign = (x ^ y) & 1
    if a and b and (a, b) not in ((1, 2), (2, 3), (3, 1)):
        sign ^= 1
    return ((a ^ b) << 1) | sign


def apply(left, right, x):
    return multiply(multiply(left, x), right ^ int(right >= 2))


def symbolic(s, t, a, z):
    # Element A^x B^y. BA = A^s B and B^2 = A^t.
    x, y = divmod(z, 2)
    if a == 0:
        return 2 * ((x + 1) % 4) + y
    return 2 * ((s * x + t * y) % 4) + (1 - y)


def templates(prior):
    if prior == "relation":
        for s, t in product((1, 3), (0, 2)):
            yield (s, t), tuple(tuple(symbolic(s, t, a, z) for z in DOMAIN) for a in range(2))
    else:
        # Simultaneously negating both factors gives the same action.
        for left, right in product(DOMAIN, (0,) if prior == "left" else (0, 2, 4, 6)):
            yield (left, right), tuple(apply(left, right, z) for z in DOMAIN)


def complete(row):
    missing = sorted(set(DOMAIN) - set(row))
    return [row + tail for tail in permutations(missing)]


def fit(rows, prior):
    require(prior in PRIORS, "prior")
    require(len(rows) == 2 and len(rows[0]) == len(rows[1]) and 5 <= len(rows[0]) <= 7, "prefix")
    require(
        all(set(r) <= set(DOMAIN) and len(set(r)) == len(r) for r in rows), "prefix permutation"
    )
    if prior in ("direct", "even"):
        options = [[r for r in complete(row) if prior == "direct" or even(r)] for row in rows]
        return {pair: pair[0] + pair[1] for pair in product(*options)}, 0

    found = {}
    library = list(templates(prior))
    charts = 0
    # Anchor state zero to the identity. Right translation preserves a regular
    # left action. For two factors it only conjugates the right factor.
    for tail in permutations(DOMAIN[1:]):
        chart = (0,) + tail
        charts += 1
        targets = [tuple(chart[i] for i in row) for row in rows]

        def agrees(op, a, chart=chart, targets=targets):
            return all(op[chart[x]] == y for x, y in enumerate(targets[a]))

        def collect(ops, coeff, chart=chart):
            source = tuple(tuple(chart.index(op[z]) for z in chart) for op in ops)
            found.setdefault(source, chart + coeff)

        if prior == "relation":
            for coeff, ops in library:
                if agrees(ops[0], 0) and agrees(ops[1], 1):
                    collect(ops, coeff)
        else:
            left = [(c, op) for c, op in library if agrees(op, 0)]
            if not left:
                continue
            right = [(c, op) for c, op in library if agrees(op, 1)]
            for (p, a), (q, b) in product(left, right):
                collect((a, b), p + q)
    return found, charts


def pack(prior, params):
    return HEADER + bytes([PRIORS.index(prior), *params])


def load(data, prior):
    require(data[:4] == pack(prior, ()), "schema")
    p = tuple(data[4:])
    require(
        len(p) == {"direct": 16, "even": 16, "relation": 10, "left": 12, "both": 12}[prior], "size"
    )
    if prior in ("direct", "even"):
        rows = p[:8], p[8:]
        inv = tuple(inverse(row) for row in rows)
        require(prior != "even" or all(map(even, rows)), "parity")

        def step(a, x, back=False):
            return (inv if back else rows)[a][x]

        return step
    chart = p[:8]
    decode = inverse(chart)
    require(chart[0] == 0, "anchor")
    if prior == "relation":
        s, t = p[8:]
        require(s in (1, 3) and t in (0, 2), "relation")

        def move(a, z, back):
            if not back:
                return symbolic(s, t, a, z)
            x, y = divmod(z, 2)
            if a == 0:
                return 2 * ((x - 1) % 4) + y
            return 2 * ((s * (x - t * (1 - y))) % 4) + 1 - y
    else:
        factors = (p[8:10], p[10:])
        for left, right in factors:
            require(
                left in DOMAIN and right in ((0,) if prior == "left" else (0, 2, 4, 6)), "factors"
            )

        def move(a, z, back):
            lft, rgt = factors[a]
            if back:
                lft ^= int(lft >= 2)
                rgt ^= int(rgt >= 2)
            return apply(lft, rgt, z)

    return lambda a, x, back=False: decode[move(a, chart[x], back)]
