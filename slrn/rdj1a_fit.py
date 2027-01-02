"""RD-J1A blind controls. Only observed float32 calibration snippets enter fit()."""

import json
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from struct import pack, unpack

import numpy as np
from scipy import linalg

RIDGES = (1e-6, 1e-3)
GRID = {
    "dmdc": list(product((1, 2), RIDGES)),
    "poly": list(product((2, 3), RIDGES)),
    "kernel": list(product((0.5, 2.0), RIDGES)),
    "edmd": list(product((8, 16), RIDGES)),
    "kedmd": list(product((8, 16), (0.5, 2.0))),
    "symbolic": list(product((False, True), (8, 16))),
}
LIMIT = 16384


def dump(m):
    keys = sorted(k for k in m if k not in ("kind", "trial"))
    arrays = [np.asarray(m[k], dtype="<f4") for k in keys]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("nonfinite model")
    header = json.dumps(
        [m["kind"], m["trial"], [(k, a.shape) for k, a in zip(keys, arrays, strict=True)]],
        separators=(",", ":"),
    ).encode()
    return pack("<I", len(header)) + header + b"".join(a.tobytes() for a in arrays)


def load(blob):
    end = 4 + unpack("<I", blob[:4])[0]
    kind, trial, fields = json.loads(blob[4:end])
    m = {"kind": kind, "trial": trial}
    for key, shape in fields:
        a = np.frombuffer(blob, dtype="<f4", count=int(np.prod(shape)), offset=end).reshape(shape)
        end += a.nbytes
        m[key] = a.copy()
    if end != len(blob) or end > LIMIT:
        raise ValueError("invalid program size")
    return m


def ridge(x, y, lam):
    eye = np.eye(x.shape[1], dtype=x.dtype) * np.sqrt(np.float32(lam))
    pad = np.zeros((len(eye), y.shape[1]), dtype=x.dtype)
    return linalg.lstsq(np.vstack([x, eye]), np.vstack([y, pad]), lapack_driver="gelsy")[0]


def aug(x):
    return np.column_stack((np.ones_like(x[:, 0]), x))


@lru_cache(None)
def terms(n, d):
    return tuple(
        np.array(list(combinations_with_replacement(range(n), k))).T for k in range(2, d + 1)
    )


def poly(x, d):
    blocks = [x]
    for indices in terms(x.shape[1], d):
        vals = x[:, indices[0]]
        for j in indices[1:]:
            vals = vals * x[:, j]
        blocks.append(vals)
    return aug(np.column_stack(blocks))


def cross(x, a, degree):
    left = aug(x)
    right = poly(a, degree)
    return (left[:, :, None] * right[:, None, :]).reshape(len(x), -1)


def dist(x, y):
    return np.maximum((x * x).sum(1)[:, None] + (y * y).sum(1) - 2 * (x @ y.T), 0)


def rbf(m, x):
    return np.exp(-dist(x, m["centers"]) * m["gamma"])


def nystrom(m, x, count, scale):
    # Deterministic farthest-first landmarks. Fold the whitening matrix into the deployed map.
    ids = [int(np.argmax((x * x).sum(1)))]
    best = np.full(len(x), np.inf, dtype=x.dtype)
    for _ in range(count - 1):
        best = np.minimum(best, ((x - x[ids[-1]]) ** 2).sum(1))
        ids.append(int(np.argmax(best)))
    m["centers"] = x[ids]
    u = x[: min(512, len(x))]
    med = np.median(dist(u, u)[np.triu_indices(len(u), k=1)])
    m["gamma"] = np.float32(0.5 / (scale**2 * max(float(med), 1e-8)))
    val, vec = linalg.eigh(rbf(m, m["centers"]))
    return vec / np.sqrt(np.maximum(val, 1e-5))


@lru_cache(None)
def grammar(expanded):
    # Unique monomials plus bounded unary expressions. Cost includes fitted
    # coefficient and multiplication, with addition charged when composing.
    words = [("mul", p) for k in (1, 2, 3) for p in combinations_with_replacement(range(10), k)]
    if expanded:
        for k in (1, 2, 3):
            for p in combinations_with_replacement(range(10), k):
                words.extend([("sin", p), ("cos", p)])
    else:
        # Keep all proposals legal even at eight nodes. Cycle over all
        # input pairs before advancing the shared factor.
        for shift in range(10):
            for i, j in combinations(range(10), 2):
                words.extend((op, (i, j, (i + j + shift) % 10)) for op in ("add", "sub"))
    return words[:512]


def expressions(x, words):
    def term(op, p):
        if op in ("add", "sub"):
            i, j, k = p
            pair = x[:, i] + x[:, j] if op == "add" else x[:, i] - x[:, j]
            return pair * x[:, k]
        v = x[:, p[0]]
        for k in p[1:]:
            v = v * x[:, k]
        return np.sin(v) if op == "sin" else np.cos(v) if op == "cos" else v

    return np.column_stack([term(*w) for w in words])


def search(m, x, y, expanded, cap):
    words = grammar(expanded)
    cost = np.asarray([2 * len(p) + 1 + int(op in ("sin", "cos")) for op, p in words])
    eligible = np.flatnonzero(cost <= cap)
    phi = expressions(x, [words[j] for j in eligible])
    norm = np.maximum((phi * phi).sum(0), 1e-10)
    fitted = []
    for target in y.T:
        residual = target
        chosen = []
        nodes = 0
        coef = []
        while True:
            price = cost[eligible] + int(bool(chosen))
            gain = ((phi.T @ residual) ** 2 / norm) / len(x) - 1e-6 * price
            gain[nodes + price > cap] = -np.inf
            gain[chosen] = -np.inf
            j = int(gain.argmax())
            if gain[j] <= 0:
                break
            nodes += int(price[j])
            chosen.append(j)
            coef = linalg.lstsq(phi[:, chosen], target, lapack_driver="gelsy")[0]
            residual = target - phi[:, chosen] @ coef
        fitted.append(dict(zip(eligible[chosen], coef, strict=True)))
    ids = sorted(set().union(*fitted))
    m["indices"] = np.array(ids, dtype=np.float32)
    m["coef"] = np.array([[v.get(i, 0) for v in fitted] for i in ids], dtype=np.float32).reshape(
        -1, 8
    )


def lift(m, x):
    if m["kind"] == "edmd":
        return poly(x, 2) @ m["lift"]
    if m["kind"] == "kedmd":
        return rbf(m, x) @ m["lift"]
    return x


def fit(rows, kind, trial):
    if (
        rows.dtype != np.float32
        or rows.shape not in ((64, 4, 18), (256, 4, 18))
        or not np.isfinite(rows).all()
    ):
        raise ValueError("expected observed four-step snippets")
    data = rows.reshape(-1, 18)
    mu = data[:, :10].mean(0)
    sd = np.maximum(data[:, :10].std(0), 1e-6)
    m = {"kind": kind, "trial": trial, "mu": mu, "sd": sd}
    z = (data[:, :10] - mu) / sd
    x, a = z[:, :8], z[:, 8:]
    y = (data[:, 10:] - mu[:8]) / sd[:8]
    if kind == "additive":
        m["coef"] = ridge(aug(z), y - x, 1e-6).copy()
        return m
    option, penalty = GRID[kind][trial]
    if kind == "symbolic":
        search(m, z, y - x, option, penalty)
    elif kind == "poly":
        m["coef"] = ridge(poly(z, option), y - x, penalty)
    elif kind == "dmdc":
        m["coef"] = ridge(cross(x, a, option), y - x, penalty)
    elif kind == "kernel":
        basis = nystrom(m, z, 128, option)
        m["coef"] = basis @ ridge(rbf(m, z) @ basis, y - x, penalty)
    else:
        if kind == "edmd":
            basis = np.eye(45, dtype=np.float32)
            features = poly(x, 2)
        else:
            basis = nystrom(m, x, 64, penalty)
            features = rbf(m, x) @ basis
            penalty = 1e-5
        v = linalg.svd(features, full_matrices=False)[2][:option].T
        m["lift"] = basis @ v
        h = lift(m, x)
        m["read"] = ridge(aug(h), x, penalty)
        m["coef"] = ridge(cross(h, a, 2), lift(m, y) - h, penalty)
    return {
        k: np.array(v, order="C", copy=True) if isinstance(v, np.ndarray) else v
        for k, v in m.items()
    }


def encode(m, o):
    return lift(m, (o - m["mu"][:8]) / m["sd"][:8])


def decode(m, h):
    x = aug(h) @ m["read"] if "read" in m else h
    return x * m["sd"][:8] + m["mu"][:8]


def step(m, h, action):
    a = (action - m["mu"][8:]) / m["sd"][8:]
    k = m["kind"]
    option = GRID[k][m["trial"]][0] if k in GRID else None
    if k in ("dmdc", "edmd", "kedmd"):
        phi = cross(h, a, option if k == "dmdc" else 2)
    else:
        z = np.column_stack([h, a])
        if k == "poly":
            phi = poly(z, option)
        elif k == "kernel":
            phi = rbf(m, z)
        elif k == "additive":
            phi = aug(z)
        else:
            if not len(m["indices"]):
                return h
            phi = expressions(z, [grammar(option)[int(j)] for j in m["indices"]])
    return h + phi @ m["coef"]
