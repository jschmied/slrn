"""ORL-1 paid classical competitors. No evaluator or hidden world access."""

from functools import lru_cache
from itertools import permutations, product

import numpy as np

from .orl_data import A, X, compatible, direct

# Independent generator columns of the right Cayley tables, with identity 0.
COLUMNS = {
    "E3": ("10325476", "23016745", "45670123"),
    "E2": ("10325476", "23016745", "32107654"),
    "D4": ("12307456", "45670123", "56743012"),
    "Q8": ("14725036", "23456701", "36147250"),
    "T0": ("10325476", "23016745", "45670123"),
    "T1": ("10325476", "43610725", "45670123"),
}
FAMILIES = {"E": ("E3", "E2"), "G": ("D4", "Q8"), "T": ("T0", "T1")}


def second(k):
    return np.array([list(map(int, s)) for s in COLUMNS[k]], np.int8).T


@lru_cache(None)
def labelings(family):
    # local public names have e=0, S={0,1,2,3} in the T case.
    if family != "T":
        return np.array([(0, *tail) for tail in permutations(X[1:])], np.int8)
    return np.array(
        [
            (a, 0, b, u, c, v, d, w)
            for (a, b, c, d), (u, v, w) in product(permutations(X[4:]), permutations((1, 2, 3)))
        ],
        np.int8,
    )


def local(p):
    labels = (p.e,) + tuple(x for x in p.s if x != p.e) + p.u + p.h
    return np.asarray(labels, np.int8), np.argsort(labels)


@lru_cache(None)
def catalog(family):
    mappings = labelings(family)
    inv = np.argsort(mappings, axis=1)
    ids = np.arange(len(mappings))[:, None, None]
    candidates = set()
    for k in FAMILIES[family]:
        arr = mappings[ids, second(k)[inv]]
        for order in permutations(A):
            candidates.update(t.tobytes() for t in arr[:, :, order])
    return np.frombuffer(b"".join(sorted(candidates)), np.int8).reshape(-1, 8, 3)


def public(t, labels, inv):
    return labels[t[:, inv]]


def enumerate_rules(packet):
    edges = direct(packet)
    if edges is None:
        return np.empty((0, 8, 3), np.int8)
    labels, inv = local(packet)
    versions = catalog(packet.family)
    for (x, a), y in edges.items():
        versions = versions[versions[:, inv[x], a] == inv[y]]
        if not len(versions):
            break
    versions = public(versions, labels, inv)
    return versions[[j for j, t in enumerate(versions) if compatible(t, packet)]]


def gf2(packet):
    """Solve f(y)=f(x) XOR v_a for each bijection. Retain all compatible maps."""
    assert packet.family == "E"
    edges = direct(packet)
    if edges is None:
        return np.empty((0, 8, 3), np.int8)
    _, inv = local(packet)
    codes = labelings("E")[:, inv]
    vectors = {}
    for (x, a), y in edges.items():
        delta = codes[:, x] ^ codes[:, y]
        keep = delta != 0
        if a in vectors:
            keep &= delta == vectors[a]
        else:
            for v in vectors.values():
                keep &= delta != v
        vectors[a] = delta
        codes = codes[keep]
        vectors = {k: v[keep] for k, v in vectors.items()}
    assert len(vectors) == 3
    if not len(codes):
        return np.empty((0, 8, 3), np.int8)
    v = np.stack([vectors[a] for a in A], 1)
    table = np.argsort(codes, axis=1)[
        np.arange(len(codes))[:, None, None], codes[:, :, None] ^ v[:, None, :]
    ]
    unique = np.unique(table.astype(np.int8).reshape(-1, 24), axis=0).reshape(-1, 8, 3)
    return unique[[j for j, t in enumerate(unique) if compatible(t, packet)]]


def describe_xor(t, e):
    if (t < 0).any():
        return None
    basis = []
    orbit = [e]
    for a in A:
        image = t[orbit, a].tolist()
        if set(image).isdisjoint(orbit):
            basis.append(a)
            orbit += image
    rank = len(basis)
    if rank == 2:
        rest = [next(x for x in X if x not in orbit)]
        for a in basis:
            rest += t[rest, a].tolist()
        orbit += rest
    if rank not in (2, 3) or sorted(orbit) != list(X):
        return None
    code = np.argsort(orbit)
    v = code[t[e]]
    if len(set(v)) != 3 or 0 in v or not np.array_equal(code[t], code[:, None] ^ v):
        return None
    return {"rank": rank, "basis": basis, "code": code.tolist(), "vectors": v.tolist()}
