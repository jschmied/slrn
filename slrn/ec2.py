"""E-C Phase 1 Stage 2 (I-030): unseen order-8 algebras via 64-record M8b Cayley cartridges."""

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data.dihedral import multiply
from data.e1 import WIDTH, cap
from data.e1 import dictionary as node_dictionary

from . import c3, ec1
from .c3_fit import learning_rate, optimizer
from .e1 import Trace as E1Trace
from .e1 import objective
from .m8b import streaming_protected_writes
from .routing import bit, hard_select, unique

OP_WIDTH = 12
SEEDS = (891501, 891502, 891503, 891504)
KS = (8, 12, 16)
LONG_STEPS = 12000
SMOKE_STEPS = 8
BATCH = 96
ARMS = ("cayley-B", "cayley-A", "group-only-B", "gru-cayley-B")
BALANCED_NONHOM_BRANCH = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.int64)
PARITY_BRANCH = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)


@lru_cache
def op_dictionary():
    """Disjoint 512 train / 512 novel test unit 12-D op keys (RNG 103803)."""
    x = np.random.default_rng(103803).standard_normal((1024, OP_WIDTH))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32)


def table_d4():
    return np.array([[int(multiply(u, s, 4)) for s in range(8)] for u in range(8)], dtype=np.int64)


def table_z8():
    return np.array([[(u + s) % 8 for s in range(8)] for u in range(8)], dtype=np.int64)


def table_z2_3():
    return np.array([[u ^ s for s in range(8)] for u in range(8)], dtype=np.int64)


def table_z4_x_z2():
    t = np.zeros((8, 8), dtype=np.int64)
    for u in range(8):
        au, bu = u // 2, u % 2
        for s in range(8):
            as_, bs = s // 2, s % 2
            t[u, s] = 2 * ((au + as_) % 4) + (bu ^ bs)
    return t


def table_q8():
    bmul = [
        [(0, 0), (1, 0), (2, 0), (3, 0)],
        [(1, 0), (0, 1), (3, 0), (2, 1)],
        [(2, 0), (3, 1), (0, 1), (1, 0)],
        [(3, 0), (2, 0), (1, 1), (0, 1)],
    ]
    t = np.zeros((8, 8), dtype=np.int64)
    for u in range(8):
        bu, su = u // 2, u % 2
        for s in range(8):
            bs, ss = s // 2, s % 2
            bo, sf = bmul[bu][bs]
            t[u, s] = 2 * bo + (su ^ ss ^ sf)
    return t


@lru_cache
def order8_groups():
    return {
        "D4": table_d4(),
        "Z8": table_z8(),
        "Z2_3": table_z2_3(),
        "Q8": table_q8(),
        "Z4xZ2": table_z4_x_z2(),
    }


def is_latin(table):
    return all(len(set(table[i])) == 8 and len(set(table[:, i])) == 8 for i in range(8))


def reduce_at(table, r0=0, c0=0):
    """Principal loop isotope placing table[r0, c0] as two-sided identity 0."""
    inv_col = np.argsort(table[:, c0])
    inv_row = np.argsort(table[r0, :])
    loop = table[inv_col[:, None], inv_row[None, :]]
    e = int(table[r0, c0])
    if e != 0:
        p = np.arange(8, dtype=np.int64)
        p[0], p[e] = e, 0
        loop = p[loop[p[:, None], p[None, :]]]
    return loop


def associator_count(table):
    """Number of triples (a, b, c) with T(T(a, b), c) != T(a, T(b, c))."""
    return int((table[table, :] != table[:, table]).sum())


def is_group_isotope(table):
    """By Albert's theorem, a Latin square is isotopic to a group iff its reduced loop is."""
    return associator_count(reduce_at(table, 0, 0)) == 0


def isotopy_signature(table):
    """Exact (8!)^3 isotopy invariant: sorted associator counts over all 64 principal isotopes."""
    return tuple(
        sorted(associator_count(reduce_at(table, r0, c0)) for r0 in range(8) for c0 in range(8))
    )


def _sample_random_loop(rng, base):
    t = base.copy()
    for _ in range(25):
        r1, r2 = rng.choice(8, 2, replace=False)
        pos1 = {int(t[r1, c]): c for c in range(8)}
        cyc = []
        c = int(rng.integers(8))
        while c not in cyc:
            cyc.append(c)
            c = pos1[int(t[r2, c])]
        if len(cyc) < 8:
            for col in cyc:
                t[r1, col], t[r2, col] = t[r2, col], t[r1, col]
        t = t.T
    return reduce_at(t, 0, 0)


@lru_cache
def nonassoc_loop_splits():
    """Precomputed pairwise non-isotopic non-associative order-8 loops (0 group isotopes)."""
    rng = np.random.default_rng(103804)
    g = order8_groups()
    bases = (g["D4"], g["Z8"], g["Z2_3"])
    by_sig = {}
    for i in range(240):
        loop = _sample_random_loop(rng, bases[i % 3])
        if not is_latin(loop) or is_group_isotope(loop):
            continue
        sig = isotopy_signature(loop)
        if sig[0] == 0:
            continue
        by_sig.setdefault(sig, loop)
    train, val, test = [], [], []
    train_sigs, val_sigs, test_sigs = set(), set(), set()
    for sig, loop in by_sig.items():
        bucket = hashlib.sha256(str(sig).encode("ascii")).digest()[0] % 5
        if bucket < 3:
            train.append(loop)
            train_sigs.add(sig)
        elif bucket == 3:
            val.append(loop)
            val_sigs.add(sig)
        else:
            test.append(loop)
            test_sigs.add(sig)
    return {
        "train": np.array(train, dtype=np.int64),
        "val": np.array(val, dtype=np.int64),
        "test": np.array(test, dtype=np.int64),
        "train_sigs": frozenset(train_sigs),
        "val_sigs": frozenset(val_sigs),
        "test_sigs": frozenset(test_sigs),
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
    }


def _permute_ops(base_table, sigma):
    """Apply op-ID permutation sigma: row u executes base_table[sigma[u], :]."""
    return base_table[np.asarray(sigma, dtype=np.int64)]


def _random_balanced_branch(rng):
    b = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    rng.shuffle(b)
    return b


@dataclass(frozen=True)
class EC2Batch:
    node_ids: np.ndarray  # (B, K)
    op_ids: np.ndarray  # (B, 8)
    fields: np.ndarray  # (B, K, 4): op_slot, left, right, halt
    start: np.ndarray  # (B,)
    table_a: np.ndarray  # (B, 8, 8) transition table T(u, s)
    branch_a: np.ndarray  # (B, 8) branch_map[s] in {0, 1}
    route_a: np.ndarray  # (B, cap(K))
    lengths_a: np.ndarray  # (B,)
    answer_a: np.ndarray  # (B,)
    table_b: np.ndarray | None = None
    branch_b: np.ndarray | None = None
    route_b: np.ndarray | None = None
    lengths_b: np.ndarray | None = None
    answer_b: np.ndarray | None = None


def digest_batch(b):
    h = hashlib.sha256()
    names = (
        "node_ids",
        "op_ids",
        "fields",
        "start",
        "table_a",
        "branch_a",
        "route_a",
        "lengths_a",
        "answer_a",
    )
    for name in names:
        h.update(getattr(b, name).tobytes())
    if b.table_b is not None:
        for name in ("table_b", "branch_b", "route_b", "lengths_b", "answer_b"):
            h.update(getattr(b, name).tobytes())
    return h.digest()


def interpret_ec2(fields, start, tables, branches):
    """Independent indexed interpreter over arbitrary (B, 8, 8) Cayley tables and branch maps."""
    b, k, _ = fields.shape
    op_slot, left, right, halt = fields.transpose(2, 0, 1)
    if (
        fields.min() < 0
        or op_slot.max() >= 8
        or max(left.max(), right.max()) >= k
        or halt.max() > 1
        or (left == right).any()
        or start.min() < 0
        or start.max() >= k
    ):
        raise ValueError("invalid ec2 graph")
    trace = np.full((b, cap(k)), -1, dtype=np.int64)
    g = np.zeros(b, dtype=np.int64)
    lengths = np.zeros_like(g)
    pc = start.copy()
    for t in range(cap(k)):
        rows = np.flatnonzero(lengths == 0)
        if not len(rows):
            break
        trace[rows, t] = pc[rows]
        slot, a, c, stop = fields[rows, pc[rows]].T
        g[rows] = tables[rows, slot, g[rows]]
        br = branches[rows, g[rows]]
        pc[rows] = np.where(br == 1, c, a)
        lengths[rows[stop == 1]] = t + 1
    if not lengths.all():
        raise ValueError("ec2 graph did not halt by cap")
    return trace, lengths, g


def _plant_paths(rng, k, lengths, tables, branches):
    b = len(lengths)
    i = np.arange(b)
    path = rng.permuted(np.broadcast_to(np.arange(k), (b, k)), axis=1)
    path = np.pad(path, ((0, 0), (0, 2)), constant_values=-1)
    fields = np.empty((b, k, 4), dtype=np.int64)
    fields[:, :, 0] = rng.integers(8, size=(b, k))
    fields[:, :, 1] = rng.integers(k, size=(b, k))
    fields[:, :, 2] = (fields[:, :, 1] + rng.integers(1, k, size=(b, k))) % k
    fields[:, :, 3] = rng.random((b, k)) < 0.2

    g = np.zeros(b, dtype=np.int64)
    max_d = int(lengths.max())
    for t in range(max_d):
        r = i[lengths > t]
        node = path[r, t]
        slot = fields[r, node, 0]
        g[r] = tables[r, slot, g[r]]
        fields[r, node, 3] = lengths[r] == t + 1
        if t + 1 == max_d:
            break
        r2 = i[lengths > t + 1]
        node2, dest = path[r2, t], path[r2, t + 1]
        edge = 1 + branches[r2, g[r2]]
        fields[r2, node2, edge] = dest
        fields[r2, node2, 3 - edge] = (dest + rng.integers(1, k, size=len(r2))) % k
    start = path[:, 0].copy()
    path[np.arange(cap(k)) >= lengths[:, None]] = -1
    return fields, start, path, g


def generate_training_batch(seed, step, size=BATCH, k=12, *, group_only=False):
    """Mixed d in {1, 2} batch; reserves I-028 D4 test tables and rejects group isotopes."""
    rng = np.random.default_rng([seed, 9501, step])
    node_ids = np.stack([rng.choice(512, k, replace=False) for _ in range(size)])
    op_ids = np.stack([rng.choice(512, 8, replace=False) for _ in range(size)])
    groups = order8_groups()
    d4_train_perms = ec1.table_splits()["train"]
    latin_train = nonassoc_loop_splits()["train"]

    tables = np.empty((size, 8, 8), dtype=np.int64)
    branches = np.empty((size, 8), dtype=np.int64)
    for r in range(size):
        branches[r] = _random_balanced_branch(rng)
        use_group = group_only or bool(rng.integers(2) == 0)
        if use_group:
            which = int(rng.integers(3))
            if which == 0:
                sigma = d4_train_perms[int(rng.integers(len(d4_train_perms)))]
                tables[r] = _permute_ops(groups["D4"], sigma)
            elif which == 1:
                tables[r] = _permute_ops(groups["Z8"], rng.permutation(8))
            else:
                tables[r] = _permute_ops(groups["Z2_3"], rng.permutation(8))
        else:
            base = latin_train[int(rng.integers(len(latin_train)))]
            tables[r] = _permute_ops(base, rng.permutation(8))

    lengths = np.where(np.arange(size) < size // 2, 1, 2).astype(np.int64)
    rng.shuffle(lengths)
    fields, start, path, g = _plant_paths(rng, k, lengths, tables, branches)
    tr, ln, ans = interpret_ec2(fields, start, tables, branches)
    if not (np.array_equal(tr, path) and np.array_equal(ln, lengths) and np.array_equal(ans, g)):
        raise ValueError("ec2 training oracle disagreement")
    return EC2Batch(node_ids, op_ids, fields, start, tables, branches, path, lengths, g)


def _adapt_ec1_batch(b1):
    """Bridge an I-028 EC1Batch to the 12-D op-key & 64-record Cayley interface."""
    d4 = order8_groups()["D4"]
    n = len(b1.start)
    tab_a = np.stack([_permute_ops(d4, s) for s in b1.table_a])
    br_a = np.broadcast_to(PARITY_BRANCH, (n, 8)).copy()
    tr_a, ln_a, ans_a = interpret_ec2(b1.fields, b1.start, tab_a, br_a)
    if not (
        np.array_equal(tr_a, b1.route_a)
        and np.array_equal(ln_a, b1.lengths_a)
        and np.array_equal(ans_a, b1.answer_a)
    ):
        raise ValueError("d4 bridge A mismatch")
    if b1.table_b is None:
        return EC2Batch(b1.node_ids, b1.op_ids, b1.fields, b1.start, tab_a, br_a, tr_a, ln_a, ans_a)
    tab_b = np.stack([_permute_ops(d4, s) for s in b1.table_b])
    br_b = br_a.copy()
    tr_b, ln_b, ans_b = interpret_ec2(b1.fields, b1.start, tab_b, br_b)
    if not (
        np.array_equal(tr_b, b1.route_b)
        and np.array_equal(ln_b, b1.lengths_b)
        and np.array_equal(ans_b, b1.answer_b)
    ):
        raise ValueError("d4 bridge B mismatch")
    return EC2Batch(
        b1.node_ids,
        b1.op_ids,
        b1.fields,
        b1.start,
        tab_a,
        br_a,
        tr_a,
        ln_a,
        ans_a,
        tab_b,
        br_b,
        tr_b,
        ln_b,
        ans_b,
    )


def generate_d4_bridge(kind, seed, size, k, depth=None):
    """Exact I-028 D4 semantic panels bridged to the 12-D op-key & 64-record interface."""
    if kind == "heldout":
        return _adapt_ec1_batch(ec1.generate_heldout_swap(seed, size, k, depth))
    if kind == "cf-answer":
        return _adapt_ec1_batch(ec1.generate_cf_answer(seed, size, k, depth))
    if kind == "cf-route":
        return _adapt_ec1_batch(ec1.generate_cf_route(seed, size, k, depth))
    if kind == "midfork":
        return _adapt_ec1_batch(ec1.generate_cf_midfork(seed, size, k))
    raise ValueError(kind)


def generate_unseen_algebra(kind, seed, size, k, depth):
    """Held-out unseen order-8 algebra panel: Q8, Z4xZ2, or held-out non-associative loops."""
    rng = np.random.default_rng(seed)
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(size)])
    op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(size)])
    groups = order8_groups()
    latin_test = nonassoc_loop_splits()["test"]
    tables = np.empty((size, 8, 8), dtype=np.int64)
    branches = np.empty((size, 8), dtype=np.int64)
    for r in range(size):
        if kind in ("Q8", "Z4xZ2"):
            tables[r] = _permute_ops(groups[kind], rng.permutation(8))
            branches[r] = BALANCED_NONHOM_BRANCH
        elif kind == "latin":
            base = latin_test[int(rng.integers(len(latin_test)))]
            tables[r] = _permute_ops(base, rng.permutation(8))
            branches[r] = _random_balanced_branch(rng)
        else:
            raise ValueError(kind)
    lengths = np.full(size, depth, dtype=np.int64)
    fields, start, path, g = _plant_paths(rng, k, lengths, tables, branches)
    tr, ln, ans = interpret_ec2(fields, start, tables, branches)
    if not (np.array_equal(tr, path) and np.array_equal(ln, lengths) and np.array_equal(ans, g)):
        raise ValueError("unseen algebra oracle disagreement")
    return EC2Batch(node_ids, op_ids, fields, start, tables, branches, path, lengths, g)


def generate_cf_algebra_answer(seed, size, k=16):
    """d=2 Q8 <-> Z4xZ2 swap: fixed keys/graph/branch_map, shared route, ans_B != ans_A."""
    rng = np.random.default_rng(seed)
    q8, z42 = order8_groups()["Q8"], order8_groups()["Z4xZ2"]
    b_map = BALANCED_NONHOM_BRANCH
    valid_pairs = [(u0, u1) for u0 in range(8) for u1 in range(8) if q8[u1, u0] != z42[u1, u0]]
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(size)])
    op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(size)])
    tab_a = np.broadcast_to(q8, (size, 8, 8)).copy()
    tab_b = np.broadcast_to(z42, (size, 8, 8)).copy()
    br_a = np.broadcast_to(b_map, (size, 8)).copy()
    br_b = br_a.copy()

    fields = np.empty((size, k, 4), dtype=np.int64)
    fields[:, :, 0] = rng.integers(8, size=(size, k))
    fields[:, :, 1] = rng.integers(k, size=(size, k))
    fields[:, :, 2] = (fields[:, :, 1] + rng.integers(1, k, size=(size, k))) % k
    fields[:, :, 3] = rng.random((size, k)) < 0.2
    start = np.empty(size, dtype=np.int64)
    for r in range(size):
        perm = rng.permutation(k)
        s0, s1 = int(perm[0]), int(perm[1])
        start[r] = s0
        u0, u1 = valid_pairs[int(rng.integers(len(valid_pairs)))]
        fields[r, s0, 0] = u0
        fields[r, s0, 3] = 0
        edge = 1 + int(b_map[u0])
        fields[r, s0, edge] = s1
        fields[r, s0, 3 - edge] = (s1 + int(rng.integers(1, k))) % k
        fields[r, s1, 0] = u1
        fields[r, s1, 3] = 1

    tr_a, ln_a, ans_a = interpret_ec2(fields, start, tab_a, br_a)
    tr_b, ln_b, ans_b = interpret_ec2(fields, start, tab_b, br_b)
    if not (
        np.array_equal(tr_a, tr_b)
        and (ln_a == 2).all()
        and (ln_b == 2).all()
        and (ans_a != ans_b).all()
    ):
        raise ValueError("cf-algebra-answer invariant violated")
    return EC2Batch(
        node_ids,
        op_ids,
        fields,
        start,
        tab_a,
        br_a,
        tr_a,
        ln_a,
        ans_a,
        tab_b,
        br_b,
        tr_b,
        ln_b,
        ans_b,
    )


def generate_cf_algebra_route(seed, size, k, depth):
    """d=3..8 Q8 <-> Z4xZ2 swap: identical hop 0->1, delayed divergence at 1->2, ans_B!=ans_A."""
    if depth < 3 or 2 * depth - 2 > k:
        raise ValueError("cf-algebra-route requires depth >= 3 and 2*depth - 2 <= k")
    rng = np.random.default_rng(seed)
    q8, z42 = order8_groups()["Q8"], order8_groups()["Z4xZ2"]
    b_map = BALANCED_NONHOM_BRANCH
    div_pairs = [
        (u0, u1)
        for u0 in range(8)
        for u1 in range(8)
        if b_map[q8[u1, u0]] != b_map[z42[u1, u0]]
    ]
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(size)])
    op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(size)])
    tab_a = np.broadcast_to(q8, (size, 8, 8)).copy()
    tab_b = np.broadcast_to(z42, (size, 8, 8)).copy()
    br_a = np.broadcast_to(b_map, (size, 8)).copy()
    br_b = br_a.copy()

    fields = np.empty((size, k, 4), dtype=np.int64)
    fields[:, :, 0] = rng.integers(8, size=(size, k))
    fields[:, :, 1] = rng.integers(k, size=(size, k))
    fields[:, :, 2] = (fields[:, :, 1] + rng.integers(1, k, size=(size, k))) % k
    fields[:, :, 3] = rng.random((size, k)) < 0.2
    start = np.empty(size, dtype=np.int64)

    for r in range(size):
        perm = rng.permutation(k)
        s0, s1 = int(perm[0]), int(perm[1])
        pa = [s0, s1] + [int(x) for x in perm[2:depth]]
        pb = [s0, s1] + [int(x) for x in perm[depth : 2 * depth - 2]]
        start[r] = s0
        u0, u1 = div_pairs[int(rng.integers(len(div_pairs)))]

        # Hop 0: identical state u0 and branch b_map[u0] -> both go to s1
        fields[r, s0, 0] = u0
        fields[r, s0, 3] = 0
        e0 = 1 + int(b_map[u0])
        fields[r, s0, e0] = s1
        fields[r, s0, 3 - e0] = (s1 + int(rng.integers(1, k))) % k

        # Hop 1: same op u1 at s1 -> opposite branches under Q8 vs Z4xZ2 -> pa[2] vs pb[2]
        fields[r, s1, 0] = u1
        fields[r, s1, 3] = 0
        ga = int(q8[u1, u0])
        gb = int(z42[u1, u0])
        fields[r, s1, 1 + int(b_map[ga])] = pa[2]
        fields[r, s1, 1 + int(b_map[gb])] = pb[2]

        # Tail A: hops 2..depth-1
        for t in range(2, depth):
            node = pa[t]
            ga = int(q8[fields[r, node, 0], ga])
            fields[r, node, 3] = int(t == depth - 1)
            if t < depth - 1:
                edge = 1 + int(b_map[ga])
                fields[r, node, edge] = pa[t + 1]
                fields[r, node, 3 - edge] = (pa[t + 1] + int(rng.integers(1, k))) % k

        # Tail B: hops 2..depth-2
        for t in range(2, depth - 1):
            node = pb[t]
            gb = int(z42[fields[r, node, 0], gb])
            fields[r, node, 3] = 0
            edge = 1 + int(b_map[gb])
            fields[r, node, edge] = pb[t + 1]
            fields[r, node, 3 - edge] = (pb[t + 1] + int(rng.integers(1, k))) % k

        # Terminal B: guarantee ans_B != ans_A
        end_b = pb[depth - 1]
        fields[r, end_b, 3] = 1
        valid_b = [u for u in range(8) if int(z42[u, gb]) != ga]
        fields[r, end_b, 0] = int(valid_b[int(rng.integers(len(valid_b)))])

    tr_a, ln_a, ans_a = interpret_ec2(fields, start, tab_a, br_a)
    tr_b, ln_b, ans_b = interpret_ec2(fields, start, tab_b, br_b)
    if not (
        (ln_a == depth).all()
        and (ln_b == depth).all()
        and np.array_equal(tr_a[:, :2], tr_b[:, :2])
        and (tr_a[:, 2] != tr_b[:, 2]).all()
        and (tr_a[:, depth - 1] != tr_b[:, depth - 1]).all()
        and (ans_a != ans_b).all()
    ):
        raise ValueError("cf-algebra-route invariant violated")
    return EC2Batch(
        node_ids,
        op_ids,
        fields,
        start,
        tab_a,
        br_a,
        tr_a,
        ln_a,
        ans_a,
        tab_b,
        br_b,
        tr_b,
        ln_b,
        ans_b,
    )


def generate_cf_branch_only(seed, size, k, depth):
    """Hold Q8 transition table fixed; swap only branch_map b -> 1-b (d=2..8, K=16)."""
    if depth < 2 or 2 * depth - 1 > k:
        raise ValueError("cf-branch-only requires depth >= 2 and 2*depth - 1 <= k")
    rng = np.random.default_rng(seed)
    q8 = order8_groups()["Q8"]
    ba = BALANCED_NONHOM_BRANCH
    bb = 1 - ba
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(size)])
    op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(size)])
    tab_a = np.stack([_permute_ops(q8, rng.permutation(8)) for _ in range(size)])
    tab_b = tab_a.copy()
    br_a = np.broadcast_to(ba, (size, 8)).copy()
    br_b = np.broadcast_to(bb, (size, 8)).copy()

    fields = np.empty((size, k, 4), dtype=np.int64)
    fields[:, :, 0] = rng.integers(8, size=(size, k))
    fields[:, :, 1] = rng.integers(k, size=(size, k))
    fields[:, :, 2] = (fields[:, :, 1] + rng.integers(1, k, size=(size, k))) % k
    fields[:, :, 3] = rng.random((size, k)) < 0.2
    start = np.empty(size, dtype=np.int64)

    for r in range(size):
        perm = rng.permutation(k)
        s0 = int(perm[0])
        pa = [s0] + [int(x) for x in perm[1:depth]]
        pb = [s0] + [int(x) for x in perm[depth : 2 * depth - 1]]
        start[r] = s0
        g0 = int(tab_a[r, fields[r, s0, 0], 0])
        fields[r, s0, 3] = 0
        fields[r, s0, 1 + int(ba[g0])] = pa[1]
        fields[r, s0, 1 + int(bb[g0])] = pb[1]
        ga, gb = g0, g0
        for t in range(1, depth):
            node = pa[t]
            ga = int(tab_a[r, fields[r, node, 0], ga])
            fields[r, node, 3] = int(t == depth - 1)
            if t < depth - 1:
                edge = 1 + int(ba[ga])
                fields[r, node, edge] = pa[t + 1]
                fields[r, node, 3 - edge] = (pa[t + 1] + int(rng.integers(1, k))) % k
        for t in range(1, depth - 1):
            node = pb[t]
            gb = int(tab_b[r, fields[r, node, 0], gb])
            fields[r, node, 3] = 0
            edge = 1 + int(bb[gb])
            fields[r, node, edge] = pb[t + 1]
            fields[r, node, 3 - edge] = (pb[t + 1] + int(rng.integers(1, k))) % k
        end_b = pb[depth - 1]
        fields[r, end_b, 3] = 1
        valid_b = [u for u in range(8) if int(tab_b[r, u, gb]) != ga]
        fields[r, end_b, 0] = int(valid_b[int(rng.integers(len(valid_b)))])

    tr_a, ln_a, ans_a = interpret_ec2(fields, start, tab_a, br_a)
    tr_b, ln_b, ans_b = interpret_ec2(fields, start, tab_b, br_b)
    if not (
        (ln_a == depth).all()
        and (ln_b == depth).all()
        and (tr_a[:, 1] != tr_b[:, 1]).all()
        and (ans_a != ans_b).all()
    ):
        raise ValueError("cf-branch-only invariant violated")
    return EC2Batch(
        node_ids,
        op_ids,
        fields,
        start,
        tab_a,
        br_a,
        tr_a,
        ln_a,
        ans_a,
        tab_b,
        br_b,
        tr_b,
        ln_b,
        ans_b,
    )


def build_graph_tensors(b, device):
    nd = node_dictionary()
    od = op_dictionary()
    keys = nd[b.node_ids]
    row = np.arange(len(keys))
    op_slot, left, right, halt = b.fields.transpose(2, 0, 1)
    op_keys = od[b.op_ids[row[:, None], op_slot]]
    payload = np.concatenate(
        (
            keys[row[:, None], left],
            keys[row[:, None], right],
            op_keys,
            halt[..., None].astype(np.float32),
        ),
        axis=-1,
    )
    start_q = keys[row, b.start]
    return (
        torch.as_tensor(keys, device=device),
        torch.as_tensor(payload, device=device),
        torch.as_tensor(start_q, device=device),
    )


def build_op_payload(b, tables, branches, device):
    """Build (op_keys[B,8,12], vals_8x8[B,8,8,9]) where vals[b, s, u] = [onehot(T(u,s)), br]."""
    op_keys = op_dictionary()[b.op_ids]  # (B, 8, 12)
    # tables is (B, u, s); transpose to (B, s, u) so row index is 8*s + u
    next_s = tables.transpose(0, 2, 1)  # (B, 8, 8)
    bsz = len(b.start)
    eye8 = np.eye(8, dtype=np.float32)
    oh = eye8[next_s]  # (B, 8, 8, 8)
    br = branches[np.arange(bsz)[:, None, None], next_s].astype(np.float32)[..., None]
    vals = np.concatenate((oh, br), axis=-1)  # (B, 8, 8, 9)
    return torch.as_tensor(op_keys, device=device), torch.as_tensor(vals, device=device)


def store_graph(keys, vals, mem_mode):
    if mem_mode == "slot":
        return keys, vals, None
    if mem_mode != "m8b":
        raise ValueError(mem_mode)
    m, _, active, ids = streaming_protected_writes(keys, vals, "dual", r_max=keys.size(1))
    if not active.all() or not (ids == torch.arange(keys.size(1), device=keys.device)).all():
        raise ValueError("graph m8b build failed")
    return keys, None, m


def store_op_cartridge(op_keys, vals_8x8, op_mode):
    """Build certified M_op cartridge; return (bank_tuple, build_s, cert_s)."""
    device = op_keys.device.type
    bsz = op_keys.size(0)
    if op_mode == "slot-factored":
        _sync(device)
        t0 = perf_counter()
        bank = ("slot-factored", op_keys, vals_8x8, {})
        _sync(device)
        return bank, perf_counter() - t0, 0.0
    eye8 = torch.eye(8, device=op_keys.device, dtype=op_keys.dtype)
    if op_mode == "slot-dense":
        _sync(device)
        t0 = perf_counter()
        k_kron = torch.einsum("si,buj->bsuij", eye8, op_keys).reshape(bsz, 64, 8 * OP_WIDTH)
        v_flat = vals_8x8.reshape(bsz, 64, 9)
        bank = ("slot-dense", k_kron, v_flat, {})
        _sync(device)
        return bank, perf_counter() - t0, 0.0
    if op_mode != "m8b":
        raise ValueError(op_mode)
    _sync(device)
    t0 = perf_counter()
    k_kron = torch.einsum("si,buj->bsuij", eye8, op_keys).reshape(bsz, 64, 8 * OP_WIDTH)
    v_flat = vals_8x8.reshape(bsz, 64, 9)
    m, _, active, ids = streaming_protected_writes(k_kron, v_flat, "dual", r_max=64)
    _sync(device)
    build_s = perf_counter() - t0

    t1 = perf_counter()
    expected_ids = torch.arange(64, device=op_keys.device)
    all_active = bool(active.all().item())
    ids_exact = bool((ids == expected_ids).all().item())
    if not all_active or not ids_exact:
        raise ValueError("m8b cartridge failed active/id certification")
    rec = k_kron @ m
    max_err = float((rec - v_flat).abs().max().item())
    if not math.isfinite(max_err) or max_err < 0.0 or max_err >= 1e-4:
        raise ValueError(f"m8b cartridge recall certification failed: max_err={max_err}")
    svals = torch.linalg.svdvals(op_keys)
    max_cond = float((svals[:, 0] / svals[:, -1].clamp(min=1e-12)).max().item())
    if not math.isfinite(max_cond) or max_cond <= 0.0:
        raise ValueError(f"m8b cartridge condition certification failed: max_cond={max_cond}")
    _sync(device)
    cert_s = perf_counter() - t1
    cert = {
        "max_abs_err": max_err,
        "max_cond": max_cond,
        "all_active": all_active,
        "ids_exact": ids_exact,
    }
    return ("m8b", m, None, cert), build_s, cert_s


def read_op_cartridge(op_bank, s_q, op_q, training):
    mode, a, b, _ = op_bank
    bsz = op_q.size(0)
    rows = torch.arange(bsz, device=op_q.device)
    if mode == "m8b":
        q_op = torch.einsum("bs,bj->bsj", s_q, op_q).reshape(bsz, 8 * OP_WIDTH)
        return (q_op[:, None] @ a).squeeze(1)
    if mode == "slot-factored":
        # a = op_keys (B, 8, 12), b = vals_8x8 (B, 8, 8, 9)
        scores_u = (op_q[:, None] @ a.transpose(1, 2)).squeeze(1)  # (B, 8)
        if training:
            u_w = hard_select(8 * scores_u, True)
            return torch.einsum("bs,bu,bsuv->bv", s_q, u_w, b)
        scores = (s_q[:, :, None] * scores_u[:, None, :]).reshape(bsz, 64)
        idx = scores.argmax(-1)
        return b.reshape(bsz, 64, 9)[rows, idx]
    if mode == "slot-dense":
        q_op = torch.einsum("bs,bj->bsj", s_q, op_q).reshape(bsz, 8 * OP_WIDTH)
        scores = (q_op[:, None] @ a.transpose(1, 2)).squeeze(1)
        return b[rows, scores.argmax(-1)]
    raise ValueError(mode)


class EC2Trace(NamedTuple):
    raw_h: torch.Tensor
    raw_logits: torch.Tensor
    raw_halt_logits: torch.Tensor
    branch_logits: torch.Tensor
    address: torch.Tensor


class ProgrammableCayleyCore(nn.Module):
    """324-param latent executor reading 64-record Cayley transition cartridges M_op."""

    def __init__(self):
        super().__init__()
        self.register_buffer("start", torch.tensor([1.0, 0.0, 1.0, 0.0]).repeat(3) / math.sqrt(6))
        self.query_proj = nn.Linear(12, 8)
        self.state_embed = nn.Linear(8, 12, bias=False)
        self.decoder = c3.CosineHead(12, 8, bias=False)
        self.branch_head = nn.Linear(13, 1)
        self.halt_head = nn.Linear(13, 1)

    def forward(self, graph_bank, op_bank, start_q):
        g_keys, g_raw, g_m = graph_bank
        query = start_q
        h = self.start.expand(len(query), -1)
        rows = torch.arange(len(query), device=query.device)
        out = []
        for _ in range(cap(g_keys.size(1))):
            addr = (query[:, None] @ g_keys.transpose(1, 2)).squeeze(1)
            if g_raw is not None and not self.training:
                payload = g_raw[rows, addr.argmax(-1)]
            elif g_raw is not None:
                payload = (hard_select(8 * addr, True)[:, None] @ g_raw).squeeze(1)
            else:
                payload = (query[:, None] @ g_m).squeeze(1)
            left, right, op_q, halt = payload.split([WIDTH, WIDTH, OP_WIDTH, 1], -1)
            if g_m is not None:
                op_q = F.normalize(op_q, dim=1, eps=1e-6)
            s_q = hard_select(self.query_proj(h), self.training)
            val = read_op_cartridge(op_bank, s_q, op_q, self.training)
            next_s, br_read = val.split([8, 1], -1)
            h = F.normalize(self.state_embed(next_s), dim=-1, eps=1e-6)
            logits = self.decoder(h)
            gate = self.branch_head(torch.cat((br_read, h), 1))[:, 0]
            stop = self.halt_head(torch.cat((halt, h), 1))[:, 0]
            select = bit(gate, self.training)[:, None]
            query = left * (1 - select) + right * select
            if g_m is not None:
                query = F.normalize(query, dim=1, eps=1e-6)
            out.append((h, logits, stop, gate, unique(addr)))
        hs, ls, ss, gs, addrs = (torch.stack(p, 1) for p in zip(*out, strict=True))
        return EC2Trace(hs, ls, ss, gs, addrs)


class GRUCayleyCore(nn.Module):
    """Width-12 classical GRU control (1,020 params) reading identical M_graph and M_op."""

    def __init__(self):
        super().__init__()
        self.register_buffer("start", torch.tensor([1.0, 0.0, 1.0, 0.0]).repeat(3) / math.sqrt(6))
        self.query_proj = nn.Linear(12, 8)
        self.gru = nn.GRUCell(8, 12)
        self.decoder = c3.CosineHead(12, 8, bias=False)
        self.branch_head = nn.Linear(13, 1)
        self.halt_head = nn.Linear(13, 1)

    def forward(self, graph_bank, op_bank, start_q):
        g_keys, g_raw, g_m = graph_bank
        query = start_q
        h = self.start.expand(len(query), -1)
        rows = torch.arange(len(query), device=query.device)
        out = []
        for _ in range(cap(g_keys.size(1))):
            addr = (query[:, None] @ g_keys.transpose(1, 2)).squeeze(1)
            if g_raw is not None and not self.training:
                payload = g_raw[rows, addr.argmax(-1)]
            elif g_raw is not None:
                payload = (hard_select(8 * addr, True)[:, None] @ g_raw).squeeze(1)
            else:
                payload = (query[:, None] @ g_m).squeeze(1)
            left, right, op_q, halt = payload.split([WIDTH, WIDTH, OP_WIDTH, 1], -1)
            if g_m is not None:
                op_q = F.normalize(op_q, dim=1, eps=1e-6)
            s_q = hard_select(self.query_proj(h), self.training)
            val = read_op_cartridge(op_bank, s_q, op_q, self.training)
            next_s, br_read = val.split([8, 1], -1)
            h = self.gru(next_s, h)
            logits = self.decoder(h)
            gate = self.branch_head(torch.cat((br_read, h), 1))[:, 0]
            stop = self.halt_head(torch.cat((halt, h), 1))[:, 0]
            select = bit(gate, self.training)[:, None]
            query = left * (1 - select) + right * select
            if g_m is not None:
                query = F.normalize(query, dim=1, eps=1e-6)
            out.append((h, logits, stop, gate, unique(addr)))
        hs, ls, ss, gs, addrs = (torch.stack(p, 1) for p in zip(*out, strict=True))
        return EC2Trace(hs, ls, ss, gs, addrs)


def ec2_decision(tr):
    stops = tr.raw_halt_logits >= 0
    miss = ~stops.any(1)
    t = torch.where(miss, stops.size(1) - 1, stops.int().argmax(1))
    rows = torch.arange(len(t), device=t.device)
    return t + 1, miss, unique(tr.raw_logits[rows, t])


def prefix_labels(b, device):
    depth = int(b.lengths_a.max())
    path = b.route_a[:, :depth]
    bsz = len(path)
    op_slot = b.fields[np.arange(bsz)[:, None], path.clip(min=0), 0]
    state = np.zeros(bsz, dtype=np.int64)
    branches = []
    for t in range(depth):
        state = b.table_a[np.arange(bsz), op_slot[:, t], state]
        branches.append(b.branch_a[np.arange(bsz), state])
    end = np.arange(1, depth + 1)[None, :] == b.lengths_a[:, None]
    return {
        "addr": torch.as_tensor(path, device=device),
        "branch": torch.as_tensor(np.stack(branches, 1), device=device),
        "halt": torch.as_tensor(end, device=device),
    }


def train_step(model, b, arm, step, steps, device):
    g_keys, g_pay, start_q = build_graph_tensors(b, device)
    op_keys, op_vals = build_op_payload(b, b.table_a, b.branch_a, device)
    g_bank = store_graph(g_keys, g_pay, "slot")
    o_bank, _, _ = store_op_cartridge(op_keys, op_vals, "slot-factored")
    target = torch.as_tensor(b.answer_a, device=device)
    tr = model(g_bank, o_bank, start_q)
    if arm == "cayley-A":
        return objective(E1Trace(tr.raw_logits, tr.raw_halt_logits, None), target)
    y = prefix_labels(b, device)
    d = y["addr"].shape[1]
    valid = (tr.address[:, :d] == y["addr"]).int().cumprod(1).bool() & (y["addr"] >= 0)
    br_mask = valid & ~y["halt"]
    br_bce = F.binary_cross_entropy_with_logits(
        tr.branch_logits[:, :d], y["branch"].float(), reduction="none"
    )
    ht_bce = F.binary_cross_entropy_with_logits(
        tr.raw_halt_logits[:, :d], y["halt"].float(), reduction="none"
    )
    loss = (br_bce * br_mask).sum() / br_mask.sum().clamp(min=1) + (
        ht_bce * valid
    ).sum() / valid.sum().clamp(min=1)
    if step >= steps // 5:
        loss = loss + objective(E1Trace(tr.raw_logits, tr.raw_halt_logits, None), target)
    return loss


def fit_model(model, arm, seed, steps, size, device, progress):
    opt = optimizer(model)
    model.train()
    seals = []
    group_only = arm == "group-only-B"
    for i in range(steps):
        b = generate_training_batch(seed, i, size=size, k=12, group_only=group_only)
        seals.append(digest_batch(b))
        opt.zero_grad(set_to_none=True)
        lr = learning_rate(i, steps)
        opt.param_groups[0]["lr"] = lr
        loss = train_step(model, b, arm, i, steps, device)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
        )
        opt.step()
        if i % 50 == 0 or i + 1 == steps:
            row = {
                "step": i + 1,
                "loss": float(loss.item()),
                "grad": float(norm.item()),
                "lr": float(lr),
            }
            progress(row)
    return {
        "order": hashlib.sha256(b"".join(seals)).hexdigest(),
        "multiset": hashlib.sha256(b"".join(sorted(seals))).hexdigest(),
    }


def score_single(tr, route_gt, lengths_gt, answer_gt):
    if not (tr.raw_logits.isfinite().all() and tr.raw_halt_logits.isfinite().all()):
        raise ValueError("nonfinite eval trace")
    device = tr.address.device
    step, miss, pred = ec2_decision(tr)
    d = route_gt.shape[1]
    t = torch.arange(d, device=device)[None, :]
    ln = torch.as_tensor(lengths_gt, device=device)
    ans = torch.as_tensor(answer_gt, device=device)
    rgt = torch.as_tensor(route_gt, device=device)
    pos = t < ln[:, None]
    seen = pos & (t < step[:, None])
    route_ok = ((seen & (tr.address[:, :d] == rgt)) | ~pos).all(1)
    stop_ok = (step == ln) & ~miss
    ans_ok = pred == ans
    joint = ans_ok & route_ok & stop_ok
    decisions = torch.stack(
        (pred, step, miss.long(), route_ok.long(), stop_ok.long(), joint.long()), dim=1
    )
    return (
        {
            "n": len(lengths_gt),
            "answer": int(ans_ok.sum()),
            "route": int(route_ok.sum()),
            "stop": int(stop_ok.sum()),
            "joint": int(joint.sum()),
            "early": int((step < ln).sum()),
            "late": int((step > ln).sum()),
            "cap_miss": int(miss.sum()),
        },
        decisions.cpu().numpy(),
        tr.address.to(torch.int8).cpu().numpy(),
    )


def recompute_metrics_from_decisions(dec, addr, route_gt, lengths_gt, answer_gt, k_graph):
    """Re-derive every metric from validated raw (pred, step, miss, addr) arrays."""
    n = len(lengths_gt)
    cap_val = cap(k_graph)
    if dec.ndim != 2 or dec.shape != (n, 6):
        raise ValueError(f"invalid decision shape {dec.shape}, expected {(n, 6)}")
    if addr.ndim != 2 or addr.shape != (n, cap_val):
        raise ValueError(f"invalid address shape {addr.shape}, expected {(n, cap_val)}")
    if not np.issubdtype(dec.dtype, np.integer):
        raise ValueError(f"non-integer decision dtype {dec.dtype}")
    if not np.issubdtype(addr.dtype, np.integer):
        raise ValueError(f"non-integer address dtype {addr.dtype}")

    pred_raw = dec[:, 0]
    step_raw = dec[:, 1]
    miss_raw = dec[:, 2]
    if not ((pred_raw >= -1).all() and (pred_raw <= 7).all()):
        raise ValueError("pred out of valid range -1..7")
    if not ((step_raw >= 1).all() and (step_raw <= cap_val).all()):
        raise ValueError(f"step out of valid range 1..{cap_val}")
    if not ((miss_raw == 0) | (miss_raw == 1)).all():
        raise ValueError("miss must be binary 0 or 1")
    if not (step_raw[miss_raw == 1] == cap_val).all():
        raise ValueError("cap miss=1 requires step == cap")
    if not ((addr >= -1).all() and (addr < k_graph).all()):
        raise ValueError(f"address out of valid range -1..{k_graph - 1}")

    pred = pred_raw.astype(np.int64)
    step = step_raw.astype(np.int64)
    miss = miss_raw.astype(bool)
    addr_i = addr.astype(np.int64)
    d = route_gt.shape[1]
    t = np.arange(d, dtype=np.int64)[None, :]
    pos = t < lengths_gt[:, None]
    seen = pos & (t < step[:, None])
    route_ok = ((seen & (addr_i[:, :d] == route_gt)) | ~pos).all(axis=1)
    stop_ok = (step == lengths_gt) & ~miss
    ans_ok = pred == answer_gt
    joint = ans_ok & route_ok & stop_ok
    if not (
        np.array_equal(dec[:, 3], route_ok.astype(np.int64))
        and np.array_equal(dec[:, 4], stop_ok.astype(np.int64))
        and np.array_equal(dec[:, 5], joint.astype(np.int64))
    ):
        raise ValueError("stored decision flags disagree with raw (pred, step, miss, addr)")
    return (
        {
            "n": n,
            "answer": int(ans_ok.sum()),
            "route": int(route_ok.sum()),
            "stop": int(stop_ok.sum()),
            "joint": int(joint.sum()),
            "early": int((step < lengths_gt).sum()),
            "late": int((step > lengths_gt).sum()),
            "cap_miss": int(miss.sum()),
        },
        joint,
    )


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def accounting_summary(model, k_graph=16):
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    core_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    g_m8b_mat = WIDTH * (2 * WIDTH + OP_WIDTH + 1) * 4  # 20,928 B
    g_m8b_ret_keys = k_graph * WIDTH * 4  # 3,072 B at K=16
    return {
        "trainable_params": n_params,
        "core_bytes": core_bytes,
        "graph_m8b_matrix_bytes": g_m8b_mat,
        "graph_m8b_retained_keys_bytes": g_m8b_ret_keys,
        "graph_m8b_total_live_bytes": g_m8b_mat + g_m8b_ret_keys,
        "graph_slot_bytes": k_graph * (WIDTH + 2 * WIDTH + OP_WIDTH + 1) * 4,
        "op_m8b_bytes": (8 * OP_WIDTH) * 9 * 4,  # 3,456 B
        "op_slot_factored_bytes": (8 * OP_WIDTH + 64 * 9) * 4,  # 2,688 B
        "op_slot_dense_bytes": 64 * (8 * OP_WIDTH + 9) * 4,  # 26,880 B
        "op_obs_indexed_bytes": 8 * OP_WIDTH * 4 + 64 + 8,  # 456 B
        "op_read_macs": {"m8b": 864, "slot_factored_macs_plus_prod": "96+64", "slot_dense": 6144},
    }


def evaluate_obs_indexed(b):
    """Same-observation deterministic nearest-key + packed table executor (no gold op index)."""
    nd = node_dictionary()
    od = op_dictionary()
    g_keys = nd[b.node_ids]  # (B, K, 48)
    row = np.arange(len(g_keys))
    op_slot, left, right, halt = b.fields.transpose(2, 0, 1)
    op_k_payload = od[b.op_ids[row[:, None], op_slot]]
    left_v = g_keys[row[:, None], left]
    right_v = g_keys[row[:, None], right]
    start_q = g_keys[row, b.start]
    op_keys = od[b.op_ids]  # (B, 8, 12)

    def run_one(tables, branches, route_gt, lengths_gt, answer_gt):
        bsz, k_len = b.node_ids.shape
        t0 = perf_counter()
        tab_u8 = tables.astype(np.uint8)
        br_u8 = branches.astype(np.uint8)
        swap_s = perf_counter() - t0

        t0 = perf_counter()
        query = start_q.copy()
        state = np.zeros(bsz, dtype=np.int64)
        stopped = np.zeros(bsz, dtype=bool)
        steps = np.zeros(bsz, dtype=np.int64)
        visited = np.full((bsz, cap(k_len)), -1, dtype=np.int64)
        for t in range(cap(k_len)):
            alive = np.flatnonzero(~stopped)
            if not len(alive):
                break
            scores = np.einsum("bi,bki->bk", query[alive], g_keys[alive])
            pc = scores.argmax(axis=1)
            visited[alive, t] = pc
            oq = op_k_payload[alive, pc]
            op_scores = np.einsum("bi,bui->bu", oq, op_keys[alive])
            u_hat = op_scores.argmax(axis=1)
            state[alive] = tab_u8[alive, u_hat, state[alive]]
            br = br_u8[alive, state[alive]]
            query[alive] = np.where(br[:, None] == 1, right_v[alive, pc], left_v[alive, pc])
            done = halt[alive, pc] == 1
            hit = alive[done]
            stopped[hit] = True
            steps[hit] = t + 1
        fwd_s = perf_counter() - t0
        ok = (
            stopped
            & (steps == lengths_gt)
            & (state == answer_gt)
            & (visited == route_gt).all(axis=1)
        )
        return int(ok.sum()), ok, swap_s, fwd_s

    aj, ok_a, pk_a, fw_a = run_one(b.table_a, b.branch_a, b.route_a, b.lengths_a, b.answer_a)
    res = {
        "n": len(b.start),
        "a_joint": aj,
        "table_pack_a_s": pk_a,
        "forward_a_s": fw_a,
        "excludes_graph_key_prep": True,
    }
    if b.table_b is not None:
        bj, ok_b, pk_b, fw_b = run_one(b.table_b, b.branch_b, b.route_b, b.lengths_b, b.answer_b)
        res.update(
            b_joint=bj,
            pair_joint=int((ok_a & ok_b).sum()),
            table_pack_b_s=pk_b,
            forward_b_s=fw_b,
        )
    return res


def indexed_check(b):
    tr_a, ln_a, ans_a = interpret_ec2(b.fields, b.start, b.table_a, b.branch_a)
    ok_a = int(
        ((tr_a == b.route_a).all(axis=1) & (ln_a == b.lengths_a) & (ans_a == b.answer_a)).sum()
    )
    res = {"n": len(b.start), "a_joint": ok_a}
    if b.table_b is not None:
        tr_b, ln_b, ans_b = interpret_ec2(b.fields, b.start, b.table_b, b.branch_b)
        ok_b = int(
            ((tr_b == b.route_b).all(axis=1) & (ln_b == b.lengths_b) & (ans_b == b.answer_b)).sum()
        )
        res["b_joint"] = ok_b
        res["pair_joint"] = min(ok_a, ok_b)
    return res


@torch.no_grad()
def evaluate_panel(
    model,
    b,
    graph_mode,
    op_mode,
    device,
    *,
    wrong_table_seed=None,
    prebuilt_graph=None,
):
    """Evaluate frozen model with itemized prep, build/swap, certification, and forward times."""
    model.eval()
    if prebuilt_graph is not None:
        g_bank, start_q, graph_prep_s, graph_build_s = prebuilt_graph
    else:
        _sync(device)
        t0 = perf_counter()
        g_keys, g_pay, start_q = build_graph_tensors(b, device)
        _sync(device)
        graph_prep_s = perf_counter() - t0
        t0 = perf_counter()
        g_bank = store_graph(g_keys, g_pay, graph_mode)
        _sync(device)
        graph_build_s = perf_counter() - t0

    if wrong_table_seed is not None:
        rng = np.random.default_rng(wrong_table_seed)
        ltest = nonassoc_loop_splits()["test"]
        n_items = len(b.start)
        tab_a = np.stack(
            [
                _permute_ops(ltest[int(rng.integers(len(ltest)))], rng.permutation(8))
                for _ in range(n_items)
            ]
        )
        tab_b = (
            np.stack(
                [
                    _permute_ops(ltest[int(rng.integers(len(ltest)))], rng.permutation(8))
                    for _ in range(n_items)
                ]
            )
            if b.table_b is not None
            else None
        )
    else:
        tab_a, tab_b = b.table_a, b.table_b

    _sync(device)
    t0 = perf_counter()
    o_keys_a, o_vals_a = build_op_payload(b, tab_a, b.branch_a, device)
    _sync(device)
    op_prep_a_s = perf_counter() - t0
    o_bank_a, op_build_a_s, op_cert_a_s = store_op_cartridge(o_keys_a, o_vals_a, op_mode)

    _sync(device)
    t0 = perf_counter()
    tr_a = model(g_bank, o_bank_a, start_q)
    _sync(device)
    fwd_a_s = perf_counter() - t0

    met_a, dec_a, addr_a = score_single(tr_a, b.route_a, b.lengths_a, b.answer_a)
    out = {
        "a": met_a,
        "graph_prep_s": graph_prep_s,
        "graph_build_s": graph_build_s,
        "op_prep_a_s": op_prep_a_s,
        "op_build_a_s": op_build_a_s,
        "op_cert_a_s": op_cert_a_s,
        "forward_a_s": fwd_a_s,
        "cert_a": o_bank_a[3],
    }
    arrays = {"dec_a": dec_a, "addr_a": addr_a}

    if b.table_b is not None:
        _sync(device)
        t0 = perf_counter()
        o_keys_b, o_vals_b = build_op_payload(b, tab_b, b.branch_b, device)
        _sync(device)
        op_prep_swap_s = perf_counter() - t0
        o_bank_b, op_swap_s, op_cert_b_s = store_op_cartridge(o_keys_b, o_vals_b, op_mode)

        _sync(device)
        t0 = perf_counter()
        tr_b = model(g_bank, o_bank_b, start_q)
        _sync(device)
        fwd_b_s = perf_counter() - t0

        met_b, dec_b, addr_b = score_single(tr_b, b.route_b, b.lengths_b, b.answer_b)
        pair_joint = int(((dec_a[:, 5] == 1) & (dec_b[:, 5] == 1)).sum())
        out.update(
            b=met_b,
            pair_joint=pair_joint,
            op_prep_swap_s=op_prep_swap_s,
            op_swap_s=op_swap_s,
            op_cert_b_s=op_cert_b_s,
            forward_b_s=fwd_b_s,
            cert_b=o_bank_b[3],
        )
        arrays["dec_b"] = dec_b
        arrays["addr_b"] = addr_b
    return out, arrays
