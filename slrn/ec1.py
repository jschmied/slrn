"""E-C Phase 1 Stage 1 (I-028): swappable D4 operation memory and counterfactual execution."""

import hashlib
import itertools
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
from data.e1 import WIDTH, cap, permutation_table
from data.e1 import dictionary as node_dictionary

from . import c3
from .c3_fit import learning_rate, optimizer
from .e1 import Trace as E1Trace
from .e1 import objective
from .m8b import streaming_protected_writes
from .routing import Controller, bit, hard_select, unique

SEEDS = (891301, 891302, 891303, 891304)
KS = (8, 12, 16)
LONG_STEPS = 12000
SMOKE_STEPS = 8
BATCH = 96
IDENTITY_TABLE = (0, 1, 2, 3, 4, 5, 6, 7)
ARMS = ("prog-B", "prog-A", "weights-baked")


@lru_cache
def op_dictionary():
    """Disjoint 512 train / 512 novel test unit op keys in R^48 (indices 0..7 = E_0..E_7)."""
    x = np.random.default_rng(103802).standard_normal((1024, WIDTH))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32)


@lru_cache
def d4_cayley_matrices():
    """Flattened 8x8 left-multiplication permutation matrices P(g) for g in D4."""
    mats = np.zeros((8, 8, 8), dtype=np.float32)
    for g in range(8):
        for s in range(8):
            mats[g, int(multiply(g, s, 4)), s] = 1.0
    return mats.reshape(8, 64)


@lru_cache
def table_splits():
    """Deterministically partition all 8! = 40,320 D4 op-ID tables into train/val/test."""
    train, val, test = [], [], []
    for sigma in itertools.permutations(range(8)):
        if sigma == IDENTITY_TABLE:
            train.append(sigma)
            continue
        bucket = hashlib.sha256(bytes(sigma)).digest()[0] % 5
        if bucket < 3:
            train.append(sigma)
        elif bucket == 3:
            val.append(sigma)
        else:
            test.append(sigma)
    return {
        "train": np.array(train, dtype=np.int64),
        "val": np.array(val, dtype=np.int64),
        "test": np.array(test, dtype=np.int64),
        "test_set": set(test),
    }


@lru_cache
def _parity_preserving_derangements():
    """Parity-preserving derangements of {0..7}, excluding right-multiplications x -> x * r^k."""
    evens = [0, 2, 4, 6]
    odds = [1, 3, 5, 7]
    ed = [
        p
        for p in itertools.permutations(evens)
        if all(a != b for a, b in zip(evens, p, strict=True))
    ]
    od = [
        p
        for p in itertools.permutations(odds)
        if all(a != b for a, b in zip(odds, p, strict=True))
    ]
    right_muls = {tuple(int(multiply(x, c, 4)) for x in range(8)) for c in (2, 4, 6)}
    out = []
    for pe in ed:
        for po in od:
            tau = [0] * 8
            for k, v in zip(evens, pe, strict=True):
                tau[k] = v
            for k, v in zip(odds, po, strict=True):
                tau[k] = v
            t = tuple(tau)
            if t not in right_muls:
                out.append(t)
    return tuple(out)


@lru_cache
def _parity_flipping_bijections():
    """All 4! x 4! = 576 bijections swapping even and odd elements."""
    evens = [0, 2, 4, 6]
    odds = [1, 3, 5, 7]
    out = []
    for pe in itertools.permutations(odds):
        for po in itertools.permutations(evens):
            tau = [0] * 8
            for k, v in zip(evens, pe, strict=True):
                tau[k] = v
            for k, v in zip(odds, po, strict=True):
                tau[k] = v
            out.append(tuple(tau))
    return tuple(out)


@lru_cache
def _midfork_bijections():
    """Bijections preserving parity on {0,1,4,5} and flipping parity on {2,3,6,7}."""
    out = []
    for pe_keep in itertools.permutations((0, 4)):
        for po_keep in itertools.permutations((1, 5)):
            for pe_flip in itertools.permutations((3, 7)):
                for po_flip in itertools.permutations((2, 6)):
                    tau = [0] * 8
                    tau[0], tau[4] = pe_keep
                    tau[1], tau[5] = po_keep
                    tau[2], tau[6] = pe_flip
                    tau[3], tau[7] = po_flip
                    if all(tau[i] != i for i in range(8)):
                        out.append(tuple(tau))
    return tuple(out)


def _sample_cf_pair(rng, transforms, base_table=None):
    splits = table_splits()
    test_arr = splits["test"]
    test_set = splits["test_set"]
    t_idx = rng.permutation(len(transforms))
    if base_table is not None:
        for i in t_idx:
            tau = transforms[int(i)]
            tb = tuple(tau[g] for g in base_table)
            if tb in test_set:
                return base_table, tb
        raise ValueError("no counterfactual partner in test split")
    for _ in range(256):
        ta = tuple(int(x) for x in test_arr[int(rng.integers(len(test_arr)))])
        for i in t_idx:
            tau = transforms[int(i)]
            tb = tuple(tau[g] for g in ta)
            if tb in test_set:
                return ta, tb
    raise ValueError("failed to sample held-out counterfactual pair")


@dataclass(frozen=True)
class EC1Batch:
    node_ids: np.ndarray  # (B, K)
    op_ids: np.ndarray  # (B, 8)
    fields: np.ndarray  # (B, K, 4): op_slot, left, right, halt
    start: np.ndarray  # (B,)
    table_a: np.ndarray  # (B, 8)
    route_a: np.ndarray  # (B, cap(K))
    lengths_a: np.ndarray  # (B,)
    answer_a: np.ndarray  # (B,)
    table_b: np.ndarray | None = None
    route_b: np.ndarray | None = None
    lengths_b: np.ndarray | None = None
    answer_b: np.ndarray | None = None


def digest_batch(b):
    h = hashlib.sha256()
    fields_a = (
        "node_ids",
        "op_ids",
        "fields",
        "start",
        "table_a",
        "route_a",
        "lengths_a",
        "answer_a",
    )
    for name in fields_a:
        h.update(getattr(b, name).tobytes())
    if b.table_b is not None:
        for name in ("table_b", "route_b", "lengths_b", "answer_b"):
            h.update(getattr(b, name).tobytes())
    return h.digest()


def interpret_ec1(fields, start, tables):
    """Independent indexed interpreter using permutation_table(4). Execute op before HALT."""
    b, k, _ = fields.shape
    ptab = permutation_table(4)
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
        raise ValueError("invalid ec1 graph")
    trace = np.full((b, cap(k)), -1, dtype=np.int64)
    groups = np.full((b, cap(k)), -1, dtype=np.int64)
    g = np.zeros(b, dtype=np.int64)
    lengths = np.zeros_like(g)
    pc = start.copy()
    for t in range(cap(k)):
        rows = np.flatnonzero(lengths == 0)
        if not len(rows):
            break
        trace[rows, t] = pc[rows]
        slot, a, c, stop = fields[rows, pc[rows]].T
        elem = tables[rows, slot]
        g[rows] = ptab[elem, g[rows]]
        groups[rows, t] = g[rows]
        pc[rows] = np.where(g[rows] % 2, c, a)
        lengths[rows[stop == 1]] = t + 1
    if not lengths.all():
        raise ValueError("ec1 graph did not halt by cap")
    return trace, lengths, g, groups


def _plant_single_paths(rng, k, lengths, tables):
    """Plant valid paths of given lengths under episode-specific D4 tables."""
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
        elem = tables[r, fields[r, node, 0]]
        g[r] = multiply(elem, g[r], 4)
        fields[r, node, 3] = lengths[r] == t + 1
        if t + 1 == max_d:
            break
        r2 = i[lengths > t + 1]
        node2, dest = path[r2, t], path[r2, t + 1]
        edge = 1 + g[r2] % 2
        fields[r2, node2, edge] = dest
        fields[r2, node2, 3 - edge] = (dest + rng.integers(1, k, size=len(r2))) % k
    start = path[:, 0].copy()
    path[np.arange(cap(k)) >= lengths[:, None]] = -1
    return fields, start, path, g


def generate_training_batch(seed, step, size=BATCH, k=12, fixed_identity=False):
    """Mixed d in {1, 2} training batch with per-example random train tables and keys."""
    rng = np.random.default_rng([seed, 9101, step])
    node_ids = np.stack([rng.choice(512, k, replace=False) for _ in range(size)])
    if fixed_identity:
        op_ids = np.broadcast_to(np.arange(8, dtype=np.int64), (size, 8)).copy()
        tables = np.broadcast_to(np.array(IDENTITY_TABLE, dtype=np.int64), (size, 8)).copy()
    else:
        tr_tables = table_splits()["train"]
        op_ids = np.stack([rng.choice(512, 8, replace=False) for _ in range(size)])
        tables = tr_tables[rng.integers(len(tr_tables), size=size)]
    lengths = np.where(np.arange(size) < size // 2, 1, 2).astype(np.int64)
    rng.shuffle(lengths)
    fields, start, path, g = _plant_single_paths(rng, k, lengths, tables)
    tr, ln, ans, _ = interpret_ec1(fields, start, tables)
    if not (np.array_equal(tr, path) and np.array_equal(ln, lengths) and np.array_equal(ans, g)):
        raise ValueError("training oracle disagreement")
    return EC1Batch(node_ids, op_ids, fields, start, tables, path, lengths, g)


def generate_heldout_swap(seed, size, k, depth):
    """Held-out whole tables + novel node keys + novel op keys at given (k, depth)."""
    rng = np.random.default_rng(seed)
    te_tables = table_splits()["test"]
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(size)])
    op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(size)])
    tables = te_tables[rng.integers(len(te_tables), size=size)]
    lengths = np.full(size, depth, dtype=np.int64)
    fields, start, path, g = _plant_single_paths(rng, k, lengths, tables)
    tr, ln, ans, _ = interpret_ec1(fields, start, tables)
    if not (np.array_equal(tr, path) and np.array_equal(ln, lengths) and np.array_equal(ans, g)):
        raise ValueError("heldout oracle disagreement")
    return EC1Batch(node_ids, op_ids, fields, start, tables, path, lengths, g)


def generate_cf_answer(seed, size, k, depth, *, familiar_ops=False):
    """Counterfactual answer swap on byte-identical graphs (same route, 100% ans_B != ans_A)."""
    rng = np.random.default_rng(seed)
    transforms = _parity_preserving_derangements()
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(size)])
    if familiar_ops:
        op_ids = np.broadcast_to(np.arange(8, dtype=np.int64), (size, 8)).copy()
        pairs = [_sample_cf_pair(rng, transforms, base_table=IDENTITY_TABLE) for _ in range(size)]
    else:
        op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(size)])
        pairs = [_sample_cf_pair(rng, transforms) for _ in range(size)]
    table_a = np.array([p[0] for p in pairs], dtype=np.int64)
    table_b = np.array([p[1] for p in pairs], dtype=np.int64)
    lengths = np.full(size, depth, dtype=np.int64)
    fields, start, path, _ = _plant_single_paths(rng, k, lengths, table_a)

    # Guarantee ans_B != ans_A at terminal node without altering any earlier branch parity.
    g_a = np.zeros(size, dtype=np.int64)
    g_b = np.zeros(size, dtype=np.int64)
    for t in range(depth - 1):
        slots = fields[np.arange(size), path[:, t], 0]
        g_a = multiply(table_a[np.arange(size), slots], g_a, 4)
        g_b = multiply(table_b[np.arange(size), slots], g_b, 4)
    for r in range(size):
        end_node = path[r, depth - 1]
        valid_slots = [
            s
            for s in range(8)
            if int(multiply(table_a[r, s], g_a[r], 4)) != int(multiply(table_b[r, s], g_b[r], 4))
        ]
        if not valid_slots:
            raise ValueError("no counterfactual terminal op")
        fields[r, end_node, 0] = int(valid_slots[int(rng.integers(len(valid_slots)))])

    tr_a, ln_a, ans_a, _ = interpret_ec1(fields, start, table_a)
    tr_b, ln_b, ans_b, _ = interpret_ec1(fields, start, table_b)
    if not (
        np.array_equal(tr_a, tr_b)
        and np.array_equal(ln_a, lengths)
        and np.array_equal(ln_b, lengths)
        and (ans_a != ans_b).all()
    ):
        raise ValueError("cf-answer invariant violated")
    return EC1Batch(
        node_ids, op_ids, fields, start, table_a, tr_a, ln_a, ans_a, table_b, tr_b, ln_b, ans_b
    )


def generate_cf_route(seed, size, k, depth, *, familiar_ops=False):
    """Counterfactual route+answer swap on identical graphs (route_B != route_A, ans_B != ans_A)."""
    if depth < 2 or 2 * depth - 1 > k:
        raise ValueError("cf-route requires 2 <= depth and 2*depth - 1 <= k")
    rng = np.random.default_rng(seed)
    transforms = _parity_flipping_bijections()
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(size)])
    if familiar_ops:
        op_ids = np.broadcast_to(np.arange(8, dtype=np.int64), (size, 8)).copy()
        pairs = [_sample_cf_pair(rng, transforms, base_table=IDENTITY_TABLE) for _ in range(size)]
    else:
        op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(size)])
        pairs = [_sample_cf_pair(rng, transforms) for _ in range(size)]
    table_a = np.array([p[0] for p in pairs], dtype=np.int64)
    table_b = np.array([p[1] for p in pairs], dtype=np.int64)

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
        op0 = int(fields[r, s0, 0])
        ga = int(table_a[r, op0])
        gb = int(table_b[r, op0])
        fields[r, s0, 3] = 0
        # Opposite parity at hop 0 splits onto disjoint paths pa[1] vs pb[1].
        fields[r, s0, 1 + (ga % 2)] = pa[1]
        fields[r, s0, 1 + (gb % 2)] = pb[1]
        # Walk path A
        for t in range(1, depth):
            node = pa[t]
            ga = int(multiply(table_a[r, fields[r, node, 0]], ga, 4))
            fields[r, node, 3] = int(t == depth - 1)
            if t < depth - 1:
                edge = 1 + (ga % 2)
                fields[r, node, edge] = pa[t + 1]
                fields[r, node, 3 - edge] = (pa[t + 1] + int(rng.integers(1, k))) % k
        # Walk path B
        for t in range(1, depth - 1):
            node = pb[t]
            gb = int(multiply(table_b[r, fields[r, node, 0]], gb, 4))
            fields[r, node, 3] = 0
            edge = 1 + (gb % 2)
            fields[r, node, edge] = pb[t + 1]
            fields[r, node, 3 - edge] = (pb[t + 1] + int(rng.integers(1, k))) % k
        # Choose terminal op on B so ans_B != ans_A.
        end_b = pb[depth - 1]
        fields[r, end_b, 3] = 1
        valid_b = [s for s in range(8) if int(multiply(table_b[r, s], gb, 4)) != ga]
        fields[r, end_b, 0] = int(valid_b[int(rng.integers(len(valid_b)))])

    tr_a, ln_a, ans_a, _ = interpret_ec1(fields, start, table_a)
    tr_b, ln_b, ans_b, _ = interpret_ec1(fields, start, table_b)
    if not (
        (ln_a == depth).all()
        and (ln_b == depth).all()
        and (tr_a[:, 1] != tr_b[:, 1]).all()
        and (tr_a[:, depth - 1] != tr_b[:, depth - 1]).all()
        and (ans_a != ans_b).all()
    ):
        raise ValueError("cf-route invariant violated")
    return EC1Batch(
        node_ids, op_ids, fields, start, table_a, tr_a, ln_a, ans_a, table_b, tr_b, ln_b, ans_b
    )


def generate_cf_midfork(seed, size, k=16):
    """d=3 counterfactual mid-fork: identical hop 0->1, opposite parity branch at hop 1->2."""
    rng = np.random.default_rng(seed)
    transforms = _midfork_bijections()
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(size)])
    op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(size)])
    pairs = [_sample_cf_pair(rng, transforms) for _ in range(size)]
    table_a = np.array([p[0] for p in pairs], dtype=np.int64)
    table_b = np.array([p[1] for p in pairs], dtype=np.int64)

    fields = np.empty((size, k, 4), dtype=np.int64)
    fields[:, :, 0] = rng.integers(8, size=(size, k))
    fields[:, :, 1] = rng.integers(k, size=(size, k))
    fields[:, :, 2] = (fields[:, :, 1] + rng.integers(1, k, size=(size, k))) % k
    fields[:, :, 3] = rng.random((size, k)) < 0.2
    start = np.empty(size, dtype=np.int64)

    for r in range(size):
        perm = rng.permutation(k)
        s0, s1, end_a, end_b = int(perm[0]), int(perm[1]), int(perm[2]), int(perm[3])
        start[r] = s0
        keep_slots = [s for s in range(8) if (table_a[r, s] % 2) == (table_b[r, s] % 2)]
        flip_slots = [s for s in range(8) if (table_a[r, s] % 2) != (table_b[r, s] % 2)]
        op0 = int(keep_slots[int(rng.integers(len(keep_slots)))])
        op1 = int(flip_slots[int(rng.integers(len(flip_slots)))])
        fields[r, s0, 0] = op0
        fields[r, s0, 3] = 0
        ga0, gb0 = int(table_a[r, op0]), int(table_b[r, op0])
        edge0 = 1 + (ga0 % 2)
        fields[r, s0, edge0] = s1
        fields[r, s0, 3 - edge0] = (s1 + int(rng.integers(1, k))) % k

        fields[r, s1, 0] = op1
        fields[r, s1, 3] = 0
        ga1 = int(multiply(table_a[r, op1], ga0, 4))
        gb1 = int(multiply(table_b[r, op1], gb0, 4))
        fields[r, s1, 1 + (ga1 % 2)] = end_a
        fields[r, s1, 1 + (gb1 % 2)] = end_b

        fields[r, end_a, 3] = 1
        fields[r, end_b, 3] = 1
        ans_a = int(multiply(table_a[r, fields[r, end_a, 0]], ga1, 4))
        valid_b = [s for s in range(8) if int(multiply(table_b[r, s], gb1, 4)) != ans_a]
        fields[r, end_b, 0] = int(valid_b[int(rng.integers(len(valid_b)))])

    tr_a, ln_a, ans_a, _ = interpret_ec1(fields, start, table_a)
    tr_b, ln_b, ans_b, _ = interpret_ec1(fields, start, table_b)
    if not (
        (ln_a == 3).all()
        and (ln_b == 3).all()
        and np.array_equal(tr_a[:, :2], tr_b[:, :2])
        and (tr_a[:, 2] != tr_b[:, 2]).all()
        and (ans_a != ans_b).all()
    ):
        raise ValueError("cf-midfork invariant violated")
    return EC1Batch(
        node_ids, op_ids, fields, start, table_a, tr_a, ln_a, ans_a, table_b, tr_b, ln_b, ans_b
    )


def build_graph_tensors(b, device, *, op_noise_std=0.0, noise_seed=0):
    """Build (node_keys, payload[left, right, op_key, halt], start_q) on device."""
    nd = node_dictionary()
    od = op_dictionary()
    keys = nd[b.node_ids]
    row = np.arange(len(keys))
    op_slot, left, right, halt = b.fields.transpose(2, 0, 1)
    op_key_ids = b.op_ids[row[:, None], op_slot]
    op_keys = od[op_key_ids].copy()
    if op_noise_std > 0.0:
        rng = np.random.default_rng(noise_seed)
        noise = rng.standard_normal(op_keys.shape).astype(np.float32) * np.float32(op_noise_std)
        op_keys = op_keys + noise
        op_keys /= np.linalg.norm(op_keys, axis=-1, keepdims=True)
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


def build_op_tensors(b, table, device):
    """Build (op_keys[B,8,48], op_vals[B,8,64]) for a given table array."""
    op_keys = op_dictionary()[b.op_ids]
    op_vals = d4_cayley_matrices()[table]
    return torch.as_tensor(op_keys, device=device), torch.as_tensor(op_vals, device=device)


def store_bank(keys, vals, memory):
    if memory == "slot":
        return keys, vals, None
    if memory != "m8b":
        raise ValueError(memory)
    m, _, active, ids = streaming_protected_writes(keys, vals, "dual", r_max=keys.size(1))
    if not active.all() or not (ids == torch.arange(keys.size(1), device=keys.device)).all():
        raise ValueError("unexpected m8b match or eviction")
    return keys, None, m


class EC1Trace(NamedTuple):
    raw_h: torch.Tensor
    raw_logits: torch.Tensor
    raw_halt_logits: torch.Tensor
    branch_logits: torch.Tensor
    address: torch.Tensor
    op_logits: torch.Tensor | None


class ProgrammableSO4(nn.Module):
    """1,275-param SO(4)^3 core with zero per-op weights; reads 8x8 Cayley matrices from M_op."""

    def __init__(self):
        super().__init__()
        self.register_buffer("start", torch.tensor([1.0, 0.0, 1.0, 0.0]).repeat(3) / math.sqrt(6))
        self.action_head = nn.Linear(64, 18, bias=False)
        nn.init.normal_(self.action_head.weight, mean=0.0, std=0.05)
        self.decoder = c3.CosineHead(12, 8, bias=False)
        self.branch_head = nn.Linear(12, 1)
        self.halt_head = nn.Linear(13, 1)

    def forward(self, graph_bank, op_bank, start_q):
        g_keys, g_raw, g_m = graph_bank
        o_keys, o_raw, o_m = op_bank
        query = start_q
        h = self.start.expand(len(query), -1)
        rows_idx = torch.arange(len(query), device=query.device)
        out = []
        for _ in range(cap(g_keys.size(1))):
            addr = (query[:, None] @ g_keys.transpose(1, 2)).squeeze(1)
            if g_raw is not None and not self.training:
                payload = g_raw[rows_idx, addr.argmax(-1)]
            elif g_raw is not None:
                payload = (hard_select(8 * addr, True)[:, None] @ g_raw).squeeze(1)
            else:
                payload = (query[:, None] @ g_m).squeeze(1)
            left, right, op_q, halt = payload.split([WIDTH, WIDTH, WIDTH, 1], -1)
            if g_m is not None:
                op_q = F.normalize(op_q, dim=1, eps=1e-6)
            if o_raw is not None:
                op_addr = (op_q[:, None] @ o_keys.transpose(1, 2)).squeeze(1)
                if not self.training:
                    val = o_raw[rows_idx, op_addr.argmax(-1)]
                else:
                    val = (hard_select(8 * op_addr, True)[:, None] @ o_raw).squeeze(1)
            else:
                val = (op_q[:, None] @ o_m).squeeze(1)
            raw_t = self.action_head(val).reshape(-1, 3, 6)
            mat = c3.table(raw_t, "SO4x3")
            h = (mat @ h.reshape(-1, 3, 4, 1)).flatten(1)
            logits = self.decoder(h)
            gate = self.branch_head(h)[:, 0]
            stop = self.halt_head(torch.cat((halt, h), 1))[:, 0]
            select = bit(gate, self.training)[:, None]
            query = left * (1 - select) + right * select
            if g_m is not None:
                query = F.normalize(query, dim=1, eps=1e-6)
            out.append((h, logits, stop, gate, unique(addr)))
        hs, ls, ss, gs, addrs = (torch.stack(p, 1) for p in zip(*out, strict=True))
        return EC1Trace(hs, ls, ss, gs, addrs, None)


class WeightsBakedSO4(nn.Module):
    """Matched negative control: I-023 scalar-B core ignoring M_op, matching fixed E_0..E_7."""

    def __init__(self):
        super().__init__()
        self.core = Controller("D4", "scalar")
        self.register_buffer("canon_op_keys", torch.from_numpy(op_dictionary()[:8].copy()))

    def forward(self, graph_bank, op_bank, start_q):
        del op_bank  # Semantics-in-weights control intentionally ignores M_op.
        g_keys, g_raw, g_m = graph_bank
        query = start_q
        h = self.core.start.expand(len(query), -1)
        ops = c3.table(self.core.raw, "SO4x3")
        rows_idx = torch.arange(len(query), device=query.device)
        out = []
        for _ in range(cap(g_keys.size(1))):
            addr = (query[:, None] @ g_keys.transpose(1, 2)).squeeze(1)
            if g_raw is not None and not self.training:
                payload = g_raw[rows_idx, addr.argmax(-1)]
            elif g_raw is not None:
                payload = (hard_select(8 * addr, True)[:, None] @ g_raw).squeeze(1)
            else:
                payload = (query[:, None] @ g_m).squeeze(1)
            left, right, op_q, halt = payload.split([WIDTH, WIDTH, WIDTH, 1], -1)
            if g_m is not None:
                op_q = F.normalize(op_q, dim=1, eps=1e-6)
            # Match op_q against fixed canonical keys E_0..E_7.
            op_scores = op_q @ self.canon_op_keys.T
            token = F.one_hot(op_scores.argmax(-1), 8).to(op_q.dtype)
            z = self.core.op_head(token)
            action = hard_select(z, self.training)
            mat = (action @ ops.flatten(1)).reshape(-1, 3, 4, 4)
            h = (mat @ h.reshape(-1, 3, 4, 1)).flatten(1)
            logits = self.core.decoder(h)
            gate = self.core.branch_head(h)[:, 0]
            stop = self.core.halt_head(halt, h)
            select = bit(gate, self.training)[:, None]
            query = left * (1 - select) + right * select
            if g_m is not None:
                query = F.normalize(query, dim=1, eps=1e-6)
            out.append((h, logits, stop, gate, unique(addr), z))
        hs, ls, ss, gs, addrs, zs = (torch.stack(p, 1) for p in zip(*out, strict=True))
        return EC1Trace(hs, ls, ss, gs, addrs, zs)


def ec1_decision(tr):
    """Hard absorption at first halt_logit >= 0 (I-025)."""
    stops = tr.raw_halt_logits >= 0
    miss = ~stops.any(1)
    t = torch.where(miss, stops.size(1) - 1, stops.int().argmax(1))
    rows = torch.arange(len(t), device=t.device)
    return t + 1, miss, unique(tr.raw_logits[rows, t])


def prefix_labels(b, device):
    depth = int(b.lengths_a.max())
    path = b.route_a[:, :depth]
    op_slot = b.fields[np.arange(len(path))[:, None], path.clip(min=0), 0]
    elem = b.table_a[np.arange(len(path))[:, None], op_slot]
    state = np.zeros(len(path), dtype=np.int64)
    groups = []
    for e in elem.T:
        state = multiply(e, state, 4)
        groups.append(state)
    group = np.stack(groups, 1)
    end = np.arange(1, depth + 1)[None, :] == b.lengths_a[:, None]
    return {
        "addr": torch.as_tensor(path, device=device),
        "op": torch.as_tensor(elem, device=device),
        "branch": torch.as_tensor(group % 2, device=device),
        "halt": torch.as_tensor(end, device=device),
    }


def train_step(model, b, arm, step, steps, device):
    g_keys, g_pay, start_q = build_graph_tensors(b, device)
    o_keys, o_vals = build_op_tensors(b, b.table_a, device)
    g_bank = store_bank(g_keys, g_pay, "slot")
    o_bank = store_bank(o_keys, o_vals, "slot")
    target = torch.as_tensor(b.answer_a, device=device)
    tr = model(g_bank, o_bank, start_q)
    if arm == "prog-A":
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
    if arm == "weights-baked":
        op_loss = (
            F.cross_entropy(tr.op_logits[:, :d].transpose(1, 2), y["op"], reduction="none") * valid
        ).sum() / valid.sum().clamp(min=1)
        loss = loss + op_loss
    warm = steps // 5
    if step >= warm:
        loss = loss + objective(E1Trace(tr.raw_logits, tr.raw_halt_logits, None), target)
    return loss


def fit_model(model, arm, seed, steps, size, device, progress):
    opt = optimizer(model)
    model.train()
    seals = []
    fixed = arm == "weights-baked"
    for i in range(steps):
        b = generate_training_batch(seed, i, size=size, k=12, fixed_identity=fixed)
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
    step, miss, pred = ec1_decision(tr)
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
        tr.address.cpu().numpy(),
    )


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def param_and_memory_accounting(model, k_graph, mem_mode):
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    core_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    if mem_mode == "m8b":
        graph_bytes = WIDTH * 145 * 4  # 48 x 145 fp32
        op_bytes = WIDTH * 64 * 4  # 48 x 64 fp32
    else:
        graph_bytes = (k_graph * WIDTH + k_graph * 145) * 4
        op_bytes = (8 * WIDTH + 8 * 64) * 4
    return {
        "trainable_params": n_params,
        "core_bytes": core_bytes,
        "graph_bank_bytes_per_item": graph_bytes,
        "op_bank_bytes_per_item": op_bytes,
    }


@torch.no_grad()
def evaluate_panel(model, b, mem_mode, device, *, rand_seed=None, op_noise_std=0.0, noise_seed=0):
    """Evaluate a frozen model on a single or counterfactual panel (byte-identical M_graph)."""
    model.eval()
    g_keys, g_pay, start_q = build_graph_tensors(
        b, device, op_noise_std=op_noise_std, noise_seed=noise_seed
    )
    _sync(device)
    t0 = perf_counter()
    g_bank = store_bank(g_keys, g_pay, mem_mode)
    _sync(device)
    graph_build_s = perf_counter() - t0

    if rand_seed is not None:
        rng = np.random.default_rng(rand_seed)
        te = table_splits()["test"]
        table_a = te[rng.integers(len(te), size=len(b.start))]
        table_b = te[rng.integers(len(te), size=len(b.start))] if b.table_b is not None else None
    else:
        table_a = b.table_a
        table_b = b.table_b

    o_keys_a, o_vals_a = build_op_tensors(b, table_a, device)
    _sync(device)
    t0 = perf_counter()
    o_bank_a = store_bank(o_keys_a, o_vals_a, mem_mode)
    _sync(device)
    op_build_a_s = perf_counter() - t0

    _sync(device)
    t0 = perf_counter()
    tr_a = model(g_bank, o_bank_a, start_q)
    _sync(device)
    fwd_a_s = perf_counter() - t0

    met_a, dec_a, addr_a = score_single(tr_a, b.route_a, b.lengths_a, b.answer_a)
    out = {
        "a": met_a,
        "graph_build_s": graph_build_s,
        "op_build_a_s": op_build_a_s,
        "forward_a_s": fwd_a_s,
    }
    arrays = {"dec_a": dec_a}

    if b.table_b is not None:
        o_keys_b, o_vals_b = build_op_tensors(b, table_b, device)
        _sync(device)
        t0 = perf_counter()
        o_bank_b = store_bank(o_keys_b, o_vals_b, mem_mode)
        _sync(device)
        op_swap_s = perf_counter() - t0

        _sync(device)
        t0 = perf_counter()
        tr_b = model(g_bank, o_bank_b, start_q)
        _sync(device)
        fwd_b_s = perf_counter() - t0

        met_b, dec_b, addr_b = score_single(tr_b, b.route_b, b.lengths_b, b.answer_b)
        pair_joint = int(((dec_a[:, 5] == 1) & (dec_b[:, 5] == 1)).sum())
        pair_answer = int(((dec_a[:, 0] == b.answer_a) & (dec_b[:, 0] == b.answer_b)).sum())
        route_changed = int((addr_a != addr_b).any(axis=1).sum())
        out.update(
            b=met_b,
            pair_joint=pair_joint,
            pair_answer=pair_answer,
            route_changed=route_changed,
            op_swap_s=op_swap_s,
            forward_b_s=fwd_b_s,
        )
        arrays["dec_b"] = dec_b
    return out, arrays


def indexed_check(b):
    """Independent indexed interpreter verification on a panel (must be 100%)."""
    tr_a, ln_a, ans_a, _ = interpret_ec1(b.fields, b.start, b.table_a)
    ok_a = int(
        (
            (tr_a == b.route_a).all(axis=1)
            & (ln_a == b.lengths_a)
            & (ans_a == b.answer_a)
        ).sum()
    )
    res = {"n": len(b.start), "a_joint": ok_a}
    if b.table_b is not None:
        tr_b, ln_b, ans_b, _ = interpret_ec1(b.fields, b.start, b.table_b)
        ok_b = int(
            (
                (tr_b == b.route_b).all(axis=1)
                & (ln_b == b.lengths_b)
                & (ans_b == b.answer_b)
            ).sum()
        )
        res["b_joint"] = ok_b
        res["pair_joint"] = min(ok_a, ok_b)
    return res
