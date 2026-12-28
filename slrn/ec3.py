"""E-C Phase 1 Stage 3 (I-031): evaluation-only generator cartridges and data-dependent HALT."""

import hashlib
import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch

from data.dihedral import multiply
from data.e1 import WIDTH, cap
from data.e1 import dictionary as node_dictionary

from . import ec1
from .m8b import streaming_protected_writes
from .routing import unique

SEEDS = ec1.SEEDS
ARMS = ec1.ARMS
KS = ec1.KS
BATCH = ec1.BATCH

I028_MANIFEST_SHA256 = "ed21b7fe25ca304a593cb7e8400d2e7255c62e47297c73332277d7eb9b8084d7"
I028_REPORT_SHA256 = {
    "ec1-D4-891301-prog-B": "777cb6fc14233455b750bd7f67fc69a49467a3f93b4465e20cb6b8936312ace9",
    "ec1-D4-891301-prog-A": "5be0ed6f2f43ff8ceb5932b01452d1f314560cc697123db2ab367438ce10a439",
    "ec1-D4-891301-weights-baked": (
        "8a2f007a9acce478f78872de6e5f7af3e19308f29be4148758c10e821e13c491"
    ),
    "ec1-D4-891302-prog-B": "3d779ac1b3a709962ac7ae1c661b045ad80ec2dd3a032bf5ee1bad1cdf21a903",
    "ec1-D4-891302-prog-A": "6a70c5b2148455968b2cac299b7353caace0593cccdc3a94292704527ce5a51b",
    "ec1-D4-891302-weights-baked": (
        "427474148af4d5bd3189cefb171f8d0dd6292458a5ecae5de4c702a42cef3d35"
    ),
    "ec1-D4-891303-prog-B": "872054b8190d4d16cefa1f4978a8c29810f4ddcac20550aab09501d54450f768",
    "ec1-D4-891303-prog-A": "98898cfa5cd1a9d4e6c19a91bf21a245d029bc19555be8ee83b07c67ef96cc3d",
    "ec1-D4-891303-weights-baked": (
        "74abe6fb80df2ee908a8042ecf38c83992dcfa7e6c70d046e0230a647270ca57"
    ),
    "ec1-D4-891304-prog-B": "fc51a9aa6e79687db4c618cb1784d1b07251f94be0752c5b1e6bfd4e164ff82d",
    "ec1-D4-891304-prog-A": "ef390e90b19c87b4fb46f8822e9f5343d75500c9b4022937debcf1dc0e0da02a",
    "ec1-D4-891304-weights-baked": (
        "6b36284465bb6997fb376f2819ea7491dbb9d90c226b0dea8857cab77a1d1ebb"
    ),
}

GEN_SPECS = {
    "Q8-gen2": {"group": "Q8", "gens": (2, 4), "wrong_gens": (4, 2)},
    "Z4xZ2-gen2": {"group": "Z4xZ2", "gens": (2, 1), "wrong_gens": (1, 2)},
    "D4-gen2": {"group": "D4", "gens": (2, 1), "wrong_gens": (6, 3)},
    "Q8-gen4": {"group": "Q8", "gens": (2, 3, 4, 5), "wrong_gens": (4, 5, 2, 3)},
}


@lru_cache
def group_tables():
    """Canonical order-8 Cayley tables T[g, s] = g * s with identity 0."""
    d4 = np.array(
        [[int(multiply(a, b, 4)) for b in range(8)] for a in range(8)], dtype=np.int64
    )
    # Q8: 0=1, 1=-1, 2=i, 3=-i, 4=j, 5=-j, 6=k, 7=-k
    base = {
        (0, 0): (1, 0),
        (0, 1): (1, 1),
        (0, 2): (1, 2),
        (0, 3): (1, 3),
        (1, 0): (1, 1),
        (1, 1): (-1, 0),
        (1, 2): (1, 3),
        (1, 3): (-1, 2),
        (2, 0): (1, 2),
        (2, 1): (-1, 3),
        (2, 2): (-1, 0),
        (2, 3): (1, 1),
        (3, 0): (1, 3),
        (3, 1): (1, 2),
        (3, 2): (-1, 1),
        (3, 3): (-1, 0),
    }
    q8 = np.zeros((8, 8), dtype=np.int64)
    for a in range(8):
        sa, axa = (1 if a % 2 == 0 else -1), a // 2
        for b in range(8):
            sb, axb = (1 if b % 2 == 0 else -1), b // 2
            s, ax = base[(axa, axb)]
            q8[a, b] = 2 * ax + (0 if sa * sb * s == 1 else 1)
    # Z4xZ2: 2*a + b (a in Z4, b in Z2)
    z4z2 = np.array(
        [
            [2 * (((a // 2) + (b // 2)) % 4) + ((a % 2) ^ (b % 2)) for b in range(8)]
            for a in range(8)
        ],
        dtype=np.int64,
    )
    return {"D4": d4, "Q8": q8, "Z4xZ2": z4z2}


@lru_cache
def left_regular_matrices(group_name):
    """Flattened 8x8 left-multiplication permutation matrices P(g)[g*s, s] = 1."""
    tab = group_tables()[group_name]
    mats = np.zeros((8, 8, 8), dtype=np.float32)
    for g in range(8):
        for s in range(8):
            mats[g, int(tab[g, s]), s] = 1.0
    return mats.reshape(8, 64)


@lru_cache
def element_orders(group_name):
    """Exact group order ord(g) in {1, 2, 4} for each element g in 0..7."""
    tab = group_tables()[group_name]
    ords = np.zeros(8, dtype=np.int64)
    for g in range(8):
        cur, step = g, 1
        while cur != 0:
            cur = int(tab[g, cur])
            step += 1
        ords[g] = step
    return ords


def _seed_int(tag):
    return int.from_bytes(hashlib.sha256(str(tag).encode()).digest()[:8], "little")


@dataclass(frozen=True)
class EC3Batch:
    node_ids: np.ndarray  # (B, K)
    op_ids: np.ndarray  # (B, K_op)
    fields: np.ndarray  # (B, K, 4): op_slot, left, right, halt
    start: np.ndarray  # (B,)
    op_mats: np.ndarray  # (B, K_op, 64) float32
    stored_elements: tuple[int, ...]
    route: np.ndarray  # (B, cap(K)) int64
    lengths: np.ndarray  # (B,) int64
    answer: np.ndarray  # (B,) int64
    words: np.ndarray  # (B, cap(K)) int8 executed op_slot per hop (-1 after halt)
    branch_free: bool
    group_name: str
    dd_halt: bool = False
    triple_ids: np.ndarray | None = None
    orders: np.ndarray | None = None


def exact_matrix_interpret(
    fields, start, op_mats_flat, *, branch_free, dd_halt=False, allow_cap_miss=False
):
    """Independent pure matrix-multiplying oracle over the K_op stored 8x8 matrices."""
    bsz, k, _ = fields.shape
    k_op = op_mats_flat.shape[1]
    op_slot, left, right, halt = fields.transpose(2, 0, 1)
    if (
        fields.min() < 0
        or op_slot.max() >= k_op
        or max(left.max(), right.max()) >= k
        or halt.max() > 1
        or start.min() < 0
        or start.max() >= k
    ):
        raise ValueError("invalid ec3 graph")
    if not branch_free and (left == right).any():
        raise ValueError("branched panel cannot have equal successors")
    if dd_halt and (halt != 0).any():
        raise ValueError("dd_halt graph must have all halt bits zero")

    mats = op_mats_flat.reshape(bsz, k_op, 8, 8).astype(np.float64)
    v = np.zeros((bsz, 8), dtype=np.float64)
    v[:, 0] = 1.0
    cap_val = cap(k)
    trace = np.full((bsz, cap_val), -1, dtype=np.int64)
    words = np.full((bsz, cap_val), -1, dtype=np.int8)
    lengths = np.zeros(bsz, dtype=np.int64)
    pc = start.copy()
    for t in range(cap_val):
        rows = np.flatnonzero(lengths == 0)
        if not len(rows):
            break
        trace[rows, t] = pc[rows]
        slot, a, c, stop = fields[rows, pc[rows]].T
        words[rows, t] = slot.astype(np.int8)
        m = mats[rows, slot]
        v_next = np.einsum("bij,bj->bi", m, v[rows])
        if not (
            np.allclose(v_next.sum(axis=1), 1.0, atol=1e-6)
            and np.allclose(v_next.max(axis=1), 1.0, atol=1e-6)
        ):
            raise ValueError("non-permutation matrix in exact_matrix_interpret")
        v[rows] = v_next
        state = v_next.argmax(axis=1)
        pc[rows] = np.where(state % 2 == 1, c, a)
        hit = (state == 0) if dd_halt else (stop == 1)
        lengths[rows[hit]] = t + 1
    miss = lengths == 0
    if miss.any() and not allow_cap_miss:
        raise ValueError("exact_matrix_interpret did not halt by cap")
    ans = v.argmax(axis=1).astype(np.int64)
    lengths_out = np.where(miss, cap_val, lengths)
    return trace, lengths_out, ans, words, miss


def evaluate_exact_matrix_obs(b):
    """Same-observation explicit matrix interpreter (CPU NumPy; nearest op key + 8x8 matmul)."""
    t_total0 = perf_counter()
    nd = node_dictionary()
    od = ec1.op_dictionary()
    g_keys = nd[b.node_ids]  # (B, K, 48)
    bsz, k_len = b.node_ids.shape
    row = np.arange(bsz)
    op_slot, left, right, halt = b.fields.transpose(2, 0, 1)
    op_k_payload = od[b.op_ids[row[:, None], op_slot]]
    left_v = g_keys[row[:, None], left]
    right_v = g_keys[row[:, None], right]
    start_q = g_keys[row, b.start]
    op_keys = od[b.op_ids]  # (B, K_op, 48)

    t0 = perf_counter()
    mats = b.op_mats.reshape(bsz, b.op_ids.shape[1], 8, 8).astype(np.float32)
    pack_s = perf_counter() - t0

    t0 = perf_counter()
    query = start_q.copy()
    v = np.zeros((bsz, 8), dtype=np.float32)
    v[:, 0] = 1.0
    stopped = np.zeros(bsz, dtype=bool)
    steps = np.zeros(bsz, dtype=np.int64)
    cap_val = cap(k_len)
    visited = np.full((bsz, cap_val), -1, dtype=np.int64)
    for t in range(cap_val):
        alive = np.flatnonzero(~stopped)
        if not len(alive):
            break
        scores = np.einsum("bi,bki->bk", query[alive], g_keys[alive])
        pc = scores.argmax(axis=1)
        visited[alive, t] = pc
        oq = op_k_payload[alive, pc]
        u_hat = np.einsum("bi,bui->bu", oq, op_keys[alive]).argmax(axis=1)
        v_next = np.einsum("bij,bj->bi", mats[alive, u_hat], v[alive])
        v[alive] = v_next
        state = v_next.argmax(axis=1)
        query[alive] = np.where((state % 2)[:, None] == 1, right_v[alive, pc], left_v[alive, pc])
        done = (state == 0) if b.dd_halt else (halt[alive, pc] == 1)
        hit = alive[done]
        stopped[hit] = True
        steps[hit] = t + 1
    fwd_s = perf_counter() - t0
    total_s = perf_counter() - t_total0
    state_final = v.argmax(axis=1)
    ok = (
        stopped
        & (steps == b.lengths)
        & (state_final == b.answer)
        & (visited == b.route).all(axis=1)
    )
    out = {
        "n": bsz,
        "joint": int(ok.sum()),
        "table_pack_s": pack_s,
        "forward_s": fwd_s,
        "total_including_graph_key_prep_s": total_s,
        "excludes_graph_key_prep_in_table_pack": True,
    }
    if b.dd_halt and b.triple_ids is not None:
        n_triples = int(b.triple_ids.max()) + 1
        trip_ok = sum(int(ok[b.triple_ids == tid].all()) for tid in range(n_triples))
        out["triples_n"] = n_triples
        out["triple_joint"] = trip_ok
    return out


def generate_gen_branchfree(
    spec_name, seed, depth, *, k=16, exhaustive=True, size=BATCH, familiar_keys=None
):
    """Single-successor (left == right) generator word panel isolating composition from routing."""
    spec = GEN_SPECS[spec_name]
    group = spec["group"]
    gens = spec["gens"]
    k_op = len(gens)
    rng = np.random.default_rng(_seed_int(seed))
    if exhaustive:
        word_list = list(itertools.product(range(k_op), repeat=depth))
        bsz = len(word_list)
        word_arr = np.array(word_list, dtype=np.int64)
    else:
        bsz = size
        word_arr = rng.integers(k_op, size=(bsz, depth), dtype=np.int64)

    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(bsz)])
    if familiar_keys is not None:
        fk = np.array(familiar_keys, dtype=np.int64)
        if len(fk) != k_op:
            raise ValueError("familiar_keys length mismatch")
        op_ids = np.broadcast_to(fk, (bsz, k_op)).copy()
    else:
        op_ids = np.stack([rng.choice(512, k_op, replace=False) + 512 for _ in range(bsz)])

    fields = np.empty((bsz, k, 4), dtype=np.int64)
    fields[:, :, 0] = rng.integers(k_op, size=(bsz, k))
    fields[:, :, 1] = rng.integers(k, size=(bsz, k))
    fields[:, :, 2] = fields[:, :, 1]
    fields[:, :, 3] = 0
    start = np.empty(bsz, dtype=np.int64)
    for r in range(bsz):
        perm = rng.permutation(k)
        start[r] = int(perm[0])
        for t in range(depth):
            node = int(perm[t])
            fields[r, node, 0] = int(word_arr[r, t])
            fields[r, node, 3] = int(t == depth - 1)
            nxt = int(perm[t + 1]) if t + 1 < depth else int(perm[0])
            fields[r, node, 1] = nxt
            fields[r, node, 2] = nxt

    base_mats = left_regular_matrices(group)[list(gens)]  # (K_op, 64)
    op_mats = np.broadcast_to(base_mats, (bsz, k_op, 64)).copy()
    tr, ln, ans, words, _ = exact_matrix_interpret(
        fields, start, op_mats, branch_free=True, dd_halt=False
    )
    if not (ln == depth).all():
        raise ValueError("branch-free panel length invariant failed")
    return EC3Batch(
        node_ids=node_ids,
        op_ids=op_ids,
        fields=fields,
        start=start,
        op_mats=op_mats,
        stored_elements=gens,
        route=tr,
        lengths=ln,
        answer=ans,
        words=words,
        branch_free=True,
        group_name=group,
    )


def generate_gen_branched(spec_name, seed, size, k, depth):
    """Branched (state % 2 index-parity, left != right) generator word panel."""
    spec = GEN_SPECS[spec_name]
    group = spec["group"]
    gens = spec["gens"]
    k_op = len(gens)
    tab = group_tables()[group]
    rng = np.random.default_rng(_seed_int(seed))
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(size)])
    op_ids = np.stack([rng.choice(512, k_op, replace=False) + 512 for _ in range(size)])

    fields = np.empty((size, k, 4), dtype=np.int64)
    fields[:, :, 0] = rng.integers(k_op, size=(size, k))
    fields[:, :, 1] = rng.integers(k, size=(size, k))
    fields[:, :, 2] = (fields[:, :, 1] + rng.integers(1, k, size=(size, k))) % k
    fields[:, :, 3] = rng.random((size, k)) < 0.2
    start = np.empty(size, dtype=np.int64)

    for r in range(size):
        perm = rng.permutation(k)
        start[r] = int(perm[0])
        g = 0
        for t in range(depth):
            node = int(perm[t])
            slot = int(rng.integers(k_op))
            fields[r, node, 0] = slot
            g = int(tab[gens[slot], g])
            fields[r, node, 3] = int(t == depth - 1)
            if t + 1 < depth:
                dest = int(perm[t + 1])
                edge = 1 + (g % 2)
                fields[r, node, edge] = dest
                fields[r, node, 3 - edge] = (dest + int(rng.integers(1, k))) % k

    base_mats = left_regular_matrices(group)[list(gens)]
    op_mats = np.broadcast_to(base_mats, (size, k_op, 64)).copy()
    tr, ln, ans, words, _ = exact_matrix_interpret(
        fields, start, op_mats, branch_free=False, dd_halt=False
    )
    if not (ln == depth).all():
        raise ValueError("branched panel length invariant failed")
    return EC3Batch(
        node_ids=node_ids,
        op_ids=op_ids,
        fields=fields,
        start=start,
        op_mats=op_mats,
        stored_elements=gens,
        route=tr,
        lengths=ln,
        answer=ans,
        words=words,
        branch_free=False,
        group_name=group,
    )


def generate_dd_halt_triples(group_name, seed, n_triples=48, k=16):
    """Matched triples (ord 1, 2, 4) on byte-identical zero-halt-bit repeated-op self-loops."""
    ords = element_orders(group_name)
    ord1_elems = [int(g) for g in range(8) if ords[g] == 1]
    ord2_elems = [int(g) for g in range(8) if ords[g] == 2]
    ord4_elems = [int(g) for g in range(8) if ords[g] == 4]
    if not (ord1_elems and ord2_elems and ord4_elems):
        raise ValueError(f"group {group_name} lacks orders 1, 2, 4")

    rng = np.random.default_rng(_seed_int(seed))
    bsz = 3 * n_triples
    node_ids = np.empty((bsz, k), dtype=np.int64)
    op_ids = np.empty((bsz, 1), dtype=np.int64)
    fields = np.zeros((bsz, k, 4), dtype=np.int64)
    start = np.empty(bsz, dtype=np.int64)
    op_mats = np.empty((bsz, 1, 64), dtype=np.float32)
    triple_ids = np.empty(bsz, dtype=np.int64)
    orders_out = np.empty(bsz, dtype=np.int64)
    lreg = left_regular_matrices(group_name)

    for tid in range(n_triples):
        nids = rng.choice(512, k, replace=False) + 512
        oid = int(rng.integers(512, 1024))
        s0 = int(rng.integers(k))
        f = np.zeros((k, 4), dtype=np.int64)
        f[:, 1] = rng.integers(k, size=k)
        f[:, 2] = f[:, 1]
        # Repeated-op self-loop at start, all halt bits strictly zero everywhere.
        f[s0, 0] = 0
        f[s0, 1] = s0
        f[s0, 2] = s0
        f[:, 3] = 0
        g_triple = (
            ord1_elems[tid % len(ord1_elems)],
            ord2_elems[tid % len(ord2_elems)],
            ord4_elems[tid % len(ord4_elems)],
        )
        for j, g_elem in enumerate(g_triple):
            idx = 3 * tid + j
            node_ids[idx] = nids
            op_ids[idx, 0] = oid
            fields[idx] = f
            start[idx] = s0
            op_mats[idx, 0] = lreg[g_elem]
            triple_ids[idx] = tid
            orders_out[idx] = int(ords[g_elem])

    tr, ln, ans, words, _ = exact_matrix_interpret(
        fields, start, op_mats, branch_free=True, dd_halt=True
    )
    if not (np.array_equal(ln, orders_out) and (ans == 0).all()):
        raise ValueError("dd_halt oracle invariant failed")
    return EC3Batch(
        node_ids=node_ids,
        op_ids=op_ids,
        fields=fields,
        start=start,
        op_mats=op_mats,
        stored_elements=(),
        route=tr,
        lengths=ln,
        answer=ans,
        words=words,
        branch_free=True,
        group_name=group_name,
        dd_halt=True,
        triple_ids=triple_ids,
        orders=orders_out,
    )


def wrong_generator_mats(spec_name, bsz):
    spec = GEN_SPECS[spec_name]
    w_mats = left_regular_matrices(spec["group"])[list(spec["wrong_gens"])]
    return np.broadcast_to(w_mats, (bsz, len(spec["wrong_gens"]), 64)).copy()


def random_perm_mats(seed, bsz, k_op):
    """Independent uniformly random 8x8 permutation matrices (B, K_op, 64)."""
    rng = np.random.default_rng(_seed_int(seed))
    out = np.zeros((bsz, k_op, 8, 8), dtype=np.float32)
    cols = np.arange(8)
    for r in range(bsz):
        for u in range(k_op):
            perm = rng.permutation(8)
            out[r, u, perm, cols] = 1.0
    return out.reshape(bsz, k_op, 64)


def oracle_changed_mask(base_batch, alt_mats):
    """Exact mask of rows where alt_mats changes oracle (route, length, answer) on base graph."""
    tr2, ln2, ans2, _, miss2 = exact_matrix_interpret(
        base_batch.fields,
        base_batch.start,
        alt_mats,
        branch_free=base_batch.branch_free,
        dd_halt=base_batch.dd_halt,
        allow_cap_miss=True,
    )
    same = (
        ~miss2
        & (ln2 == base_batch.lengths)
        & (ans2 == base_batch.answer)
        & (tr2 == base_batch.route).all(axis=1)
    )
    return ~same


def make_counterfactual_batch(base_batch, alt_mats, group_name, stored_elements):
    """Build verified alternate-target batch on byte-identical graph with swapped op_mats."""
    tr2, ln2, ans2, words2, _ = exact_matrix_interpret(
        base_batch.fields,
        base_batch.start,
        alt_mats,
        branch_free=base_batch.branch_free,
        dd_halt=base_batch.dd_halt,
        allow_cap_miss=False,
    )
    alt_batch = EC3Batch(
        node_ids=base_batch.node_ids,
        op_ids=base_batch.op_ids,
        fields=base_batch.fields,
        start=base_batch.start,
        op_mats=alt_mats,
        stored_elements=stored_elements,
        route=tr2,
        lengths=ln2,
        answer=ans2,
        words=words2,
        branch_free=base_batch.branch_free,
        group_name=group_name,
        dd_halt=base_batch.dd_halt,
        triple_ids=base_batch.triple_ids,
        orders=base_batch.orders,
    )
    same = (
        (ln2 == base_batch.lengths)
        & (ans2 == base_batch.answer)
        & (tr2 == base_batch.route).all(axis=1)
    )
    return alt_batch, ~same


def build_graph_tensors(b, device):
    nd = node_dictionary()
    od = ec1.op_dictionary()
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


def build_op_tensors(b, op_mats, device):
    op_keys = ec1.op_dictionary()[b.op_ids]
    return (
        torch.as_tensor(op_keys, device=device),
        torch.as_tensor(op_mats, device=device),
    )


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def store_graph_bank(keys, vals, mode):
    if mode == "slot":
        return keys, vals, None
    if mode != "m8b":
        raise ValueError(mode)
    m, _, active, ids = streaming_protected_writes(keys, vals, "dual", r_max=keys.size(1))
    if not active.all() or not (ids == torch.arange(keys.size(1), device=keys.device)).all():
        raise ValueError("graph m8b build failed")
    return keys, None, m


def store_op_cartridge(op_keys, op_vals, mode):
    """Build certified M_op 3-tuple for unmodified ec1 cores with itemized build/cert times."""
    device = op_keys.device.type
    k_op = op_keys.size(1)
    if mode == "slot":
        _sync(device)
        t0 = perf_counter()
        bank = (op_keys, op_vals, None)
        _sync(device)
        return bank, {}, perf_counter() - t0, 0.0
    if mode != "m8b":
        raise ValueError(mode)
    _sync(device)
    t0 = perf_counter()
    m, _, active, ids = streaming_protected_writes(op_keys, op_vals, "dual", r_max=k_op)
    _sync(device)
    build_s = perf_counter() - t0

    t1 = perf_counter()
    expected_ids = torch.arange(k_op, device=op_keys.device)
    all_active = bool(active.all().item())
    ids_exact = bool((ids == expected_ids).all().item())
    if not all_active or not ids_exact:
        raise ValueError("m8b op cartridge failed active/id certification")
    rec = op_keys @ m
    max_err = float((rec - op_vals).abs().max().item())
    if not math.isfinite(max_err) or max_err < 0.0 or max_err >= 1e-4:
        raise ValueError(f"m8b op cartridge recall certification failed: max_err={max_err}")
    svals = torch.linalg.svdvals(op_keys)
    max_cond = float((svals[:, 0] / svals[:, -1].clamp(min=1e-12)).max().item())
    if not math.isfinite(max_cond) or max_cond <= 0.0:
        raise ValueError(f"m8b op cartridge condition certification failed: max_cond={max_cond}")
    _sync(device)
    cert_s = perf_counter() - t1
    cert = {
        "max_abs_err": max_err,
        "max_cond": max_cond,
        "all_active": all_active,
        "ids_exact": ids_exact,
        "k_op": k_op,
    }
    return (op_keys, None, m), cert, build_s, cert_s


def _decoder_return_decision(tr):
    """Read-only diagnostic: first step t>=1 where unique(raw_logits) == 0 (never fed to model)."""
    preds = unique(tr.raw_logits)  # (B, cap)
    hits = preds == 0
    miss = ~hits.any(1)
    t = torch.where(miss, hits.size(1) - 1, hits.int().argmax(1))
    rows = torch.arange(len(t), device=t.device)
    return t + 1, miss, preds[rows, t]


def score_trace(tr, b):
    if not (tr.raw_logits.isfinite().all() and tr.raw_halt_logits.isfinite().all()):
        raise ValueError("nonfinite eval trace")
    device = tr.address.device
    step, miss, pred = ec1.ec1_decision(tr)
    d = b.route.shape[1]
    t = torch.arange(d, device=device)[None, :]
    ln = torch.as_tensor(b.lengths, device=device)
    ans = torch.as_tensor(b.answer, device=device)
    rgt = torch.as_tensor(b.route, device=device)
    pos = t < ln[:, None]
    seen = pos & (t < step[:, None])
    route_ok = ((seen & (tr.address[:, :d] == rgt)) | ~pos).all(1)
    stop_ok = (step == ln) & ~miss
    ans_ok = pred == ans
    joint = ans_ok & route_ok & stop_ok
    dec = torch.stack(
        (pred, step, miss.long(), route_ok.long(), stop_ok.long(), joint.long()), dim=1
    ).cpu().numpy()
    addr = tr.address.to(torch.int8).cpu().numpy()

    ret_dec = None
    step_preds = None
    if b.dd_halt:
        step_preds = unique(tr.raw_logits).to(torch.int8).cpu().numpy()
        r_step, r_miss, r_pred = _decoder_return_decision(tr)
        r_seen = pos & (t < r_step[:, None])
        r_route = ((r_seen & (tr.address[:, :d] == rgt)) | ~pos).all(1)
        r_stop = (r_step == ln) & ~r_miss
        r_ans = r_pred == ans
        r_joint = r_ans & r_route & r_stop
        ret_dec = torch.stack(
            (r_pred, r_step, r_miss.long(), r_route.long(), r_stop.long(), r_joint.long()),
            dim=1,
        ).cpu().numpy()
    return dec, addr, ret_dec, step_preds


def _validate_and_recompute_raw(dec, addr, route_gt, lengths_gt, answer_gt, k_graph):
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

    pred_raw, step_raw, miss_raw = dec[:, 0], dec[:, 1], dec[:, 2]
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
    return {
        "n": n,
        "answer": int(ans_ok.sum()),
        "route": int(route_ok.sum()),
        "stop": int(stop_ok.sum()),
        "joint": int(joint.sum()),
        "early": int((step < lengths_gt).sum()),
        "late": int((step > lengths_gt).sum()),
        "cap_miss": int(miss.sum()),
    }, ans_ok, route_ok, stop_ok, joint, miss


def recompute_panel_metrics(
    dec,
    addr,
    b,
    *,
    changed_mask=None,
    ret_dec=None,
    step_preds=None,
):
    """Re-derive all panel, unstored, word, collision, and HALT metrics from raw NPZ arrays."""
    k_graph = int(b.node_ids.shape[1])
    cap_val = cap(k_graph)
    base, ans_ok, route_ok, stop_ok, joint, miss = _validate_and_recompute_raw(
        dec, addr, b.route, b.lengths, b.answer, k_graph
    )
    out = dict(base)

    if not b.dd_halt:
        stored_set = set(b.stored_elements)
        is_unstored = np.array([int(a) not in stored_set for a in b.answer], dtype=bool)
        reached_all = sorted({int(a) for a in b.answer})
        reached_unst = sorted({int(a) for a in b.answer if int(a) not in stored_set})
        per_elem = {}
        for elem in reached_all:
            m = b.answer == elem
            per_elem[str(elem)] = {
                "n": int(m.sum()),
                "joint": int(joint[m].sum()),
                "answer": int(ans_ok[m].sum()),
                "stored": elem in stored_set,
            }
        # Distinct executed words (separate topology repeats on routed panels)
        word_groups = {}
        for idx in range(len(b.answer)):
            w = tuple(int(x) for x in b.words[idx, : b.lengths[idx]])
            word_groups.setdefault(w, []).append(idx)
        distinct_word_all_joint = sum(
            int(all(bool(joint[i]) for i in idxs)) for idxs in word_groups.values()
        )
        u_n = int(is_unstored.sum())
        s_n = int((~is_unstored).sum())
        out.update(
            stored_elements=list(b.stored_elements),
            reached_distinct_total=len(reached_all),
            reached_distinct_unstored=len(reached_unst),
            unstored_elements_reached=reached_unst,
            unstored_n=u_n,
            unstored_joint=int(joint[is_unstored].sum()) if u_n > 0 else None,
            unstored_answer=int(ans_ok[is_unstored].sum()) if u_n > 0 else None,
            stored_n=s_n,
            stored_joint=int(joint[~is_unstored].sum()) if s_n > 0 else None,
            distinct_words_n=len(word_groups),
            distinct_words_all_joint=distinct_word_all_joint,
            per_element=per_elem,
        )
        if b.group_name == "Z4xZ2" and len(b.stored_elements) == 2:
            # Slot 0 is generator 2 (identical to D4 r); slot 1 is changed generator (0,1).
            fam_only = np.array(
                [
                    all(int(x) == 0 for x in b.words[i, : b.lengths[i]])
                    for i in range(len(b.answer))
                ],
                dtype=bool,
            )
            chg_act = ~fam_only
            out["familiar_only_n"] = int(fam_only.sum())
            out["familiar_only_joint"] = int(joint[fam_only].sum()) if fam_only.any() else None
            out["changed_action_n"] = int(chg_act.sum())
            out["changed_action_joint"] = int(joint[chg_act].sum()) if chg_act.any() else None
        if (
            b.group_name == "Q8"
            and len(b.stored_elements) == 2
            and b.branch_free
            and len(b.answer) == 4
            and (b.lengths == 2).all()
        ):
            # Lexicographic d=2 words (left-action): 0=(0,0)=ii, 1=(0,1)=j*i=-k, 2=(1,0)=i*j=k
            out["q8_ji_joint"] = int(joint[1])
            out["q8_ij_joint"] = int(joint[2])
            out["q8_ij_and_ji_joint"] = int(joint[1] and joint[2])

    if changed_mask is not None:
        cm = np.asarray(changed_mask, dtype=bool)
        if cm.shape != (len(b.answer),):
            raise ValueError("changed_mask shape mismatch")
        cn = int(cm.sum())
        out["oracle_collisions"] = int((~cm).sum())
        out["changed_n"] = cn
        out["changed_joint"] = int(joint[cm].sum()) if cn > 0 else None
        out["changed_answer"] = int(ans_ok[cm].sum()) if cn > 0 else None

    if b.dd_halt:
        if b.orders is None or b.triple_ids is None or ret_dec is None or step_preds is None:
            raise ValueError("dd_halt panel requires orders, triple_ids, ret_dec, and step_preds")
        n_rows = len(b.answer)
        if step_preds.ndim != 2 or step_preds.shape != (n_rows, cap_val):
            raise ValueError(f"invalid step_preds shape {step_preds.shape}")
        if not np.issubdtype(step_preds.dtype, np.integer):
            raise ValueError(f"non-integer step_preds dtype {step_preds.dtype}")
        if not ((step_preds >= -1).all() and (step_preds <= 7).all()):
            raise ValueError("step_preds out of valid range -1..7")
        rows_i = np.arange(n_rows)
        native_step_pred = step_preds[rows_i, dec[:, 1].astype(np.int64) - 1].astype(np.int64)
        if not np.array_equal(native_step_pred, dec[:, 0].astype(np.int64)):
            raise ValueError("native pred disagrees with step_preds at native halted step")

        # Independently re-derive first return-to-identity from step_preds (ret_pred==0 iff ~miss)
        hits = step_preds == 0
        exp_r_miss = ~hits.any(axis=1)
        exp_r_step = np.where(exp_r_miss, cap_val, hits.argmax(axis=1) + 1).astype(np.int64)
        exp_r_pred = step_preds[rows_i, exp_r_step - 1].astype(np.int64)
        if not np.array_equal(exp_r_pred == 0, ~exp_r_miss):
            raise ValueError("internal return-predicate invariant violated")
        if not (
            np.array_equal(ret_dec[:, 0].astype(np.int64), exp_r_pred)
            and np.array_equal(ret_dec[:, 1].astype(np.int64), exp_r_step)
            and np.array_equal(ret_dec[:, 2].astype(np.int64), exp_r_miss.astype(np.int64))
        ):
            raise ValueError("stored ret_dec disagrees with independent first-return recomputation")

        by_ord = {}
        for o in (1, 2, 4):
            m = b.orders == o
            by_ord[str(o)] = {
                "n": int(m.sum()),
                "step_ok": int(stop_ok[m].sum()),
                "cap_miss": int(miss[m].sum()),
                "route_ok": int(route_ok[m].sum()),
                "answer": int(ans_ok[m].sum()),
                "joint": int(joint[m].sum()),
            }
        n_triples = len(np.unique(b.triple_ids))
        t_joint = sum(int(joint[b.triple_ids == tid].all()) for tid in range(n_triples))
        out["by_order"] = by_ord
        out["triples_n"] = n_triples
        out["triple_joint"] = t_joint

        r_base, r_ans, r_route, r_stop, r_joint, r_miss = _validate_and_recompute_raw(
            ret_dec, addr, b.route, b.lengths, b.answer, k_graph
        )
        r_by_ord = {}
        for o in (1, 2, 4):
            m = b.orders == o
            r_by_ord[str(o)] = {
                "n": int(m.sum()),
                "step_ok": int(r_stop[m].sum()),
                "cap_miss": int(r_miss[m].sum()),
                "route_ok": int(r_route[m].sum()),
                "answer": int(r_ans[m].sum()),
                "joint": int(r_joint[m].sum()),
            }
        rt_joint = sum(int(r_joint[b.triple_ids == tid].all()) for tid in range(n_triples))
        out["decoder_return"] = {
            **r_base,
            "by_order": r_by_ord,
            "triples_n": n_triples,
            "triple_joint": rt_joint,
        }
    return out


def accounting_summary(model):
    """Full frozen-param, buffer, live-byte, and read-MAC accounting across K=8,12,16 and K_op."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(buf.numel() * buf.element_size() for buf in model.buffers())
    g_m8b_mat = WIDTH * 145 * 4  # 27,840 B
    g_m8b_payload_macs = WIDTH * 145  # 6,960 MACs
    graph_by_k = {}
    for k_g in KS:
        ret_k = k_g * WIDTH * 4
        addr_macs = k_g * WIDTH
        graph_by_k[f"K={k_g}"] = {
            "graph_slot_bytes": k_g * (WIDTH + 145) * 4,
            "graph_slot_addr_macs": addr_macs,
            "graph_m8b_matrix_bytes": g_m8b_mat,
            "graph_m8b_retained_keys_bytes": ret_k,
            "graph_m8b_total_live_bytes": g_m8b_mat + ret_k,
            "graph_m8b_addr_macs": addr_macs,
            "graph_m8b_payload_macs": g_m8b_payload_macs,
            "graph_m8b_total_read_macs": addr_macs + g_m8b_payload_macs,
        }
    by_kop = {}
    for k_op in (1, 2, 4, 8):
        op_m8b_mat = WIDTH * 64 * 4  # 12,288 B
        op_m8b_ret_keys = k_op * WIDTH * 4
        op_slot = k_op * (WIDTH + 64) * 4
        op_exact_timed_fp32 = k_op * (WIDTH + 64) * 4
        op_exact_packed_u8_theoretical = k_op * WIDTH * 4 + k_op * 8
        by_kop[f"K_op={k_op}"] = {
            "op_slot_bytes": op_slot,
            "op_m8b_matrix_bytes": op_m8b_mat,
            "op_m8b_retained_keys_bytes": op_m8b_ret_keys,
            "op_m8b_total_live_bytes": op_m8b_mat + op_m8b_ret_keys,
            "op_exact_matrix_timed_fp32_bytes": op_exact_timed_fp32,
            "op_exact_matrix_packed_u8_theoretical_bytes": op_exact_packed_u8_theoretical,
            "op_slot_read_macs": k_op * WIDTH,
            "op_m8b_read_macs": WIDTH * 64,
        }
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "param_bytes": param_bytes,
        "buffer_bytes": buffer_bytes,
        "core_total_bytes": param_bytes + buffer_bytes,
        "uses_op_bank": not isinstance(model, ec1.WeightsBakedSO4),
        "graph_by_k": graph_by_k,
        "op_cartridge_by_k_op": by_kop,
    }


@torch.no_grad()
def evaluate_panel(
    model,
    b,
    graph_mode,
    op_mode,
    device,
    *,
    prebuilt_graph=None,
    override_op_mats=None,
    target_batch=None,
    changed_mask=None,
):
    """Evaluate frozen I-028 checkpoint on an EC3Batch with itemized prep/build/cert/forward."""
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
        g_bank = store_graph_bank(g_keys, g_pay, graph_mode)
        _sync(device)
        graph_build_s = perf_counter() - t0

    mats = b.op_mats if override_op_mats is None else override_op_mats
    _sync(device)
    t0 = perf_counter()
    o_keys, o_vals = build_op_tensors(b, mats, device)
    _sync(device)
    op_prep_s = perf_counter() - t0
    o_bank, cert, op_build_s, op_cert_s = store_op_cartridge(o_keys, o_vals, op_mode)

    _sync(device)
    t0 = perf_counter()
    tr = model(g_bank, o_bank, start_q)
    _sync(device)
    fwd_s = perf_counter() - t0

    score_b = b if target_batch is None else target_batch
    dec, addr, ret_dec, step_preds = score_trace(tr, score_b)
    metrics = recompute_panel_metrics(
        dec,
        addr,
        score_b,
        changed_mask=changed_mask,
        ret_dec=ret_dec,
        step_preds=step_preds,
    )
    res = {
        "metrics": metrics,
        "graph_prep_s": graph_prep_s,
        "graph_build_s": graph_build_s,
        "op_prep_s": op_prep_s,
        "op_build_s": op_build_s,
        "op_cert_s": op_cert_s,
        "forward_s": fwd_s,
        "cert": cert,
    }
    arrs = {"dec": dec, "addr": addr}
    if ret_dec is not None:
        arrs["ret_dec"] = ret_dec
        arrs["step_preds"] = step_preds
    return res, arrs
