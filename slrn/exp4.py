"""Exp 4: M8b protected geometric memory on the E1 record payload (no eviction).

Evaluates M8b streaming protected writes (tau=0.999 cosine match) and a static
preassigned dual bank (ceiling bypassing the cosine matcher) against explicit
slot stores (hard and soft), current E1 additive outer-product memory, and
ridge pseudoinverse across K in {4, 8, 16, 32} active records, 7 key regimes,
3 traversal families (ordinary, paired depth-3 forks, cycles/revisits), soft
controller query bleed eps in {0.0, 0.01, 0.05}, and FP32/FP64 precision.
"""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from data.dihedral import multiply
from data.e1 import WIDTH as D_KEY, dictionary, interpret, permutation_table
from slrn.m8b import MATCH_TAU, equicorrelated_keys, streaming_protected_writes

D_VAL = 2 * D_KEY + 9  # 105: succ_0(48) + succ_1(48) + op_onehot(8) + halt(1)
K_VALUES = (4, 8, 16, 32)
KEY_REGIMES = (
    "e1_familiar",
    "e1_novel",
    "corr_07",
    "corr_09",
    "near_dup_990",
    "near_dup_9995",
    "rank_deficient",
)
TRAVERSALS = ("ordinary", "fork", "cycle_revisit", "long_revisit_32")
STORES = (
    "slot_hard",
    "slot_soft",
    "additive",
    "ridge_1e2",
    "ridge_1e1",
    "m8b_dual_stream",
    "m8b_dual_static",
)
EPS_VALUES = (0.0, 0.01, 0.05)
SOFT_SLOT_BETA = 16.0
DUAL_FLOOR = 1e-6


# ---------------------------------------------------------------------------
# 1. Exact E1-Format Graph Generator (K in {4, 8, 16, 32}, Verified by Oracle)
# ---------------------------------------------------------------------------
def _interpret_general(fields: np.ndarray, start: np.ndarray, max_steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact D4 indexed interpreter supporting arbitrary max_steps (e.g. long_revisit_32)."""
    b, k, _ = fields.shape
    table = permutation_table(4)
    op, left, right, halt = fields.transpose(2, 0, 1)
    if (
        fields.min() < 0
        or op.max() >= 8
        or max(left.max(), right.max()) >= k
        or halt.max() > 1
        or (left == right).any()
        or start.min() < 0
        or start.max() >= k
    ):
        raise ValueError("invalid graph")
    trace = np.full((b, max_steps), -1, dtype=np.int64)
    g = np.zeros(b, dtype=np.int64)
    lengths = np.zeros_like(g)
    pc = start.copy()
    for t in range(max_steps):
        rows = np.flatnonzero(lengths == 0)
        if not len(rows):
            break
        trace[rows, t] = pc[rows]
        code, a, c, stop = fields[rows, pc[rows]].T
        g[rows] = table[code, g[rows]]
        pc[rows] = np.where(g[rows] % 2, c, a)
        lengths[rows[stop == 1]] = t + 1
    if not lengths.all():
        raise ValueError("did not halt by max_steps")
    return trace, lengths, g


def generate_graphs(seed: int, k: int, traversal: str, count: int) -> dict:
    """Generate E1-format D4 graphs verified against data.e1.interpret (for cap=k+2)."""
    if k < 4 or k > 48:
        raise ValueError(f"k must be in [4, 48], got {k}")
    if traversal not in TRAVERSALS:
        raise ValueError(f"unknown traversal: {traversal}")

    rng = np.random.default_rng(seed)
    paired = traversal == "fork"
    if paired and count % 2 != 0:
        raise ValueError("fork requires even count")
    b = count // 2 if paired else count
    row = np.arange(b)

    if traversal == "long_revisit_32":
        # 32-step deterministic multi-revisit chain cycling over 4 active rows:
        # 0 -> 1 -> 2 -> 3 -> 0 -> ... (8 full laps, halting on step 32 via dedicated terminal row
        # or state parity exit on final lap). Even simpler: use 2-cycle flips on first 3 rows,
        # or a fixed 4-vertex cycle where vertex 3 alternates left/right on parity?
        # Cleanest exact E1 immutable-record 32-step revisit: 16 distinct states? No, an immutable
        # record's HALT bit is fixed (0 or 1)! So a graph with immutable HALT can visit a non-halting
        # vertex AT MOST TWICE (once with parity 0 taking left, once with parity 1 taking right)
        # before entering an infinite loop! Therefore max immutable-record path length is <= 2*K!
        # For K >= 16, length = min(32, 2 * K - 1) visits K-1 vertices TWICE (once per parity) + terminal!
        if k < 16:
            raise ValueError("long_revisit_32 requires k >= 16 for immutable-HALT 2-visit traversal")
        length = min(31, 2 * k - 1)
        m = (length - 1) // 2  # number of vertices visited twice (m = 15 for length=31)
        perm = rng.permuted(np.broadcast_to(np.arange(k), (b, k)), axis=1)
        # Visit perm[:, 0..m-1] on lap 1 (parity=0 after op), flip parity at perm[:, m-1]?
        # Better: lap 1 visits 0 -> 1 -> ... -> m-1 with parity 0 on each vertex (so left edge goes to v+1),
        # except at vertex m-1 its left edge goes back to vertex 0 with parity flipped! Wait: if vertex m-1
        # flips parity on lap 1, then on entry to vertex 0 on lap 2, g has parity 1!
        # Let's track parity explicitly:
        # Lap 1: v_0 (par 0 -> left=v_1), v_1 (par 0 -> left=v_2), ..., v_{m-2} (par 0 -> left=v_{m-1}),
        #        v_{m-1} has reflection op (flips par 0->1 -> right=v_0).
        # Lap 2: v_0 (par 1 -> right=v_1), v_1 (par 1 -> right=v_2), ..., v_{m-2} (par 1 -> right=v_{m-1}),
        #        v_{m-1} flips par 1->0 -> left=v_end (HALT=1)!
        # Every vertex v_0..v_{m-1} is visited TWICE and takes BOTH its left and right edges!
        v = perm[:, : m + 1]  # m loop vertices + 1 terminal vertex v[:, m]
        fields = rng.integers(8, size=(b, k, 4))
        fields[:, :, 1] = rng.integers(k, size=(b, k))
        fields[:, :, 2] = (fields[:, :, 1] + rng.integers(1, k, size=(b, k))) % k
        fields[:, :, 3] = 0
        # v[:, 0..m-2]: pure rotation ops (even code 2*r) so parity stays constant across them
        for j in range(m - 1):
            fields[row, v[:, j], 0] = 2 * rng.integers(4, size=b)
            fields[row, v[:, j], 1] = v[:, j + 1]  # lap 1 (par 0) -> v_{j+1}
            fields[row, v[:, j], 2] = v[:, (j + 1)]  # wait left != right required!
        # To keep left != right for every vertex, traverse in FORWARD order on lap 1 and REVERSE on lap 2!
        # Lap 1 (par 0, left edge):  v_0 -> v_1 -> ... -> v_{m-2} -> v_{m-1} (reflection flips par 0->1, right -> v_{m-2})
        # Wait if v_{m-1} goes right -> v_{m-2}, then v_{m-2} (par 1, right edge) -> v_{m-3} -> ... -> v_0 -> v_end!
        # Check left != right at every v_j:
        #   j = 0: left = v_1, right = v_end (distinct!)
        #   0 < j < m-1: left = v_{j+1}, right = v_{j-1} (distinct!)
        #   j = m-1: reflection flips 0->1 on first visit (right = v_{m-2}), never revisited!
        # Total steps: v_0..v_{m-1} (m steps) + v_{m-2}..v_0 (m-1 steps) + v_end (1 step) = 2*m steps!
        # For m=15 (uses 16 vertices = K=16), total exact length = 30 steps with 14 revisited vertices!
        # For m=15 with v_end, every vertex has left != right!
        m = 15
        v = perm[:, : m + 1]
        for j in range(m - 1):
            fields[row, v[:, j], 0] = 2 * rng.integers(4, size=b)  # rotation (preserves parity)
            fields[row, v[:, j], 1] = v[:, j + 1]  # left (par 0)
            fields[row, v[:, j], 2] = v[:, m] if j == 0 else v[:, j - 1]  # right (par 1)
            fields[row, v[:, j], 3] = 0
        # Turnaround vertex v[:, m-1]: reflection (flips par 0 -> 1), takes right -> v[:, m-2]
        fields[row, v[:, m - 1], 0] = 2 * rng.integers(4, size=b) + 1
        fields[row, v[:, m - 1], 1] = v[:, m]  # unused distinct left
        fields[row, v[:, m - 1], 2] = v[:, m - 2]
        fields[row, v[:, m - 1], 3] = 0
        # Terminal vertex v[:, m]: HALT = 1
        fields[row, v[:, m], 0] = rng.integers(8, size=b)
        fields[row, v[:, m], 3] = 1
        start = v[:, 0].copy()
        max_steps = 2 * m + 2  # 32
        trace, lengths, g = _interpret_general(fields, start, max_steps)
        assert np.all(lengths == 2 * m)
        return {
            "fields": fields,
            "start": start,
            "route": trace,
            "lengths": lengths,
            "answer": g,
            "paired": False,
            "max_steps": max_steps,
        }

    # Standard E1 graph families (ordinary, fork, cycle_revisit), verified by data.e1.interpret!
    if traversal == "ordinary":
        length = min(8, k)
    elif traversal == "fork":
        length = 3
    else:  # cycle_revisit
        length = min(17, k + 1)

    lengths = np.full(b, length, dtype=np.int64)
    path = rng.permuted(np.broadcast_to(np.arange(k), (b, k)), axis=1)
    path = np.pad(path, ((0, 0), (0, 2)), constant_values=-1)
    if traversal == "cycle_revisit":
        # 0 -> 1 -> 0; second visit takes opposite edge!
        path[:, 3 : k + 1] = path[:, 2:k].copy()
        path[:, 2] = path[:, 0]

    fields = rng.integers(8, size=(b, k, 4))
    fields[:, :, 1] = rng.integers(k, size=(b, k))
    fields[:, :, 2] = (fields[:, :, 1] + rng.integers(1, k, size=(b, k))) % k
    fields[:, :, 3] = rng.random((b, k)) < 0.2

    if traversal == "cycle_revisit":
        first, second = path[:, 0], path[:, 1]
        fields[row, second, 0] = 2 * rng.integers(4, size=b) + 1 - fields[row, first, 0] % 2

    g = np.zeros(b, dtype=np.int64)
    for t in range(length):
        slot = path[row, t]
        g = multiply(fields[row, slot, 0], g, 4)
        fields[row, slot, 3] = int(t + 1 == length)
        if t + 1 < length:
            dest = path[row, t + 1]
            edge = 1 + g % 2
            fields[row, slot, edge] = dest
            if traversal != "cycle_revisit" or t != 2:
                fields[row, slot, 3 - edge] = (dest + rng.integers(1, k, size=b)) % k

    if paired:
        fork, end, alt = path[:, 1], path[:, 2], path[:, 3]
        branch = (fields[row, path[:, 0], 0] ^ fields[row, fork, 0]) % 2
        fields[row, fork, 2 - branch] = alt
        fields[row, alt, 3] = 1
        fields[row, alt, 0] = (fields[row, end, 0] + rng.integers(1, 8, b)) % 8
        twin = fields.copy()
        twin[row, fork, 1:3] = fields[row, fork, 1:3][:, ::-1]
        before = multiply(fields[row, fork, 0], fields[row, path[:, 0], 0], 4)
        g = np.r_[g, multiply(fields[row, alt, 0], before, 4)]
        fields = np.vstack((fields, twin))
        path = np.vstack((path, path))
        path[b:, 2] = alt
        lengths = np.tile(lengths, 2)

    start = path[:, 0].copy()
    path[np.arange(k + 2) >= lengths[:, None]] = -1
    trace, len_chk, g_chk = interpret(fields, start, "D4")
    if not (np.array_equal(trace, path) and np.array_equal(len_chk, lengths) and np.array_equal(g_chk, g)):
        raise ValueError("oracle disagreement with data.e1.interpret")
    return {
        "fields": fields,
        "start": start,
        "route": trace,
        "lengths": lengths,
        "answer": g,
        "paired": paired,
        "max_steps": k + 2,
    }


# ---------------------------------------------------------------------------
# 2. Key Geometry Generator (7 Regimes in R^48)
# ---------------------------------------------------------------------------
def generate_keys(
    seed: int,
    key_regime: str,
    k: int,
    graphs: dict,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build (B, K, 48) unit key matrices for the specified key regime."""
    if key_regime not in KEY_REGIMES:
        raise ValueError(f"unknown key_regime: {key_regime}")

    fields = graphs["fields"]
    b = len(fields)
    paired = graphs["paired"]
    b_base = b // 2 if paired else b
    rng = np.random.default_rng(seed + 17)
    e1_dict = dictionary().astype(np.float64)  # (1024, 48)

    if key_regime in ("e1_familiar", "e1_novel"):
        offset = 512 if key_regime == "e1_novel" else 0
        ids = np.stack([rng.choice(512, k, replace=False) + offset for _ in range(b_base)])
        keys = e1_dict[ids]
    elif key_regime in ("corr_07", "corr_09"):
        rho = 0.7 if key_regime == "corr_07" else 0.9
        base = equicorrelated_keys(k, D_KEY, rho, dtype=torch.float64).numpy()  # (K, 48)
        # Apply an independent random orthogonal rotation Q in O(48) per graph
        keys = np.empty((b_base, k, D_KEY), dtype=np.float64)
        for i in range(b_base):
            q_mat, _ = np.linalg.qr(rng.standard_normal((D_KEY, D_KEY)))
            keys[i] = base @ q_mat
    elif key_regime in ("near_dup_990", "near_dup_9995"):
        cos_val = 0.990 if key_regime == "near_dup_990" else 0.9995
        sin_val = math.sqrt(1.0 - cos_val * cos_val)
        ids = np.stack([rng.choice(512, k, replace=False) for _ in range(b_base)])
        keys = e1_dict[ids].copy()
        route = graphs["route"][:b_base]
        # Force visited pair (route[i, 0], route[i, 1]) to exact cosine cos_val!
        for i in range(b_base):
            r0, r1 = int(route[i, 0]), int(route[i, 1])
            u = keys[i, r0]
            w = keys[i, r1] - np.dot(keys[i, r1], u) * u
            w /= np.linalg.norm(w)
            keys[i, r1] = cos_val * u + sin_val * w
    elif key_regime == "rank_deficient":
        ids = np.stack([rng.choice(512, k, replace=False) for _ in range(b_base)])
        keys = e1_dict[ids].copy()
        route = graphs["route"][:b_base]
        # Set route[i, 2] = normalize(k[route[i,0]] + k[route[i,1]]) -> exact rank deficiency on path!
        # (For fork, route[i, 2] is distinct from route[i, 0], route[i, 1]; for cycle_revisit, use route[i, 3]!)
        for i in range(b_base):
            r0, r1 = int(route[i, 0]), int(route[i, 1])
            r_dep = int(route[i, 2]) if int(route[i, 2]) not in (r0, r1) else int(route[i, 3])
            v = keys[i, r0] + keys[i, r1]
            keys[i, r_dep] = v / np.linalg.norm(v)
    else:
        raise ValueError(key_regime)

    # Re-normalize strictly in FP64 then cast to requested dtype
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
    if paired:
        keys = np.vstack((keys, keys))
    return torch.as_tensor(keys, dtype=dtype)


def build_payloads(keys: torch.Tensor, fields: np.ndarray) -> torch.Tensor:
    """Exact E1 public payload (B, K, 105): [succ_0(48), succ_1(48), op_onehot(8), halt(1)]."""
    b, k, _ = keys.shape
    dtype = keys.dtype
    op = torch.as_tensor(fields[:, :, 0], dtype=torch.long)
    left = torch.as_tensor(fields[:, :, 1], dtype=torch.long)
    right = torch.as_tensor(fields[:, :, 2], dtype=torch.long)
    halt = torch.as_tensor(fields[:, :, 3], dtype=dtype).unsqueeze(-1)
    row = torch.arange(b).unsqueeze(1)
    succ0 = keys[row, left]
    succ1 = keys[row, right]
    op_oh = F.one_hot(op, num_classes=8).to(dtype)
    return torch.cat((succ0, succ1, op_oh, halt), dim=-1)


# ---------------------------------------------------------------------------
# 3. Memory Stores & Exact Resident-State / Compute Ledger
# ---------------------------------------------------------------------------
def build_store(store_name: str, keys: torch.Tensor, vals: torch.Tensor) -> dict:
    """Construct the specified memory store without eviction (r_max = K)."""
    b, k, d_k = keys.shape
    dtype = keys.dtype
    t0 = perf_counter()

    if store_name in ("slot_hard", "slot_soft"):
        out = {"kind": store_name, "keys": keys, "vals": vals}
    elif store_name == "additive":
        mat = torch.bmm(keys.transpose(1, 2), vals)  # (B, 48, 105)
        out = {"kind": "matrix", "mat": mat}
    elif store_name in ("ridge_1e2", "ridge_1e1"):
        lam = 1e-2 if store_name == "ridge_1e2" else 1e-1
        gram = torch.bmm(keys, keys.transpose(1, 2))  # (B, K, K)
        eye = torch.eye(k, dtype=dtype).unsqueeze(0)
        # Solve (K K^T + lam I) X = V -> M = K^T X
        x = torch.linalg.solve(gram + lam * eye, vals)
        mat = torch.bmm(keys.transpose(1, 2), x)
        out = {"kind": "matrix", "mat": mat}
    elif store_name == "m8b_dual_stream":
        mat, _, _, _ = streaming_protected_writes(
            keys, vals, mode="dual", r_max=k, eps=DUAL_FLOOR, tau=MATCH_TAU, oracle_slots=None
        )
        out = {"kind": "matrix", "mat": mat}
    elif store_name == "m8b_dual_static":
        oracle_ids = torch.arange(k, dtype=torch.long).unsqueeze(0).expand(b, k)
        mat, _, _, _ = streaming_protected_writes(
            keys, vals, mode="dual", r_max=k, eps=DUAL_FLOOR, tau=MATCH_TAU, oracle_slots=oracle_ids
        )
        out = {"kind": "matrix", "mat": mat}
    else:
        raise ValueError(f"unknown store: {store_name}")

    out["build_ms"] = (perf_counter() - t0) * 1000.0
    return out


def read_store(store: dict, q: torch.Tensor) -> torch.Tensor:
    """Read (B, 105) record payload for unit query q of shape (B, 48)."""
    kind = store["kind"]
    if kind == "matrix":
        return torch.bmm(q.unsqueeze(1), store["mat"]).squeeze(1)
    if kind == "slot_hard":
        sims = torch.bmm(store["keys"], q.unsqueeze(-1)).squeeze(-1)  # (B, K)
        idx = sims.argmax(dim=1)
        return store["vals"][torch.arange(len(q)), idx]
    if kind == "slot_soft":
        sims = torch.bmm(store["keys"], q.unsqueeze(-1)).squeeze(-1)  # (B, K)
        w = F.softmax(SOFT_SLOT_BETA * sims, dim=-1)
        return torch.bmm(w.unsqueeze(1), store["vals"]).squeeze(1)
    raise ValueError(kind)


def cost_ledger_entry(store_name: str, k: int, bytes_per_float: int = 4) -> dict:
    """Exact full resident-state bytes, workspace bytes, build FLOPs, and per-hop read FLOPs."""
    dk, dv = D_KEY, D_VAL
    mat_bytes = bytes_per_float * dk * dv  # 20,160 B in FP32
    slot_bytes = bytes_per_float * k * (dk + dv)  # 612 * K B in FP32
    break_even_k = (dk * dv) / float(dk + dv)  # 32.94 -> K >= 33

    if store_name == "slot_hard":
        return {
            "store": store_name,
            "k": k,
            "bytes_per_float": bytes_per_float,
            "resident_bytes_readonly": slot_bytes,
            "resident_bytes_mutable": slot_bytes,
            "workspace_bytes": 0,
            "build_flops": 0,
            "read_flops_per_hop": 2 * k * dk,
            "readonly_vs_slot_ratio": 1.0,
            "mutable_vs_slot_ratio": 1.0,
            "slot_breakeven_k": break_even_k,
        }
    if store_name == "slot_soft":
        return {
            "store": store_name,
            "k": k,
            "bytes_per_float": bytes_per_float,
            "resident_bytes_readonly": slot_bytes,
            "resident_bytes_mutable": slot_bytes,
            "workspace_bytes": bytes_per_float * k,
            "build_flops": 0,
            "read_flops_per_hop": 2 * k * dk + 2 * k * dv,
            "readonly_vs_slot_ratio": 1.0,
            "mutable_vs_slot_ratio": 1.0,
            "slot_breakeven_k": break_even_k,
        }
    if store_name == "additive":
        return {
            "store": store_name,
            "k": k,
            "bytes_per_float": bytes_per_float,
            "resident_bytes_readonly": mat_bytes,
            "resident_bytes_mutable": mat_bytes,
            "workspace_bytes": 0,
            "build_flops": 2 * k * dk * dv,
            "read_flops_per_hop": 2 * dk * dv,
            "readonly_vs_slot_ratio": mat_bytes / slot_bytes,
            "mutable_vs_slot_ratio": mat_bytes / slot_bytes,
            "slot_breakeven_k": break_even_k,
        }
    if store_name in ("ridge_1e2", "ridge_1e1"):
        ws = bytes_per_float * (k * k + k * dv)
        # Gram (2*K^2*dk) + Cholesky/LU (~2/3 K^3 + 2 K^2 dv) + K^T X (2*K*dk*dv)
        b_flops = int(2 * k * k * dk + (2 * k * k * k) // 3 + 2 * k * k * dv + 2 * k * dk * dv)
        return {
            "store": store_name,
            "k": k,
            "bytes_per_float": bytes_per_float,
            "resident_bytes_readonly": mat_bytes,
            "resident_bytes_mutable": mat_bytes + slot_bytes,  # full refit needs K,V retained
            "workspace_bytes": ws,
            "build_flops": b_flops,
            "read_flops_per_hop": 2 * dk * dv,
            "readonly_vs_slot_ratio": mat_bytes / slot_bytes,
            "mutable_vs_slot_ratio": (mat_bytes + slot_bytes) / slot_bytes,
            "slot_breakeven_k": break_even_k,
        }
    if store_name in ("m8b_dual_stream", "m8b_dual_static"):
        # Mutable M8b holds M (dk*dv) + K_buf (K*dk) + U_buf (K*dk); read-only holds M only
        mut_bytes = mat_bytes + 2 * bytes_per_float * k * dk
        ws_bytes = bytes_per_float * k * dk  # reduced 2-pass MGS QR workspace Q
        # Sum over j=0..K-1 of 2-pass MGS QR (8*j^2*dk) + match (2*j*dk if stream) + rank-1 update (4*dk*dv)
        qr_sum = sum(8 * j * j * dk for j in range(k))
        match_sum = sum(2 * j * dk for j in range(k)) if store_name == "m8b_dual_stream" else 0
        b_flops = int(qr_sum + match_sum + 4 * k * dk * dv)
        return {
            "store": store_name,
            "k": k,
            "bytes_per_float": bytes_per_float,
            "resident_bytes_readonly": mat_bytes,
            "resident_bytes_mutable": mut_bytes,
            "workspace_bytes": ws_bytes,
            "build_flops": b_flops,
            "read_flops_per_hop": 2 * dk * dv,
            "readonly_vs_slot_ratio": mat_bytes / slot_bytes,
            "mutable_vs_slot_ratio": mut_bytes / slot_bytes,
            "slot_breakeven_k": break_even_k,
        }
    raise ValueError(store_name)


# ---------------------------------------------------------------------------
# 4. Chained Multi-Hop Evaluation & First-Wrong-Decision Diagnostics
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_multihop(
    store: dict,
    keys: torch.Tensor,
    vals: torch.Tensor,
    graphs: dict,
    eps: float = 0.0,
) -> dict:
    """Run exact D4 multi-hop pointer chasing over `store` and log first-error breakdown."""
    b, k, _ = keys.shape
    fields = graphs["fields"]
    route_true = graphs["route"]
    lengths_true = graphs["lengths"]
    ans_true = graphs["answer"]
    max_steps = graphs["max_steps"]
    paired = graphs["paired"]
    table = permutation_table(4)
    row_t = torch.arange(b)

    t0 = perf_counter()
    q = keys[row_t, torch.as_tensor(graphs["start"], dtype=torch.long)].clone()
    g_pred = np.zeros(b, dtype=np.int64)
    halted = np.zeros(b, dtype=bool)
    halt_step = np.full(b, -1, dtype=np.int64)
    first_err = np.full(b, "", dtype=object)  # "", "nonfinite", "pointer", "op", "halt"
    first_err_step = np.full(b, -1, dtype=np.int64)
    all_finite = np.ones(b, dtype=bool)
    max_ptr_cos_err = 0.0
    max_payload_l2_err = 0.0

    for t in range(max_steps):
        active = ~halted
        if not active.any():
            break

        v_hat = read_store(store, q)  # (B, 105)
        fin = torch.isfinite(v_hat).all(dim=-1).numpy()
        all_finite &= fin

        # Compare against true step record for trajectories still within true length
        within = active & (t < lengths_true)
        if within.any():
            w_idx = np.flatnonzero(within)
            true_rows = route_true[w_idx, t]
            v_true = vals[w_idx, true_rows]
            diff_l2 = torch.linalg.vector_norm(v_hat[w_idx] - v_true, dim=-1)
            fin_w = fin[w_idx]
            if fin_w.any():
                max_payload_l2_err = max(max_payload_l2_err, float(diff_l2[fin_w].max().item()))

            # Check nearest-key match of current query q against true row
            sims_q = torch.bmm(keys[w_idx], q[w_idx].unsqueeze(-1)).squeeze(-1)  # (W, K)
            q_nearest = sims_q.argmax(dim=1).numpy()
            q_cos_true = sims_q[torch.arange(len(w_idx)), torch.as_tensor(true_rows)].numpy()
            if fin_w.any():
                max_ptr_cos_err = max(max_ptr_cos_err, float(np.abs(1.0 - q_cos_true[fin_w]).max()))

            op_hat = v_hat[w_idx, 2 * D_KEY : 2 * D_KEY + 8].numpy()
            op_pred_w = op_hat.argmax(axis=1)
            op_true_w = fields[w_idx, true_rows, 0]
            halt_hat_w = v_hat[w_idx, -1].numpy()
            halt_pred_w = halt_hat_w >= 0.5
            halt_true_w = fields[w_idx, true_rows, 3] == 1

            for loc, bi in enumerate(w_idx):
                if first_err[bi] != "":
                    continue
                if not fin[bi]:
                    first_err[bi] = "nonfinite"
                    first_err_step[bi] = t
                elif q_nearest[loc] != true_rows[loc]:
                    first_err[bi] = "pointer"
                    first_err_step[bi] = t
                elif op_pred_w[loc] != op_true_w[loc]:
                    first_err[bi] = "op"
                    first_err_step[bi] = t
                elif halt_pred_w[loc] != halt_true_w[loc]:
                    first_err[bi] = "halt"
                    first_err_step[bi] = t

        # Overshoot check: still active when t >= lengths_true
        over = active & (t >= lengths_true)
        if over.any():
            for bi in np.flatnonzero(over):
                if first_err[bi] == "":
                    first_err[bi] = "nonfinite" if not fin[bi] else "halt"
                    first_err_step[bi] = t

        # Advance active trajectories using ONLY retrieved payload
        a_idx = np.flatnonzero(active)
        a_hat = v_hat[a_idx, :D_KEY]
        b_hat = v_hat[a_idx, D_KEY : 2 * D_KEY]
        op_a = v_hat[a_idx, 2 * D_KEY : 2 * D_KEY + 8].argmax(dim=1).numpy()
        halt_a = (v_hat[a_idx, -1].numpy() >= 0.5) & fin[a_idx]

        g_pred[a_idx] = table[op_a, g_pred[a_idx]]
        newly_halted = a_idx[halt_a]
        halted[newly_halted] = True
        halt_step[newly_halted] = t + 1

        # Next query from retrieved successor pointer (with optional soft-gate bleed eps)
        take_right = torch.as_tensor((g_pred[a_idx] % 2) == 1, dtype=torch.bool).unsqueeze(-1)
        chosen = torch.where(take_right, b_hat, a_hat)
        other = torch.where(take_right, a_hat, b_hat)
        if eps > 0.0:
            nxt = (1.0 - eps) * chosen + eps * other
        else:
            nxt = chosen
        q_next = F.normalize(nxt, dim=-1, eps=1e-12)
        q[a_idx] = q_next

    eval_ms = (perf_counter() - t0) * 1000.0
    ans_ok = (g_pred == ans_true) & halted & (halt_step == lengths_true) & all_finite
    exact_traj = (first_err == "") & ans_ok

    # Count first-error breakdown
    err_counts = {
        "nonfinite": int((first_err == "nonfinite").sum()),
        "pointer": int((first_err == "pointer").sum()),
        "op": int((first_err == "op").sum()),
        "halt": int((first_err == "halt").sum()),
        "other_answer": int(((first_err == "") & (~ans_ok)).sum()),
    }

    # Condition number summary of key matrix K (in FP64 for accuracy)
    svals = torch.linalg.svdvals(keys.double())  # (B, K)
    cond = (svals[:, 0] / svals[:, -1].clamp(min=1e-15)).numpy()

    res = {
        "n_graphs": int(b),
        "exact_traj_acc": float(exact_traj.mean()),
        "answer_and_halt_acc": float(ans_ok.mean()),
        "finite_rate": float(all_finite.mean()),
        "max_ptr_cos_err": float(max_ptr_cos_err),
        "max_payload_l2_err": float(max_payload_l2_err),
        "cond_median": float(np.median(cond)),
        "cond_max": float(np.max(cond)),
        "first_err_counts": err_counts,
        "build_ms": float(store["build_ms"]),
        "eval_ms": float(eval_ms),
    }
    if paired:
        half = b // 2
        strict = exact_traj[:half] & exact_traj[half:]
        res["strict_pair_acc"] = float(strict.mean())
        res["strict_pair_hits"] = int(strict.sum())
        res["strict_pair_n"] = int(half)
    return res
