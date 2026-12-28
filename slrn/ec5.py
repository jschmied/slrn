"""E-C Phase C (I-033 / X1): goal-conditioned first-hitting semantic HALT on frozen cores."""

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data.e1 import WIDTH

from . import c3, ec1, ec2, ec4
from .c3_fit import learning_rate, optimizer
from .routing import bit, hard_select, unique

SEEDS = ec4.STAGE2_SEEDS  # 891601..891608 (all 8 retained)
TRAIN_GOALS = (1, 2, 4, 7)
TEST_GOALS = (0, 3, 5, 6)  # held-out goals including 0 (goal == start)
BUDGET_CAPS = (1, 2, 4, 8, 16)
ARMS = ("gold-sym", "decoded-sym", "H-count", "H-sem", "GRU-sem")

TRACE_BATCHES = 256
SMOKE_TRACE_BATCHES = 4
TRACE_BATCH_SIZE = 96
SMOKE_TRACE_BATCH_SIZE = 16

HEAD_STEPS = 2000
SMOKE_HEAD_STEPS = 16
HEAD_BATCH = 256
SMOKE_HEAD_BATCH = 32
HEAD_LR_MAX = 0.01
HEAD_LR_MIN = 0.0005

GRU_STEPS = 12000
SMOKE_GRU_STEPS = 12
GRU_BATCH = 96
SMOKE_GRU_BATCH = 16

STRATUM_N = 64
SMOKE_STRATUM_N = 8
PANEL_N = 128
SMOKE_PANEL_N = 8


@dataclass(frozen=True)
class EC5Batch:
    """Goal-conditioned first-hitting batch with zero stored graph halt bits."""

    node_ids: np.ndarray  # (B, K)
    op_ids: np.ndarray  # (B, 8)
    fields: np.ndarray  # (B, K, 4): op_slot, left, right, halt (ALWAYS 0!)
    start: np.ndarray  # (B,)
    table: np.ndarray  # (B, 8, 8)
    branch: np.ndarray  # (B, 8)
    goal: np.ndarray  # (B,) in 0..7
    horizon: int  # planted valid routed path length >= max evaluated T
    route_gt: np.ndarray  # (B, horizon) visited node indices 0..K-1
    states_gt: np.ndarray  # (B, horizon) post-op states s_1..s_horizon
    first_hit: np.ndarray  # (B,) in 1..horizon, or -1 if unreachable within horizon
    stratum: np.ndarray | None = None  # optional int stratum tag (1,2,4,8,16)


@dataclass(frozen=True)
class EC5PairBatch:
    """Counterfactual pair of EC5Batch sides (same-path/diff-goal or same-goal/diff-path)."""

    side_a: EC5Batch
    side_b: EC5Batch


def digest_ec5_batch(b):
    h = hashlib.sha256()
    for name in (
        "node_ids",
        "op_ids",
        "fields",
        "start",
        "table",
        "branch",
        "goal",
        "route_gt",
        "states_gt",
        "first_hit",
    ):
        h.update(getattr(b, name).tobytes())
    if b.stratum is not None:
        h.update(b.stratum.tobytes())
    return h.digest()


def interpret_ec5_gold(fields, start, tables, branches, goals, max_reads_t):
    """Exact symbolic first-positive-hit (t>=1) interpreter under real read cap T."""
    bsz, k, _ = fields.shape
    if (fields[:, :, 3] != 0).any():
        raise ValueError("EC5 requires zero stored halt bits on every graph node")
    op_slot, left, right, _ = fields.transpose(2, 0, 1)
    if (
        fields.min() < 0
        or op_slot.max() >= 8
        or max(left.max(), right.max()) >= k
        or (left == right).any()
        or start.min() < 0
        or start.max() >= k
    ):
        raise ValueError("invalid ec5 graph")

    pc = start.copy()
    state = np.zeros(bsz, dtype=np.int64)
    alive = np.ones(bsz, dtype=bool)
    stopped = np.zeros(bsz, dtype=bool)
    stop_step = np.zeros(bsz, dtype=np.int64)
    realized_reads = np.zeros(bsz, dtype=np.int64)
    pred = np.full(bsz, -1, dtype=np.int64)
    addrs = np.full((bsz, max_reads_t), -1, dtype=np.int8)

    for t in range(1, max_reads_t + 1):
        rows = np.flatnonzero(alive)
        if not len(rows):
            break
        realized_reads[rows] += 1
        cur_pc = pc[rows]
        addrs[rows, t - 1] = cur_pc.astype(np.int8)
        slot, a, c, _ = fields[rows, cur_pc].T
        nxt = tables[rows, slot, state[rows]]
        state[rows] = nxt
        hit = nxt == goals[rows]
        hit_rows = rows[hit]
        if len(hit_rows):
            stopped[hit_rows] = True
            stop_step[hit_rows] = t
            pred[hit_rows] = nxt[hit]
            alive[hit_rows] = False
        cont_mask = ~hit
        if cont_mask.any():
            cont_rows = rows[cont_mask]
            br = branches[cont_rows, nxt[cont_mask]]
            pc[cont_rows] = np.where(br == 1, c[cont_mask], a[cont_mask])

    return {
        "stopped": stopped,
        "stop_step": stop_step,
        "realized_reads": realized_reads,
        "pred": pred,
        "addr": addrs,
    }


def _full_path_verify(fields, start, tables, branches, horizon):
    """Execute exact horizon steps (no early stop) to verify planted route and states."""
    bsz = len(start)
    pc = start.copy()
    state = np.zeros(bsz, dtype=np.int64)
    route = np.empty((bsz, horizon), dtype=np.int64)
    states = np.empty((bsz, horizon), dtype=np.int64)
    for t in range(horizon):
        route[:, t] = pc
        slot, a, c, _ = fields[np.arange(bsz), pc].T
        state = tables[np.arange(bsz), slot, state]
        states[:, t] = state
        br = branches[np.arange(bsz), state]
        pc = np.where(br == 1, c, a)
    return route, states


def _unique_op_for_transition(table, prev_s, next_s):
    """In any order-8 Latin square, column prev_s contains next_s at a unique row u."""
    matches = np.flatnonzero(table[:, prev_s] == next_s)
    if len(matches) != 1:
        raise ValueError("non-Latin table encountered")
    return int(matches[0])


def _plant_ec5_from_states(rng, k, tables, branches, target_states):
    """Plant zero-halt-bit routed graphs realizing exact varying-op state sequences."""
    bsz, horizon = target_states.shape
    if horizon > k:
        raise ValueError(f"horizon {horizon} exceeds K={k}")
    fields = np.empty((bsz, k, 4), dtype=np.int64)
    fields[:, :, 0] = rng.integers(8, size=(bsz, k))
    fields[:, :, 1] = rng.integers(k, size=(bsz, k))
    fields[:, :, 2] = (fields[:, :, 1] + rng.integers(1, k, size=(bsz, k))) % k
    fields[:, :, 3] = 0  # Strictly ZERO stored halt bits!

    path = np.stack([rng.choice(k, horizon, replace=False) for _ in range(bsz)])
    start = path[:, 0].copy()
    for r in range(bsz):
        s_prev = 0
        for t in range(horizon):
            node = int(path[r, t])
            s_next = int(target_states[r, t])
            u = _unique_op_for_transition(tables[r], s_prev, s_next)
            fields[r, node, 0] = u
            fields[r, node, 3] = 0
            if t + 1 < horizon:
                dest = int(path[r, t + 1])
                edge = 1 + int(branches[r, s_next])
                fields[r, node, edge] = dest
                fields[r, node, 3 - edge] = (dest + int(rng.integers(1, k))) % k
            s_prev = s_next

    route_v, states_v = _full_path_verify(fields, start, tables, branches, horizon)
    if not (np.array_equal(route_v, path) and np.array_equal(states_v, target_states)):
        raise ValueError("ec5 planted trajectory verification failed")
    return fields, start, route_v, states_v


def _draw_train_algebras(rng, size):
    """Exact I-030 train algebra split (50% train groups excl. I-028 D4 test, 50% train loops)."""
    groups = ec2.order8_groups()
    d4_train = ec1.table_splits()["train"]
    latin_train = ec2.nonassoc_loop_splits()["train"]
    tables = np.empty((size, 8, 8), dtype=np.int64)
    branches = np.empty((size, 8), dtype=np.int64)
    for r in range(size):
        branches[r] = ec2._random_balanced_branch(rng)
        if bool(rng.integers(2) == 0):
            which = int(rng.integers(3))
            if which == 0:
                sigma = d4_train[int(rng.integers(len(d4_train)))]
                tables[r] = ec2._permute_ops(groups["D4"], sigma)
            elif which == 1:
                tables[r] = ec2._permute_ops(groups["Z8"], rng.permutation(8))
            else:
                tables[r] = ec2._permute_ops(groups["Z2_3"], rng.permutation(8))
        else:
            base = latin_train[int(rng.integers(len(latin_train)))]
            tables[r] = ec2._permute_ops(base, rng.permutation(8))
    return tables, branches


def _draw_unseen_algebras(rng, size):
    """Unseen order-8 test algebras balanced across Q8, Z4xZ2, and 52 held-out loops."""
    groups = ec2.order8_groups()
    latin_test = ec2.nonassoc_loop_splits()["test"]
    tables = np.empty((size, 8, 8), dtype=np.int64)
    branches = np.empty((size, 8), dtype=np.int64)
    for r in range(size):
        which = r % 3
        if which == 0:
            tables[r] = ec2._permute_ops(groups["Q8"], rng.permutation(8))
            branches[r] = ec2.BALANCED_NONHOM_BRANCH
        elif which == 1:
            tables[r] = ec2._permute_ops(groups["Z4xZ2"], rng.permutation(8))
            branches[r] = ec2.BALANCED_NONHOM_BRANCH
        else:
            base = latin_test[int(rng.integers(len(latin_test)))]
            tables[r] = ec2._permute_ops(base, rng.permutation(8))
            branches[r] = ec2._random_balanced_branch(rng)
    return tables, branches


def _compute_first_hit(states_gt, goals):
    bsz, horizon = states_gt.shape
    out = np.full(bsz, -1, dtype=np.int64)
    for r in range(bsz):
        hits = np.flatnonzero(states_gt[r] == goals[r])
        if len(hits):
            out[r] = int(hits[0]) + 1
    return out


def _sample_avoid(rng, forbidden):
    pool = [s for s in range(8) if s not in forbidden]
    return int(pool[int(rng.integers(len(pool)))])


def generate_training_d2_batch(seed, step, size=TRACE_BATCH_SIZE, k=12):
    """Train-only d<=2 batch: train algebras, TRAIN_GOALS={1,2,4,7}, zero halt bits."""
    rng = np.random.default_rng([seed, 9901, step])
    node_ids = np.stack([rng.choice(512, k, replace=False) for _ in range(size)])
    op_ids = np.stack([rng.choice(512, 8, replace=False) for _ in range(size)])
    tables, branches = _draw_train_algebras(rng, size)
    goals = np.array([TRAIN_GOALS[int(rng.integers(len(TRAIN_GOALS)))] for _ in range(size)])

    # Balanced regimes: ~1/3 hit@1, ~1/3 first-hit@2, ~1/3 no-hit within d=2.
    regimes = np.arange(size) % 3
    rng.shuffle(regimes)
    target_states = np.empty((size, 2), dtype=np.int64)
    for r in range(size):
        g = int(goals[r])
        reg = int(regimes[r])
        if reg == 0:
            target_states[r, 0] = g
            target_states[r, 1] = int(rng.integers(8))
        elif reg == 1:
            target_states[r, 0] = _sample_avoid(rng, {g})
            target_states[r, 1] = g
        else:
            target_states[r, 0] = _sample_avoid(rng, {g})
            target_states[r, 1] = _sample_avoid(rng, {g})

    fields, start, route, states = _plant_ec5_from_states(rng, k, tables, branches, target_states)
    fh = _compute_first_hit(states, goals)
    return EC5Batch(node_ids, op_ids, fields, start, tables, branches, goals, 2, route, states, fh)


def _crossed_shuffled_goal_hits(rng, goal_pool, hit_lo, hit_hi, n):
    """Exact balanced Cartesian product of (goal, hit_time), independently shuffled."""
    grid = [(int(g), int(t)) for g in goal_pool for t in range(hit_lo, hit_hi + 1)]
    if n >= len(grid) and n % len(grid) == 0:
        pairs = grid * (n // len(grid))
    else:
        perm_grid = [grid[i] for i in rng.permutation(len(grid))]
        pairs = [perm_grid[i % len(perm_grid)] for i in range(n)]
    order = rng.permutation(n)
    return [pairs[int(i)] for i in order]


def generate_budget_ladder_batch(seed, stratum_n=STRATUM_N, k=20):
    """5 matched strata S1..S16 with crossed & independently shuffled (goal, hit_time)."""
    rng = np.random.default_rng([seed, 9911])
    ranges = ((1, 1, 1), (2, 2, 2), (4, 3, 4), (8, 5, 8), (16, 9, 16))
    size = len(ranges) * stratum_n
    horizon = 16
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(size)])
    op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(size)])
    tables, branches = _draw_unseen_algebras(rng, size)
    goals = np.empty(size, dtype=np.int64)
    strata = np.empty(size, dtype=np.int64)
    target_states = np.empty((size, horizon), dtype=np.int64)
    expected_fh = np.empty(size, dtype=np.int64)

    row = 0
    for tag, lo, hi in ranges:
        pairs = _crossed_shuffled_goal_hits(rng, TEST_GOALS, lo, hi, stratum_n)
        for g, t_star in pairs:
            goals[row] = g
            strata[row] = tag
            expected_fh[row] = t_star
            for t in range(1, horizon + 1):
                if t < t_star:
                    target_states[row, t - 1] = _sample_avoid(rng, {g})
                elif t == t_star:
                    target_states[row, t - 1] = g
                else:
                    target_states[row, t - 1] = int(rng.integers(8))
            row += 1

    fields, start, route, states = _plant_ec5_from_states(rng, k, tables, branches, target_states)
    fh = _compute_first_hit(states, goals)
    if not np.array_equal(fh, expected_fh):
        raise ValueError("budget-ladder first-hit invariant violated")
    return EC5Batch(
        node_ids, op_ids, fields, start, tables, branches, goals, horizon, route, states, fh, strata
    )


def generate_pair_same_path_diff_goal(seed, n_pairs=PANEL_N, k=20):
    """Identical graph, op cartridge, start & ops; ONLY held-out goal_A != goal_B, t*_A != t*_B."""
    rng = np.random.default_rng([seed, 9912])
    horizon = 16
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(n_pairs)])
    op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(n_pairs)])
    tables, branches = _draw_unseen_algebras(rng, n_pairs)
    goals_a = np.empty(n_pairs, dtype=np.int64)
    goals_b = np.empty(n_pairs, dtype=np.int64)
    exp_a = np.empty(n_pairs, dtype=np.int64)
    exp_b = np.empty(n_pairs, dtype=np.int64)
    target_states = np.empty((n_pairs, horizon), dtype=np.int64)

    for r in range(n_pairs):
        ga, gb = rng.choice(TEST_GOALS, 2, replace=False)
        ta, tb = rng.choice(np.arange(1, horizon + 1), 2, replace=False)
        ga, gb, ta, tb = int(ga), int(gb), int(ta), int(tb)
        goals_a[r], goals_b[r] = ga, gb
        exp_a[r], exp_b[r] = ta, tb
        t1, g1, t2, g2 = (ta, ga, tb, gb) if ta < tb else (tb, gb, ta, ga)
        for t in range(1, horizon + 1):
            if t < t1:
                target_states[r, t - 1] = _sample_avoid(rng, {g1, g2})
            elif t == t1:
                target_states[r, t - 1] = g1
            elif t < t2:
                target_states[r, t - 1] = _sample_avoid(rng, {g2})
            elif t == t2:
                target_states[r, t - 1] = g2
            else:
                target_states[r, t - 1] = int(rng.integers(8))

    fields, start, route, states = _plant_ec5_from_states(rng, k, tables, branches, target_states)
    fh_a = _compute_first_hit(states, goals_a)
    fh_b = _compute_first_hit(states, goals_b)
    if not (np.array_equal(fh_a, exp_a) and np.array_equal(fh_b, exp_b) and (fh_a != fh_b).all()):
        raise ValueError("pair-same-path-diff-goal invariant violated")
    side_a = EC5Batch(
        node_ids, op_ids, fields, start, tables, branches, goals_a, horizon, route, states, fh_a
    )
    side_b = EC5Batch(
        node_ids.copy(),
        op_ids.copy(),
        fields.copy(),
        start.copy(),
        tables.copy(),
        branches.copy(),
        goals_b,
        horizon,
        route.copy(),
        states.copy(),
        fh_b,
    )
    return EC5PairBatch(side_a, side_b)


def generate_pair_same_goal_diff_path(seed, n_pairs=PANEL_N, k=20):
    """Identical held-out goal & algebra family; different varying-op paths with t*_A != t*_B."""
    rng = np.random.default_rng([seed, 9913])
    horizon = 16
    goals = np.array([TEST_GOALS[r % len(TEST_GOALS)] for r in range(n_pairs)], dtype=np.int64)
    exp_a = np.empty(n_pairs, dtype=np.int64)
    exp_b = np.empty(n_pairs, dtype=np.int64)
    for r in range(n_pairs):
        ta, tb = rng.choice(np.arange(1, horizon + 1), 2, replace=False)
        exp_a[r], exp_b[r] = int(ta), int(tb)

    def _build_side(exp_fh):
        node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(n_pairs)])
        op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(n_pairs)])
        tables, branches = _draw_unseen_algebras(rng, n_pairs)
        ts = np.empty((n_pairs, horizon), dtype=np.int64)
        for r in range(n_pairs):
            g, t_star = int(goals[r]), int(exp_fh[r])
            for t in range(1, horizon + 1):
                if t < t_star:
                    ts[r, t - 1] = _sample_avoid(rng, {g})
                elif t == t_star:
                    ts[r, t - 1] = g
                else:
                    ts[r, t - 1] = int(rng.integers(8))
        fields, start, route, states = _plant_ec5_from_states(rng, k, tables, branches, ts)
        fh = _compute_first_hit(states, goals)
        if not np.array_equal(fh, exp_fh):
            raise ValueError("pair-same-goal-diff-path invariant violated")
        return EC5Batch(
            node_ids,
            op_ids,
            fields,
            start,
            tables,
            branches,
            goals.copy(),
            horizon,
            route,
            states,
            fh,
        )

    side_a = _build_side(exp_a)
    side_b = _build_side(exp_b)
    if not ((side_a.goal == side_b.goal).all() and (side_a.first_hit != side_b.first_hit).all()):
        raise ValueError("pair-same-goal-diff-path cross-side invariant violated")
    return EC5PairBatch(side_a, side_b)


def generate_exact_hit_panel(seed, salt, n=PANEL_N, *, k, horizon, hit_lo, hit_hi, goal_pool):
    """Varying-op panel with crossed & independently shuffled (goal, hit_time) in [hit_lo, hi]."""
    rng = np.random.default_rng([seed, salt])
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(n)])
    op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(n)])
    tables, branches = _draw_unseen_algebras(rng, n)
    pairs = _crossed_shuffled_goal_hits(rng, goal_pool, hit_lo, hit_hi, n)
    goals = np.array([g for g, _ in pairs], dtype=np.int64)
    exp_fh = np.array([t_star for _, t_star in pairs], dtype=np.int64)
    ts = np.empty((n, horizon), dtype=np.int64)
    for r, (g, t_star) in enumerate(pairs):
        for t in range(1, horizon + 1):
            if t < t_star:
                ts[r, t - 1] = _sample_avoid(rng, {g})
            elif t == t_star:
                ts[r, t - 1] = g
            else:
                ts[r, t - 1] = int(rng.integers(8))
    fields, start, route, states = _plant_ec5_from_states(rng, k, tables, branches, ts)
    fh = _compute_first_hit(states, goals)
    if not np.array_equal(fh, exp_fh):
        raise ValueError(f"exact-hit panel salt={salt} invariant violated")
    return EC5Batch(
        node_ids, op_ids, fields, start, tables, branches, goals, horizon, route, states, fh
    )


def generate_midword_hit_panel(seed, n=PANEL_N, k=20):
    """Planted horizon-16 path visits held-out goal at t* in 2..10 AND again at t2 >= t*+2."""
    rng = np.random.default_rng([seed, 9916])
    horizon = 16
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(n)])
    op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(n)])
    tables, branches = _draw_unseen_algebras(rng, n)
    pairs = _crossed_shuffled_goal_hits(rng, TEST_GOALS, 2, 10, n)
    goals = np.array([g for g, _ in pairs], dtype=np.int64)
    exp_fh = np.array([t_star for _, t_star in pairs], dtype=np.int64)
    ts = np.empty((n, horizon), dtype=np.int64)
    for r, (g, t_star) in enumerate(pairs):
        t2 = int(rng.integers(t_star + 2, horizon + 1))  # guaranteed >= t* + 2
        for t in range(1, horizon + 1):
            if t < t_star:
                ts[r, t - 1] = _sample_avoid(rng, {g})
            elif t in (t_star, t2):
                ts[r, t - 1] = g
            elif t == t_star + 1:
                ts[r, t - 1] = _sample_avoid(rng, {g})
            else:
                ts[r, t - 1] = int(rng.integers(8))
    fields, start, route, states = _plant_ec5_from_states(rng, k, tables, branches, ts)
    fh = _compute_first_hit(states, goals)
    if not np.array_equal(fh, exp_fh):
        raise ValueError("adv-midword-hit invariant violated")
    # Confirm second hit actually exists after t* + 1 on every example.
    for r in range(n):
        later = np.flatnonzero(states[r, exp_fh[r] :] == goals[r])
        if not len(later):
            raise ValueError("adv-midword-hit missing second hit")
    return EC5Batch(
        node_ids, op_ids, fields, start, tables, branches, goals, horizon, route, states, fh
    )


def generate_unreachable_panel(seed, salt, n=PANEL_N, *, k, horizon):
    """Varying-op routed path of length horizon that NEVER visits held-out goal (first_hit=-1)."""
    rng = np.random.default_rng([seed, salt])
    node_ids = np.stack([rng.choice(512, k, replace=False) + 512 for _ in range(n)])
    op_ids = np.stack([rng.choice(512, 8, replace=False) + 512 for _ in range(n)])
    tables, branches = _draw_unseen_algebras(rng, n)
    goals = np.array([TEST_GOALS[r % len(TEST_GOALS)] for r in range(n)], dtype=np.int64)
    ts = np.empty((n, horizon), dtype=np.int64)
    for r in range(n):
        g = int(goals[r])
        for t in range(horizon):
            ts[r, t] = _sample_avoid(rng, {g})
    fields, start, route, states = _plant_ec5_from_states(rng, k, tables, branches, ts)
    fh = _compute_first_hit(states, goals)
    if not (fh == -1).all():
        raise ValueError("unreachable panel accidentally hit goal")
    return EC5Batch(
        node_ids, op_ids, fields, start, tables, branches, goals, horizon, route, states, fh
    )


# --- Models: H-sem (33p), H-count (233p), GRU-sem (1,053p) ---


class SemanticHaltHead(nn.Module):
    """33-param preselected H-sem head with declared isotropic metric interaction prior."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 8), nn.SiLU(), nn.Linear(8, 1))

    def forward(self, h_unit, g_unit):
        dot = (h_unit * g_unit).sum(dim=-1, keepdim=True)
        sq_dist = (h_unit - g_unit).square().sum(dim=-1, keepdim=True)
        feats = torch.cat((dot, sq_dist), dim=-1)
        return self.net(feats).squeeze(-1)


def count_cue_features(step_t, goal_oh, op_q, br_read):
    """27-dim non-state cue vector for H-count (strictly zero access to latent state h_t)."""
    bsz = goal_oh.size(0)
    dev, dt = goal_oh.device, goal_oh.dtype
    tf = float(step_t)
    step_vec = torch.tensor(
        [tf / 32.0, 1.0 / tf, math.sin(tf), math.cos(tf), math.sin(tf / 2.0), math.cos(tf / 2.0)],
        device=dev,
        dtype=dt,
    ).expand(bsz, -1)
    return torch.cat((step_vec, goal_oh, op_q, br_read), dim=-1)


class CountHaltHead(nn.Module):
    """233-param non-state cue control (step encodings + goal_oh + op_q + br_read; no h_t)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(27, 8), nn.SiLU(), nn.Linear(8, 1))

    def forward(self, step_t, goal_oh, op_q, br_read):
        return self.net(count_cue_features(step_t, goal_oh, op_q, br_read)).squeeze(-1)


class GRUSemCore(nn.Module):
    """1,053-param matched GRU control with identical goal access and SemanticHaltHead."""

    def __init__(self, *, forced_start=False):
        super().__init__()
        self.forced_start = bool(forced_start)
        self.register_buffer("start", torch.tensor([1.0, 0.0, 1.0, 0.0]).repeat(3) / math.sqrt(6))
        self.query_proj = nn.Linear(12, 8)
        self.gru = nn.GRUCell(8, 12)
        self.decoder = c3.CosineHead(12, 8, bias=False)
        self.branch_head = nn.Linear(13, 1)
        self.halt_head = nn.Linear(13, 1)
        self.sem_halt = SemanticHaltHead()

    def encode_goal(self, goal_oh):
        h0 = self.start.expand(goal_oh.size(0), -1)
        return F.normalize(self.gru(goal_oh, h0), dim=-1, eps=1e-6)


def encode_goal_for_core(core, goal_oh):
    """Map goal record through the core's own state operator (zero extra goal params)."""
    if isinstance(core, GRUSemCore):
        return core.encode_goal(goal_oh)
    if isinstance(core, ec2.GRUCayleyCore):
        h0 = core.start.expand(goal_oh.size(0), -1)
        return F.normalize(core.gru(goal_oh, h0), dim=-1, eps=1e-6)
    return F.normalize(core.state_embed(goal_oh), dim=-1, eps=1e-6)


@torch.no_grad()
def probe_frozen_similarity_and_hsem(core, h_sem=None):
    """Report 8x8 frozen prototype cosine similarity and H-sem decision table (#6184)."""
    core.eval()
    h_proto = F.normalize(core.state_embed.weight.T, dim=-1, eps=1e-6)  # (8, 12)
    sim = (h_proto @ h_proto.T).cpu()
    eye = torch.eye(8, dtype=torch.bool)
    min_match_sim = float(sim.diag().min().item())
    max_nonmatch_sim = float(sim[~eye].max().item())
    out = {
        "similarity_8x8": [[round(float(x), 6) for x in row] for row in sim.tolist()],
        "min_match_sim": min_match_sim,
        "max_nonmatch_sim": max_nonmatch_sim,
        "sim_margin": min_match_sim - max_nonmatch_sim,
        "h_sem": None,
    }
    if h_sem is not None:
        h_sem.eval()
        dev = h_proto.device
        h_i = h_proto[:, None, :].expand(8, 8, 12).reshape(64, 12)
        g_j = h_proto[None, :, :].expand(8, 8, 12).reshape(64, 12)
        logits = h_sem(h_i.to(dev), g_j.to(dev)).reshape(8, 8).cpu()
        dec = (logits >= 0).long()
        min_match_l = float(logits.diag().min().item())
        max_nonmatch_l = float(logits[~eye].max().item())
        train_idx = torch.tensor(TRAIN_GOALS, dtype=torch.long)
        test_idx = torch.tensor(TEST_GOALS, dtype=torch.long)
        out["h_sem"] = {
            "logits_8x8": [[round(float(x), 6) for x in row] for row in logits.tolist()],
            "decisions_8x8": dec.tolist(),
            "min_match_logit": min_match_l,
            "max_nonmatch_logit": max_nonmatch_l,
            "logit_margin": min_match_l - max_nonmatch_l,
            "match_acc": int(dec.diag().sum().item()),
            "nonmatch_reject": int((dec[~eye] == 0).sum().item()),
            "train_goals_match_acc": int(dec[train_idx, train_idx].sum().item()),
            "test_goals_match_acc": int(dec[test_idx, test_idx].sum().item()),
            "exact_8x8": bool(
                int(dec.diag().sum().item()) == 8 and int((dec[~eye] == 0).sum().item()) == 56
            ),
        }
    return out


_GRU_STREAM_DIGEST_CACHE = {}


def expected_gru_stream_digest(seed, steps, batch_size):
    """Deterministic SHA-256 digest of the exact GRU-sem training batches consumed (#6184)."""
    key = (int(seed), int(steps), int(batch_size))
    if key not in _GRU_STREAM_DIGEST_CACHE:
        h = hashlib.sha256()
        for i in range(steps):
            h.update(digest_ec5_batch(generate_training_d2_batch(seed, i, size=batch_size, k=12)))
        _GRU_STREAM_DIGEST_CACHE[key] = h.hexdigest()
    return _GRU_STREAM_DIGEST_CACHE[key]


# --- Real-read-cap rollout with hidden T and exact realized-read accounting ---


@torch.no_grad()
def rollout_capped(
    core,
    mode,
    batch,
    device,
    *,
    max_reads_t,
    halt_head=None,
    read_counter=None,
):
    """Execute frozen core under real read cap T (T hidden from model); active-only reads."""
    if (batch.fields[:, :, 3] != 0).any():
        raise ValueError("rollout_capped requires zero stored halt bits")
    if mode == "gold-sym":
        return interpret_ec5_gold(
            batch.fields, batch.start, batch.table, batch.branch, batch.goal, max_reads_t
        )

    core.eval()
    if halt_head is not None:
        halt_head.eval()

    g_keys, g_pay, start_q = ec2.build_graph_tensors(batch, device)
    op_keys, op_vals = ec2.build_op_payload(batch, batch.table, batch.branch, device)
    bsz = len(batch.start)
    goals_t = torch.as_tensor(batch.goal, device=device, dtype=torch.long)
    goal_oh = F.one_hot(goals_t, 8).to(g_keys.dtype)
    g_unit = encode_goal_for_core(core, goal_oh) if mode in ("H-sem", "GRU-sem") else None

    is_gru = isinstance(core, (ec2.GRUCayleyCore, GRUSemCore))
    forced_start = getattr(core, "forced_start", False)
    e0_single = F.one_hot(torch.zeros(1, dtype=torch.long, device=device), 8).to(g_keys.dtype)

    query = start_q.clone()
    h = core.start.expand(bsz, -1).clone()
    alive = torch.ones(bsz, dtype=torch.bool, device=device)
    stopped = torch.zeros(bsz, dtype=torch.bool, device=device)
    stop_step = torch.zeros(bsz, dtype=torch.long, device=device)
    realized_reads = torch.zeros(bsz, dtype=torch.long, device=device)
    pred = torch.full((bsz,), -1, dtype=torch.long, device=device)
    addrs = torch.full((bsz, max_reads_t), -1, dtype=torch.int8, device=device)

    for t in range(1, max_reads_t + 1):
        active = torch.nonzero(alive, as_tuple=False).squeeze(1)
        if active.numel() == 0:
            break
        n_act = int(active.numel())
        realized_reads[active] += 1
        if read_counter is not None:
            read_counter["graph_reads"] = read_counter.get("graph_reads", 0) + n_act
            read_counter["op_reads"] = read_counter.get("op_reads", 0) + n_act

        # Graph read strictly on active rows.
        q_act = query[active]
        gk_act = g_keys[active]
        gp_act = g_pay[active]
        addr_scores = (q_act[:, None] @ gk_act.transpose(1, 2)).squeeze(1)
        addr_idx = addr_scores.argmax(-1)
        addrs[active, t - 1] = unique(addr_scores).to(torch.int8)
        payload = gp_act[torch.arange(n_act, device=device), addr_idx]
        left, right, op_q, halt_bit = payload.split([WIDTH, WIDTH, ec2.OP_WIDTH, 1], -1)

        # Op cartridge read strictly on active rows (slot-factored).
        h_act = h[active]
        if t == 1 and forced_start:
            s_q = e0_single.expand(n_act, -1)
        elif t >= 2 and getattr(core, "tied_recurrence", False):
            s_q = hard_select(core._recurrent_logits(h_act), False)
        else:
            s_q = hard_select(core.query_proj(h_act), False)

        ok_act = op_keys[active]
        ov_act = op_vals[active]
        val = ec2.read_op_cartridge(("slot-factored", ok_act, ov_act, {}), s_q, op_q, False)
        next_s, br_read = val.split([8, 1], -1)

        if is_gru:
            h_next = core.gru(next_s, h_act)
        else:
            h_next = F.normalize(core.state_embed(next_s), dim=-1, eps=1e-6)
        h[active] = h_next

        dec_logits = core.decoder(h_next)
        dec_pred = unique(dec_logits)

        # Evaluate HALT predicate (T is NEVER passed!).
        if mode == "decoded-sym":
            halt_now = dec_pred == goals_t[active]
        elif mode == "H-bit-zero":
            halt_now = core.halt_head(torch.cat((halt_bit, h_next), 1))[:, 0] >= 0
        elif mode == "H-count":
            halt_now = halt_head(t, goal_oh[active], op_q, br_read) >= 0
        elif mode == "H-count-zero-goal":
            halt_now = halt_head(t, torch.zeros_like(goal_oh[active]), op_q, br_read) >= 0
        elif mode == "H-sem":
            h_u = F.normalize(h_next, dim=-1, eps=1e-6)
            halt_now = halt_head(h_u, g_unit[active]) >= 0
        elif mode == "GRU-sem":
            h_u = F.normalize(h_next, dim=-1, eps=1e-6)
            halt_now = core.sem_halt(h_u, g_unit[active]) >= 0
        else:
            raise ValueError(f"unknown rollout mode: {mode!r}")

        hit_local = torch.nonzero(halt_now, as_tuple=False).squeeze(1)
        if hit_local.numel() > 0:
            hit_global = active[hit_local]
            stopped[hit_global] = True
            stop_step[hit_global] = t
            pred[hit_global] = dec_pred[hit_local]
            alive[hit_global] = False

        cont_local = torch.nonzero(~halt_now, as_tuple=False).squeeze(1)
        if cont_local.numel() > 0:
            gate = core.branch_head(
                torch.cat((br_read[cont_local], h_next[cont_local]), 1)
            )[:, 0]
            sel = bit(gate, False)[:, None]
            query[active[cont_local]] = (
                left[cont_local] * (1 - sel) + right[cont_local] * sel
            )

    return {
        "stopped": stopped.cpu().numpy(),
        "stop_step": stop_step.cpu().numpy(),
        "realized_reads": realized_reads.cpu().numpy(),
        "pred": pred.cpu().numpy(),
        "addr": addrs.cpu().numpy(),
    }


# --- Frozen trace caching & head training ---


@torch.no_grad()
def extract_frozen_traces(core, seed, n_batches, batch_size, device):
    """Extract and cache d<=2 frozen core traces once per seed (paired for H-sem & H-count)."""
    core.eval()
    h1_l, h2_l, gl_l, goh_l = [], [], [], []
    oq1_l, oq2_l, br1_l, br2_l = [], [], [], []
    y1_l, y2_l = [], []
    seals = []
    forced_start = getattr(core, "forced_start", False)
    e0_single = F.one_hot(torch.zeros(1, dtype=torch.long, device=device), 8)

    for step in range(n_batches):
        b = generate_training_d2_batch(seed, step, size=batch_size, k=12)
        seals.append(digest_ec5_batch(b))
        g_keys, g_pay, start_q = ec2.build_graph_tensors(b, device)
        op_keys, op_vals = ec2.build_op_payload(b, b.table, b.branch, device)
        bsz = len(b.start)
        rows = torch.arange(bsz, device=device)
        goals_t = torch.as_tensor(b.goal, device=device, dtype=torch.long)
        goal_oh = F.one_hot(goals_t, 8).to(g_keys.dtype)
        g_unit = encode_goal_for_core(core, goal_oh)

        # Hop 1
        h0 = core.start.expand(bsz, -1)
        addr1 = (start_q[:, None] @ g_keys.transpose(1, 2)).squeeze(1).argmax(-1)
        pay1 = g_pay[rows, addr1]
        left1, right1, op_q1, _ = pay1.split([WIDTH, WIDTH, ec2.OP_WIDTH, 1], -1)
        s_q1 = (
            e0_single.to(g_keys.dtype).expand(bsz, -1)
            if forced_start
            else hard_select(core.query_proj(h0), False)
        )
        val1 = ec2.read_op_cartridge(("slot-factored", op_keys, op_vals, {}), s_q1, op_q1, False)
        next_s1, br1 = val1.split([8, 1], -1)
        h1 = F.normalize(core.state_embed(next_s1), dim=-1, eps=1e-6)
        gate1 = core.branch_head(torch.cat((br1, h1), 1))[:, 0]
        sel1 = bit(gate1, False)[:, None]
        q2 = left1 * (1 - sel1) + right1 * sel1

        # Hop 2
        addr2 = (q2[:, None] @ g_keys.transpose(1, 2)).squeeze(1).argmax(-1)
        pay2 = g_pay[rows, addr2]
        _, _, op_q2, _ = pay2.split([WIDTH, WIDTH, ec2.OP_WIDTH, 1], -1)
        if getattr(core, "tied_recurrence", False):
            s_q2 = hard_select(core._recurrent_logits(h1), False)
        else:
            s_q2 = hard_select(core.query_proj(h1), False)
        val2 = ec2.read_op_cartridge(("slot-factored", op_keys, op_vals, {}), s_q2, op_q2, False)
        next_s2, br2 = val2.split([8, 1], -1)
        h2 = F.normalize(core.state_embed(next_s2), dim=-1, eps=1e-6)

        y1 = torch.as_tensor((b.states_gt[:, 0] == b.goal).astype(np.float32), device=device)
        y2 = torch.as_tensor((b.states_gt[:, 1] == b.goal).astype(np.float32), device=device)

        h1_l.append(h1.cpu())
        h2_l.append(h2.cpu())
        gl_l.append(g_unit.cpu())
        goh_l.append(goal_oh.cpu())
        oq1_l.append(op_q1.cpu())
        oq2_l.append(op_q2.cpu())
        br1_l.append(br1.cpu())
        br2_l.append(br2.cpu())
        y1_l.append(y1.cpu())
        y2_l.append(y2.cpu())

    cache = {
        "h1": torch.cat(h1_l, 0),
        "h2": torch.cat(h2_l, 0),
        "g_unit": torch.cat(gl_l, 0),
        "goal_oh": torch.cat(goh_l, 0),
        "op_q1": torch.cat(oq1_l, 0),
        "op_q2": torch.cat(oq2_l, 0),
        "br1": torch.cat(br1_l, 0),
        "br2": torch.cat(br2_l, 0),
        "y1": torch.cat(y1_l, 0),
        "y2": torch.cat(y2_l, 0),
    }
    digest = hashlib.sha256(b"".join(seals)).hexdigest()
    return cache, digest


def _head_lr(step_idx, total_steps):
    if total_steps <= 1:
        return HEAD_LR_MAX
    frac = step_idx / (total_steps - 1)
    return HEAD_LR_MIN + 0.5 * (HEAD_LR_MAX - HEAD_LR_MIN) * (1.0 + math.cos(math.pi * frac))


def fit_cached_head(head, mode, cache, seed, steps, batch_size, device, progress):
    """Train H-sem or H-count on paired cached frozen traces (first-hit BCE on d<=2)."""
    head.to(device)
    head.train()
    opt = torch.optim.AdamW(head.parameters(), lr=HEAD_LR_MAX, weight_decay=0.0)
    n_total = int(cache["h1"].size(0))
    rng = np.random.default_rng([seed, 9951])
    gpu_cache = {k: v.to(device) for k, v in cache.items()}

    for i in range(steps):
        idx = torch.as_tensor(rng.integers(0, n_total, size=batch_size), device=device)
        lr = _head_lr(i, steps)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)

        y1 = gpu_cache["y1"][idx]
        y2 = gpu_cache["y2"][idx]
        m2 = y1 < 0.5  # step 2 only reached when step 1 did not hit (first-hit semantics)

        if mode == "H-sem":
            g_u = gpu_cache["g_unit"][idx]
            l1 = head(gpu_cache["h1"][idx], g_u)
            l2 = head(gpu_cache["h2"][idx], g_u)
        elif mode == "H-count":
            goh = gpu_cache["goal_oh"][idx]
            l1 = head(1, goh, gpu_cache["op_q1"][idx], gpu_cache["br1"][idx])
            l2 = head(2, goh, gpu_cache["op_q2"][idx], gpu_cache["br2"][idx])
        else:
            raise ValueError(mode)

        loss1 = F.binary_cross_entropy_with_logits(l1, y1)
        loss2_raw = F.binary_cross_entropy_with_logits(l2, y2, reduction="none")
        loss2 = (loss2_raw * m2.float()).sum() / m2.float().sum().clamp(min=1.0)
        loss = loss1 + loss2
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            head.parameters(), 1.0, error_if_nonfinite=True, foreach=False
        )
        opt.step()

        if i == 0 or (i + 1) % 200 == 0 or i + 1 == steps:
            progress(
                {
                    "step": i + 1,
                    "loss": float(loss.item()),
                    "loss1": float(loss1.item()),
                    "loss2": float(loss2.item()),
                    "grad": float(norm.item()),
                    "lr": float(lr),
                }
            )


def gru_sem_train_step(model, opt, b, step_idx, total_steps, device):
    """One paired training step for matched GRU-sem control (shared with projector)."""
    opt.zero_grad(set_to_none=True)
    lr = learning_rate(step_idx, total_steps)
    opt.param_groups[0]["lr"] = lr

    g_keys, g_pay, start_q = ec2.build_graph_tensors(b, device)
    op_keys, op_vals = ec2.build_op_payload(b, b.table, b.branch, device)
    o_bank, _, _ = ec2.store_op_cartridge(op_keys, op_vals, "slot-factored")
    bsz = len(b.start)
    goals_t = torch.as_tensor(b.goal, device=device, dtype=torch.long)
    goal_oh = F.one_hot(goals_t, 8).to(g_keys.dtype)
    g_unit = model.encode_goal(goal_oh)
    e0_single = F.one_hot(torch.zeros(1, dtype=torch.long, device=device), 8).to(g_keys.dtype)

    query = start_q
    h = model.start.expand(bsz, -1)
    br_logits, sem_logits, dec_logits, addrs = [], [], [], []
    for t in range(2):
        addr = (query[:, None] @ g_keys.transpose(1, 2)).squeeze(1)
        payload = (hard_select(8 * addr, True)[:, None] @ g_pay).squeeze(1)
        left, right, op_q, _ = payload.split([WIDTH, WIDTH, ec2.OP_WIDTH, 1], -1)
        if t == 0 and model.forced_start:
            s_q = e0_single.expand(bsz, -1)
        else:
            s_q = hard_select(model.query_proj(h), True)
        val = ec2.read_op_cartridge(o_bank, s_q, op_q, True)
        next_s, br_read = val.split([8, 1], -1)
        h = model.gru(next_s, h)
        h_u = F.normalize(h, dim=-1, eps=1e-6)
        dec_logits.append(model.decoder(h))
        sem_logits.append(model.sem_halt(h_u, g_unit))
        gate = model.branch_head(torch.cat((br_read, h), 1))[:, 0]
        br_logits.append(gate)
        sel = bit(gate, True)[:, None]
        query = left * (1 - sel) + right * sel
        addrs.append(unique(addr))

    br_t = torch.stack(br_logits, 1)
    sem_t = torch.stack(sem_logits, 1)
    dec_t = torch.stack(dec_logits, 1)
    addr_t = torch.stack(addrs, 1)

    route_gt = torch.as_tensor(b.route_gt, device=device)
    states_gt = torch.as_tensor(b.states_gt, device=device)
    br_gt = torch.as_tensor(
        b.branch[np.arange(bsz)[:, None], b.states_gt], device=device, dtype=torch.float32
    )
    y_hit = (states_gt == goals_t[:, None]).float()
    valid = (addr_t == route_gt).int().cumprod(1).bool()

    br_loss = F.binary_cross_entropy_with_logits(br_t[:, 0], br_gt[:, 0])
    sem1 = F.binary_cross_entropy_with_logits(sem_t[:, 0], y_hit[:, 0])
    m2 = valid[:, 1] & (y_hit[:, 0] < 0.5)
    sem2_raw = F.binary_cross_entropy_with_logits(sem_t[:, 1], y_hit[:, 1], reduction="none")
    sem2 = (sem2_raw * m2.float()).sum() / m2.float().sum().clamp(min=1.0)
    loss = br_loss + sem1 + sem2
    if step_idx >= total_steps // 5:
        ans1 = F.cross_entropy(dec_t[:, 0], states_gt[:, 0])
        ans2_raw = F.cross_entropy(dec_t[:, 1], states_gt[:, 1], reduction="none")
        ans2 = (ans2_raw * valid[:, 1].float()).sum() / valid[:, 1].float().sum().clamp(min=1)
        loss = loss + ans1 + ans2

    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
    )
    opt.step()
    return {
        "loss": float(loss.item()),
        "br_loss": float(br_loss.item()),
        "sem_loss": float((sem1 + sem2).item()),
        "grad": float(norm.item()),
        "lr": float(lr),
    }


def fit_gru_sem(model, seed, steps, batch_size, device, progress):
    """Train matched GRU-sem control end-to-end on d<=2 train algebras & TRAIN_GOALS."""
    model.to(device)
    model.train()
    opt = optimizer(model)
    seals = []
    for i in range(steps):
        b = generate_training_d2_batch(seed, i, size=batch_size, k=12)
        seals.append(digest_ec5_batch(b))
        row = gru_sem_train_step(model, opt, b, i, steps, device)
        if i == 0 or (i + 1) % 200 == 0 or i + 1 == steps:
            progress({"step": i + 1, **row})
    return hashlib.sha256(b"".join(seals)).hexdigest()


# --- Tamper-proof scoring from raw arrays ---


def score_ec5_arrays(stopped, stop_step, realized_reads, pred, addr, batch, max_reads_t):
    """Score full-prefix + first-stop + answer + strict padding/dtype/bounds validation."""
    n = len(batch.start)
    k_graph = int(batch.node_ids.shape[1])
    if stopped.dtype != np.bool_:
        raise ValueError(f"stopped must be bool dtype, got {stopped.dtype}")
    for arr_name, arr in (
        ("stop_step", stop_step),
        ("realized_reads", realized_reads),
        ("pred", pred),
        ("addr", addr),
    ):
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{arr_name} must be integer dtype, got {arr.dtype}")
    if stopped.shape != (n,) or stop_step.shape != (n,) or realized_reads.shape != (n,):
        raise ValueError("invalid ec5 decision array shape")
    if pred.shape != (n,) or addr.shape != (n, max_reads_t):
        raise ValueError("invalid ec5 pred/addr shape")
    if not ((realized_reads >= 1).all() and (realized_reads <= max_reads_t).all()):
        raise ValueError("realized_reads out of range 1..T")
    if not (realized_reads[stopped] == stop_step[stopped]).all():
        raise ValueError("stopped examples require realized_reads == stop_step")
    if not (realized_reads[~stopped] == max_reads_t).all():
        raise ValueError("timeout examples require realized_reads == max_reads_t")
    if not (stop_step[~stopped] == 0).all():
        raise ValueError("timeout examples require stop_step == 0")
    if not (pred[~stopped] == -1).all():
        raise ValueError("timeout examples require pred == -1")
    if not ((pred[stopped] >= -1).all() and (pred[stopped] <= 7).all()):
        raise ValueError("stopped pred out of valid range -1..7")

    fh = batch.first_hit
    goals = batch.goal
    rgt = batch.route_gt[:, :max_reads_t]
    t_idx = np.arange(max_reads_t)[None, :]
    active_mask = t_idx < realized_reads[:, None]
    if not ((addr[active_mask] >= -1).all() and (addr[active_mask] < k_graph).all()):
        raise ValueError(f"active address out of valid range -1..{k_graph - 1}")
    if not (addr[~active_mask] == -1).all():
        raise ValueError("post-stop address padding must remain -1 (#6182)")
    prefix_exec_ok = ((addr == rgt) | ~active_mask).all(axis=1)

    reach_within_t = (fh > 0) & (fh <= max_reads_t)
    unreach_or_gt_t = ~reach_within_t

    premature = np.where(reach_within_t, stopped & (stop_step < fh), stopped)
    missed = np.where(reach_within_t, (~stopped) | (stop_step > fh), False)
    stop_exact = reach_within_t & stopped & (stop_step == fh)
    answer_ok = stop_exact & (pred == goals)
    exact_joint = stop_exact & prefix_exec_ok & answer_ok

    timeout_ok = unreach_or_gt_t & (~stopped) & (realized_reads == max_reads_t)
    unreachable_joint = timeout_ok & prefix_exec_ok

    return (
        {
            "n": n,
            "max_reads_t": int(max_reads_t),
            "n_stopped": int(stopped.sum()),
            "n_reachable_in_t": int(reach_within_t.sum()),
            "n_unreachable_or_gt_t": int(unreach_or_gt_t.sum()),
            "premature": int(premature.sum()),
            "missed": int(missed.sum()),
            "stop_exact": int(stop_exact.sum()),
            "prefix_ok": int(prefix_exec_ok.sum()),
            "answer_ok": int(answer_ok.sum()),
            "exact_joint": int(exact_joint.sum()),
            "timeout_ok": int(timeout_ok.sum()),
            "unreachable_joint": int(unreachable_joint.sum()),
            "mean_realized_reads": float(realized_reads.mean()),
            "total_realized_reads": int(realized_reads.sum()),
        },
        {
            "exact_joint": exact_joint,
            "premature": premature,
            "missed": missed,
            "timeout_ok": timeout_ok,
            "unreachable_joint": unreachable_joint,
        },
    )


def score_budget_ladder(runs_by_t, batch):
    """Evaluate matched T_low < t* <= T_high gains, retention on t* <= T_low, and realized reads."""
    per_t = {}
    flags_by_t = {}
    for t_cap in BUDGET_CAPS:
        res = runs_by_t[t_cap]
        met, flg = score_ec5_arrays(
            res["stopped"],
            res["stop_step"],
            res["realized_reads"],
            res["pred"],
            res["addr"],
            batch,
            t_cap,
        )
        per_t[f"T{t_cap}"] = met
        flags_by_t[t_cap] = flg

    transitions = {}
    fh = batch.first_hit
    all_trans_ok = True
    for t_lo, t_hi in zip(BUDGET_CAPS[:-1], BUDGET_CAPS[1:], strict=True):
        matched = (fh > t_lo) & (fh <= t_hi)
        prior = (fh > 0) & (fh <= t_lo)
        n_m = int(matched.sum())
        n_p = int(prior.sum())

        lo_ej = int(flags_by_t[t_lo]["exact_joint"][matched].sum())
        lo_prem = int(flags_by_t[t_lo]["premature"][matched].sum())
        lo_to = int(flags_by_t[t_lo]["timeout_ok"][matched].sum())
        lo_uj = int(flags_by_t[t_lo]["unreachable_joint"][matched].sum())
        hi_ej = int(flags_by_t[t_hi]["exact_joint"][matched].sum())
        hi_prem = int(flags_by_t[t_hi]["premature"][matched].sum())
        hi_miss = int(flags_by_t[t_hi]["missed"][matched].sum())

        # Full-row truncation identity across ALL rows (proving T is hidden everywhere, #6182).
        r_lo = runs_by_t[t_lo]
        r_hi = runs_by_t[t_hi]
        exp_lo_stopped = r_hi["stopped"] & (r_hi["stop_step"] <= t_lo)
        exp_lo_step = np.where(exp_lo_stopped, r_hi["stop_step"], 0)
        exp_lo_reads = np.minimum(r_hi["realized_reads"], t_lo)
        exp_lo_pred = np.where(exp_lo_stopped, r_hi["pred"], -1)
        trunc_exact = bool(
            np.array_equal(r_lo["addr"], r_hi["addr"][:, :t_lo])
            and np.array_equal(r_lo["stopped"], exp_lo_stopped)
            and np.array_equal(r_lo["stop_step"], exp_lo_step)
            and np.array_equal(r_lo["realized_reads"], exp_lo_reads)
            and np.array_equal(r_lo["pred"], exp_lo_pred)
        )
        same_ej = np.array_equal(
            flags_by_t[t_lo]["exact_joint"][prior], flags_by_t[t_hi]["exact_joint"][prior]
        )
        retained_ok = bool(trunc_exact and same_ej)

        trans_pass = bool(
            n_m > 0
            and lo_ej == 0
            and lo_prem == 0
            and lo_to == n_m
            and lo_uj == n_m
            and hi_ej * 100 >= 98 * n_m
            and retained_ok
        )
        if not trans_pass:
            all_trans_ok = False
        transitions[f"T{t_lo}_to_T{t_hi}"] = {
            "n_matched": n_m,
            "n_prior": n_p,
            "low_exact_joint": lo_ej,
            "low_premature": lo_prem,
            "low_timeout_ok": lo_to,
            "low_prefix_timeout_ok": lo_uj,
            "high_exact_joint": hi_ej,
            "high_premature": hi_prem,
            "high_missed": hi_miss,
            "retention_exact": retained_ok,
            "pass": trans_pass,
        }

    means = [per_t[f"T{t}"]["mean_realized_reads"] for t in BUDGET_CAPS]
    reads_strictly_increasing = all(b > a for a, b in zip(means[:-1], means[1:], strict=True))
    return {
        "per_T": per_t,
        "transitions": transitions,
        "reads_strictly_increasing": reads_strictly_increasing,
        "ladder_pass": bool(all_trans_ok and reads_strictly_increasing),
    }


def reachable_panel_pass(met):
    """<=1% premature, <=1% missed, >=98% exact_joint (integer exact, no rounding)."""
    n = met["n"]
    return bool(
        n > 0
        and met["premature"] * 100 <= n
        and met["missed"] * 100 <= n
        and met["exact_joint"] * 100 >= 98 * n
    )


def pair_panel_pass(met_a, met_b, pair_exact_joint):
    """<=1% premature & missed across 2*n trials AND >=98% pair_exact_joint."""
    n_pairs = met_a["n"]
    n_trials = 2 * n_pairs
    prem = met_a["premature"] + met_b["premature"]
    miss = met_a["missed"] + met_b["missed"]
    return bool(
        n_pairs > 0
        and prem * 100 <= n_trials
        and miss * 100 <= n_trials
        and pair_exact_joint * 100 >= 98 * n_pairs
    )


def unreachable_panel_pass(met_16, met_32):
    """100% timeout (0 premature stops) and 100% unreachable_joint across both T=16 and T=32."""
    return bool(
        met_16["n"] > 0
        and met_32["n"] > 0
        and met_16["premature"] == 0
        and met_32["premature"] == 0
        and met_16["timeout_ok"] == met_16["n"]
        and met_32["timeout_ok"] == met_32["n"]
        and met_16["unreachable_joint"] == met_16["n"]
        and met_32["unreachable_joint"] == met_32["n"]
    )
