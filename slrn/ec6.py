"""E-C Phase D (I-034 / X4): rule induction, isotopy-split episodes, baselines, and masked B6b."""

import hashlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data.e1 import WIDTH, cap

from . import ec2, ec6_solver as sol
from .routing import unique

SEEDS = (891601, 891602, 891603, 891604, 891605, 891606, 891607, 891608)
N_STATES = 8
M_MAX = 40
OBS_DIM = 52  # len_oh(4) + s0_oh(8) + 4*op_oh(32) + end_oh(8)
QUERY_DIM = 16  # q_s_oh(8) + q_op_oh(8)
STRUCT_DIM = 24
ABSTAIN_CLASS = 8
HIGH_CONF_THRESH = 0.80

TRAIN_POOL_PER_SLICE = 400  # 6 slices -> 2,400 certified training episodes/seed
SMOKE_POOL_PER_SLICE = 24
TRAIN_STEPS = 4000
SMOKE_STEPS = 12
BATCH_SIZE = 64

FAMILIES_TEST = ("Q8", "Z4xZ2", "loops")
SLICES_TRAIN = (
    "depth0_direct",
    "d1_7of8",
    "d1_partial_line",
    "d1_partial_ambig",
    "d2_hop1",
    "d2_ambig",
)
SLICES_DET = ("d1_7of8", "d1_partial_line", "d2_hop1", "d2_hop2", "d2_hop3", "d2_hop4")
SLICES_AMBIG = ("d1_partial_ambig", "d2_ambig")
SLICES_PAIR = ("pair_d2_binding_swap", "pair_cf_changed", "pair_cf_unchanged", "pair_cf_det_ambig")
NEURAL_ARMS = (
    "set-inducer",
    "set-inducer-group-only",
    "transformer-inducer",
    "gru-inducer",
    "flat-mlp-inducer",
)
BASELINE_ARMS = (
    "exact-solver",
    "observed-only",
    "always-abstain",
    "missing-symbol",
    "endpoint-copy",
    "one-round-join",
    "prefix-coverage",
    "op-overlap-copy",
    "query-only-prior",
    "per-stratum-majority",
    "structure-cue-audit",
    "shuffle-ablation",
)
ALL_ARMS = NEURAL_ARMS + BASELINE_ARMS


def group_order_multiset(table):
    """Exact group isomorphism invariant for order-8 groups via reduced-loop element orders."""
    red = ec2.reduce_at(np.asarray(table, dtype=np.int64), 0, 0)
    orders = []
    for x in range(N_STATES):
        cur = x
        k = 1
        while cur != 0 and k <= N_STATES:
            cur = int(red[x, cur])
            k += 1
        orders.append(k)
    return tuple(sorted(orders))


@lru_cache
def isotopy_split_tables():
    """Pre-episode isotopy split of groups, loops, and filtered random Latin squares (#6240)."""
    groups = ec2.order8_groups()
    loops = ec2.nonassoc_loop_splits()
    val_sigs = loops["val_sigs"]
    test_sigs = loops["test_sigs"]
    forbidden_sigs = val_sigs | test_sigs

    rng = np.random.default_rng(106281)
    bases = (groups["D4"], groups["Z8"], groups["Z2_3"])
    rand_latin = []
    seen_sigs = set()
    attempts = 0
    while len(rand_latin) < 64:
        attempts += 1
        t = ec2._sample_random_loop(rng, bases[attempts % 3])
        # Apply random row/col/symbol permutations so random Latin tables are unreduced.
        pr = rng.permutation(N_STATES)
        pc = rng.permutation(N_STATES)
        ps = rng.permutation(N_STATES)
        t = ps[t[pr[:, None], pc[None, :]]]
        if not ec2.is_latin(t) or ec2.is_group_isotope(t):
            continue
        sig = ec2.isotopy_signature(t)
        if sig in forbidden_sigs or sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        rand_latin.append(t.astype(np.int64))

    return {
        "train_groups": np.stack([groups["D4"], groups["Z8"], groups["Z2_3"]], axis=0),
        "train_loops": loops["train"],
        "train_random_latin": np.stack(rand_latin, axis=0),
        "val_loops": loops["val"],
        "test_Q8": groups["Q8"][None, :, :],
        "test_Z4xZ2": groups["Z4xZ2"][None, :, :],
        "test_loops": loops["test"],
        "val_sigs": val_sigs,
        "test_sigs": test_sigs,
        "train_random_sigs": frozenset(seen_sigs),
        "train_group_orders": frozenset(
            group_order_multiset(groups[k]) for k in ("D4", "Z8", "Z2_3")
        ),
        "test_group_orders": frozenset(group_order_multiset(groups[k]) for k in ("Q8", "Z4xZ2")),
    }


@dataclass(frozen=True)
class Episode:
    observations: tuple[tuple[int, tuple[int, ...], int], ...]
    q_s: int
    q_op: int
    label: str  # "forced" or "abstain"
    target: int  # 0..7 if forced else ABSTAIN_CLASS (8)
    family: str
    slice_name: str
    proof_depth: int | None
    d1_only_forced: bool
    base_table: tuple[tuple[int, ...], ...]
    depth_tag: int | None = None


@dataclass(frozen=True)
class PairEpisode:
    """Paired satisfiable edit or two-record binding swap kept together in one split."""

    slice_name: str
    family: str
    side_a: tuple[Episode, ...]  # 1 ep for cf pairs, 3 eps for binding swap
    side_b: tuple[Episode, ...]  # 1 ep for cf pairs, 3 eps for binding swap


def _random_relabel_table(table, rng, raw_q_s, raw_q_op, desired_val=None):
    """Consistent state bijection pi_s (optionally value-balanced) + independent op bijection."""
    raw_val = int(table[raw_q_op, raw_q_s])
    if desired_val is None:
        pi_s = rng.permutation(N_STATES)
    else:
        others_in = [x for x in range(N_STATES) if x != raw_val]
        others_out = [x for x in range(N_STATES) if x != int(desired_val)]
        rng.shuffle(others_out)
        pi_s = np.empty(N_STATES, dtype=np.int64)
        pi_s[raw_val] = int(desired_val)
        for a, b in zip(others_in, others_out):
            pi_s[a] = b
    pi_u = rng.permutation(N_STATES)
    inv_s = np.argsort(pi_s)
    inv_u = np.argsort(pi_u)
    relab = pi_s[table[inv_u[:, None], inv_s[None, :]]]
    q_s = int(pi_s[raw_q_s])
    q_op = int(pi_u[raw_q_op])
    return relab, q_s, q_op


def relabel_episode(ep, rng):
    """Apply fresh random consistent state/op relabeling and observation shuffle."""
    pi_s = rng.permutation(N_STATES)
    pi_u = rng.permutation(N_STATES)
    inv_s = np.argsort(pi_s)
    inv_u = np.argsort(pi_u)
    obs = [
        (int(pi_s[s0]), tuple(int(pi_u[o]) for o in ops), int(pi_s[y]))
        for s0, ops, y in ep.observations
    ]
    rng.shuffle(obs)
    qs = int(pi_s[ep.q_s])
    qo = int(pi_u[ep.q_op])
    tgt = ABSTAIN_CLASS if ep.target == ABSTAIN_CLASS else int(pi_s[ep.target])
    t_arr = np.asarray(ep.base_table, dtype=np.int64)
    t_new = pi_s[t_arr[inv_u[:, None], inv_s[None, :]]]
    return Episode(
        observations=tuple(obs),
        q_s=qs,
        q_op=qo,
        label=ep.label,
        target=tgt,
        family=ep.family,
        slice_name=ep.slice_name,
        proof_depth=ep.proof_depth,
        d1_only_forced=ep.d1_only_forced,
        base_table=tuple(tuple(int(x) for x in row) for row in t_new),
        depth_tag=ep.depth_tag,
    )


def _table_tuple(arr):
    return tuple(tuple(int(x) for x in row) for row in arr)


def _pick_table(family, rng, *, group_only=False):
    bank = isotopy_split_tables()
    if family == "train":
        if group_only:
            arr = bank["train_groups"]
            return arr[int(rng.integers(len(arr)))]
        # Mix: 1/4 train groups, 3/8 train loops, 3/8 random non-group Latin squares.
        p = int(rng.integers(8))
        if p < 2:
            arr = bank["train_groups"]
        elif p < 5:
            arr = bank["train_loops"]
        else:
            arr = bank["train_random_latin"]
        return arr[int(rng.integers(len(arr)))]
    if family == "val":
        arr = bank["val_loops"]
        return arr[int(rng.integers(len(arr)))]
    if family == "Q8":
        return bank["test_Q8"][0]
    if family == "Z4xZ2":
        return bank["test_Z4xZ2"][0]
    if family == "loops":
        arr = bank["test_loops"]
        return arr[int(rng.integers(len(arr)))]
    raise ValueError(f"unknown family: {family}")


def _add_bg_direct(table, obs_set, rng, n_bg, forbid_cells, row_cap=None, col_cap=None):
    """Add n_bg background direct observations respecting forbidden cells and line caps."""
    row_cnt = [0] * N_STATES
    col_cnt = [0] * N_STATES
    for s0, ops, _ in obs_set:
        if len(ops) == 1:
            row_cnt[ops[0]] += 1
            col_cnt[s0] += 1
    cands = [
        (u, s)
        for u in range(N_STATES)
        for s in range(N_STATES)
        if (u, s) not in forbid_cells and (s, (u,), int(table[u, s])) not in obs_set
    ]
    rng.shuffle(cands)
    added = 0
    for u, s in cands:
        if added >= n_bg:
            break
        if row_cap is not None and u in row_cap and row_cnt[u] >= row_cap[u]:
            continue
        if col_cap is not None and s in col_cap and col_cnt[s] >= col_cap[s]:
            continue
        obs_set.add((s, (u,), int(table[u, s])))
        row_cnt[u] += 1
        col_cnt[s] += 1
        added += 1
    return added


def _new_stats_bucket():
    return {
        "episode_attempts": 0,
        "episode_accepted": 0,
        "episode_rej_unsat": 0,
        "episode_rej_shortcut": 0,
        "episode_rej_cert": 0,
        "candidate_attempts": 0,
        "candidate_rej_unsat": 0,
        "candidate_rej_cert": 0,
    }


def _word_prefix_counts(obs, qo):
    direct_cells = {(ops[0], s0) for s0, ops, _ in obs if len(ops) == 1}
    qb = qu = nb = nu = 0
    for s0, ops, _ in obs:
        if len(ops) >= 2:
            has_dir = (ops[0], s0) in direct_cells
            if ops[-1] == qo:
                if has_dir:
                    qb += 1
                else:
                    qu += 1
            else:
                if has_dir:
                    nb += 1
                else:
                    nu += 1
    return qb, qu, nb, nu


def _op_overlap_stats(obs, qs, qo):
    """Count non-q_op words outputting q_s and unbound q_op words matching their last op."""
    direct_cells = {(ops[0], s0) for s0, ops, _ in obs if len(ops) == 1}
    ops_to_qs = set()
    n_non_qop_to_qs = 0
    for _, ops, y in obs:
        if len(ops) >= 2 and ops[-1] != qo and y == qs:
            n_non_qop_to_qs += 1
            ops_to_qs.add(ops[-1])
    overlap_ends = [
        y
        for s0, ops, y in obs
        if len(ops) >= 2
        and ops[-1] == qo
        and (ops[0], s0) not in direct_cells
        and ops[0] in ops_to_qs
    ]
    return n_non_qop_to_qs, overlap_ends


def _gen_single_episode(
    slice_name, family, rng, desired_val, stats, *, group_only=False, depth_tag=None, stats_key=None
):
    """Generate and exact-solver-certify one Episode for `slice_name` with rejection logging."""
    key = stats_key if stats_key is not None else f"{family}:{slice_name}"
    st = stats.setdefault(key, _new_stats_bucket())
    for _ in range(800):
        st["episode_attempts"] += 1
        raw_t = _pick_table(family, rng, group_only=group_only)
        raw_qs = int(rng.integers(N_STATES))
        raw_qo = int(rng.integers(N_STATES))
        bal = None if slice_name in SLICES_AMBIG else desired_val
        t, qs, qo = _random_relabel_table(raw_t, rng, raw_qs, raw_qo, desired_val=bal)
        v_true = int(t[qo, qs])
        obs_set = set()

        if slice_name == "depth0_direct":
            obs_set.add((qs, (qo,), v_true))
            _add_bg_direct(t, obs_set, rng, 19, {(qo, qs)})
            obs = list(obs_set)
            rng.shuffle(obs)
            cert = sol.solve_query(obs, qs, qo)
            if cert.label != "forced" or cert.value != v_true:
                st["episode_rej_cert"] += 1
                continue
            d, _, _ = sol.parallel_derivation_depth(obs, qs, qo)
            if d != 0:
                st["episode_rej_shortcut"] += 1
                continue
            sol.verify_certificate(obs, qs, qo, cert)
            st["episode_accepted"] += 1
            return Episode(
                tuple(obs), qs, qo, "forced", v_true, family, slice_name, 0, True,
                _table_tuple(t), depth_tag=0,
            )

        if slice_name == "d1_7of8":
            use_row = bool(rng.integers(2))
            if use_row:
                for s in range(N_STATES):
                    if s != qs:
                        obs_set.add((s, (qo,), int(t[qo, s])))
                _add_bg_direct(t, obs_set, rng, 13, {(qo, qs)}, col_cap={qs: 5})
            else:
                for u in range(N_STATES):
                    if u != qo:
                        obs_set.add((qs, (u,), int(t[u, qs])))
                _add_bg_direct(t, obs_set, rng, 13, {(qo, qs)}, row_cap={qo: 5})
            obs = list(obs_set)
            rng.shuffle(obs)
            cert = sol.solve_query(obs, qs, qo)
            if cert.label != "forced" or cert.value != v_true:
                st["episode_rej_cert"] += 1
                continue
            d, _, _ = sol.parallel_derivation_depth(obs, qs, qo)
            if d != 1:
                st["episode_rej_shortcut"] += 1
                continue
            sol.verify_certificate(obs, qs, qo, cert)
            st["episode_accepted"] += 1
            return Episode(
                tuple(obs), qs, qo, "forced", v_true, family, slice_name, 1, True,
                _table_tuple(t), depth_tag=1,
            )

        if slice_name in ("d1_partial_line", "d1_partial_ambig"):
            # Strictly matched structure: row_deg=5, col_deg=5, +10 bg = 20 direct obs, 0 words!
            row_others = [s for s in range(N_STATES) if s != qs]
            rng.shuffle(row_others)
            row_keep = row_others[:5]
            row_miss_other = {int(t[qo, s]) for s in row_others[5:]}  # 2 vals != v_true
            if slice_name == "d1_partial_line":
                col_need = [
                    u for u in range(N_STATES) if u != qo and int(t[u, qs]) in row_miss_other
                ]
                col_rest = [u for u in range(N_STATES) if u != qo and u not in col_need]
                rng.shuffle(col_rest)
                col_keep = col_need + col_rest[: 5 - len(col_need)]
            else:
                col_excl = [
                    u for u in range(N_STATES) if u != qo and int(t[u, qs]) in row_miss_other
                ]
                drop_u = col_excl[int(rng.integers(len(col_excl)))]
                col_pool = [u for u in range(N_STATES) if u != qo and u != drop_u]
                rng.shuffle(col_pool)
                col_keep = col_pool[:5]
            for s in row_keep:
                obs_set.add((s, (qo,), int(t[qo, s])))
            for u in col_keep:
                obs_set.add((qs, (u,), int(t[u, qs])))
            _add_bg_direct(t, obs_set, rng, 10, {(qo, qs)}, row_cap={qo: 5}, col_cap={qs: 5})
            obs = list(obs_set)
            rng.shuffle(obs)
            cert = sol.solve_query(obs, qs, qo)
            if slice_name == "d1_partial_line":
                if cert.label != "forced" or cert.value != v_true:
                    st["episode_rej_cert"] += 1
                    continue
                d, _, _ = sol.parallel_derivation_depth(obs, qs, qo, latin_only=True)
                if d != 1:
                    st["episode_rej_shortcut"] += 1
                    continue
                sol.verify_certificate(obs, qs, qo, cert)
                st["episode_accepted"] += 1
                return Episode(
                    tuple(obs), qs, qo, "forced", v_true, family, slice_name, 1, True,
                    _table_tuple(t), depth_tag=1,
                )
            else:
                if cert.label != "abstain":
                    st["episode_rej_cert"] += 1
                    continue
                d, _, _ = sol.parallel_derivation_depth(obs, qs, qo)
                if d is not None:
                    st["episode_rej_shortcut"] += 1
                    continue
                sol.verify_certificate(obs, qs, qo, cert)
                st["episode_accepted"] += 1
                return Episode(
                    tuple(obs), qs, qo, "abstain", ABSTAIN_CLASS, family, slice_name, None, False,
                    _table_tuple(t), depth_tag=1,
                )

        if slice_name in ("d2_hop1", "d2_hop2", "d2_hop3", "d2_hop4", "d2_ambig"):
            hops = (1 if depth_tag is None else int(depth_tag)) if slice_name == "d2_ambig" else (
                int(slice_name[-1])
            )
            non_qo = [u for u in range(N_STATES) if u != qo]
            direct_used = set()
            forbid = {(qo, qs)}
            used_inter = {qs}
            used_ends = {v_true}
            forced_unbound_op = None

            if hops == 1:
                if slice_name == "d2_hop1":
                    a0 = non_qo[int(rng.integers(len(non_qo)))]
                    s0 = int(np.flatnonzero(t[a0] == qs)[0])
                    obs_set.add((s0, (a0,), qs))
                    obs_set.add((s0, (a0, qo), v_true))
                    direct_used.add((a0, s0))
                    need_bound = 1
                    need_unbound = 2
                else:
                    a0 = non_qo[int(rng.integers(len(non_qo)))]
                    s0 = int(np.flatnonzero(t[a0] == qs)[0])
                    obs_set.add((s0, (a0, qo), v_true))
                    forbid.add((a0, s0))
                    need_bound = 2
                    need_unbound = 1
                exp_nb, exp_nu, exp_dir = 0, 0, 10
                exp_to_qs, exp_ov = 0, 0
            else:
                # Build h-hop chain ending at (qs, qo) -> v_true on BOTH forced and ambig (#6300)!
                a_chain = [non_qo[int(rng.integers(len(non_qo)))] for _ in range(hops)] + [qo]
                s_chain = [0] * (hops + 2)
                s_chain[hops] = qs
                s_chain[hops + 1] = v_true
                for idx in range(hops - 1, -1, -1):
                    op_i = a_chain[idx]
                    s_chain[idx] = int(np.flatnonzero(t[op_i] == s_chain[idx + 1])[0])
                chain_cells = [(a_chain[i], s_chain[i]) for i in range(hops + 1)]
                if len(set(chain_cells)) != hops + 1:
                    st["episode_rej_shortcut"] += 1
                    continue
                if any(s_chain[i] == qs for i in range(2, hops)):
                    st["episode_rej_shortcut"] += 1
                    continue
                forced_unbound_op = a_chain[hops - 1]
                need_bound = 2

                if hops == 2:
                    # Both d2_hop2 and d2_ambig(2) share bound W_0 -> qs + anchor (s[0],a[0])->s[1]
                    # and 2 unbound q_op words BOTH starting with op a[1].
                    # Forced includes s[1]; ambig has both unbound q_op words starting != s[1].
                    forbid.update(chain_cells[1:])
                    direct_used.add(chain_cells[0])
                    obs_set.add((s_chain[0], (a_chain[0],), s_chain[1]))
                    obs_set.add((s_chain[0], (a_chain[0], a_chain[1]), qs))
                    if slice_name == "d2_hop2":
                        obs_set.add((s_chain[1], (a_chain[1], qo), v_true))
                        need_unbound = 1
                    else:
                        need_unbound = 2
                    exp_nb, exp_nu, exp_dir = 1, 0, 11
                else:
                    # hops in {3, 4}: exact same h-hop word chain W_0..W_{h-1} on BOTH forced &
                    # ambig! Forced anchors W_0 (+1 unbound non-q_op decoy); ambig leaves W_0
                    # unanchored (+1 bound non-q_op decoy).
                    for i in range(hops):
                        obs_set.add((s_chain[i], (a_chain[i], a_chain[i + 1]), s_chain[i + 2]))
                    if slice_name == "d2_ambig":
                        forbid.update(chain_cells)
                    else:
                        forbid.update(chain_cells[1:])
                        direct_used.add(chain_cells[0])
                        obs_set.add((s_chain[0], (a_chain[0],), s_chain[1]))
                    # Add 1 non-q_op decoy word (y_nb != qs): bound on ambig, unbound on forced.
                    dec_ok = False
                    for _ in range(60):
                        c_nb = non_qo[int(rng.integers(len(non_qo)))]
                        d_nb = non_qo[int(rng.integers(len(non_qo)))]
                        r_nb = int(rng.integers(N_STATES))
                        u_nb = int(t[c_nb, r_nb])
                        y_nb = int(t[d_nb, u_nb])
                        w_nb = (r_nb, (c_nb, d_nb), y_nb)
                        if (
                            y_nb == qs
                            or w_nb in obs_set
                            or (c_nb, r_nb) in forbid
                            or (c_nb, r_nb) in direct_used
                            or (d_nb, u_nb) in forbid
                            or (d_nb, u_nb) in direct_used
                        ):
                            continue
                        obs_set.add(w_nb)
                        if slice_name == "d2_ambig":
                            obs_set.add((r_nb, (c_nb,), u_nb))
                            direct_used.add((c_nb, r_nb))
                            forbid.add((d_nb, u_nb))
                        else:
                            forbid.add((c_nb, r_nb))
                            forbid.add((d_nb, u_nb))
                        dec_ok = True
                        break
                    if not dec_ok:
                        st["episode_rej_shortcut"] += 1
                        continue
                    need_unbound = 1
                    exp_nb, exp_nu, exp_dir = 1, hops - 1, 11
                exp_to_qs, exp_ov = 1, 2

            # Add bound distractors ending in qo (each with direct (c, r) -> u).
            n_b = 0
            for _ in range(60):
                if n_b >= need_bound:
                    break
                c_op = non_qo[int(rng.integers(len(non_qo)))]
                r_st = int(rng.integers(N_STATES))
                u_st = int(t[c_op, r_st])
                z_end = int(t[qo, u_st])
                if (
                    u_st in used_inter
                    or z_end in used_ends
                    or (c_op, r_st) in forbid
                    or (c_op, r_st) in direct_used
                    or (qo, u_st) in forbid
                ):
                    continue
                obs_set.add((r_st, (c_op,), u_st))
                obs_set.add((r_st, (c_op, qo), z_end))
                direct_used.add((c_op, r_st))
                used_inter.add(u_st)
                used_ends.add(z_end)
                forbid.add((qo, u_st))
                n_b += 1

            # Add unbound distractors ending in qo (using forced_unbound_op at h>=2!).
            n_u = 0
            for _ in range(80):
                if n_u >= need_unbound:
                    break
                c_op = (
                    forced_unbound_op
                    if forced_unbound_op is not None
                    else non_qo[int(rng.integers(len(non_qo)))]
                )
                r_st = int(rng.integers(N_STATES))
                u_st = int(t[c_op, r_st])
                z_end = int(t[qo, u_st])
                if (
                    u_st in used_inter
                    or z_end in used_ends
                    or (c_op, r_st) in forbid
                    or (c_op, r_st) in direct_used
                    or (qo, u_st) in forbid
                ):
                    continue
                obs_set.add((r_st, (c_op, qo), z_end))
                used_inter.add(u_st)
                used_ends.add(z_end)
                forbid.add((c_op, r_st))
                forbid.add((qo, u_st))
                n_u += 1

            if n_b < need_bound or n_u < need_unbound:
                st["episode_rej_shortcut"] += 1
                continue

            rcap = {u: 3 for u in range(N_STATES)}
            ccap = {s: 3 for s in range(N_STATES)}
            added_bg = _add_bg_direct(t, obs_set, rng, 8, forbid, row_cap=rcap, col_cap=ccap)
            if added_bg != 8:
                st["episode_rej_shortcut"] += 1
                continue
            obs = list(obs_set)
            rng.shuffle(obs)

            # Enforce exact structural, prefix-coverage, and op-overlap invariance (#6292/#6300)!
            n_dir = sum(1 for _, ops, _ in obs if len(ops) == 1)
            qb, qu, nb, nu = _word_prefix_counts(obs, qo)
            n_to_qs, ov_ends = _op_overlap_stats(obs, qs, qo)
            if (
                (n_dir, qb, qu, nb, nu) != (exp_dir, 2, 2, exp_nb, exp_nu)
                or n_to_qs != exp_to_qs
                or len(ov_ends) != exp_ov
            ):
                st["episode_rej_shortcut"] += 1
                continue

            cert = sol.solve_query(obs, qs, qo)
            d_lat, _, _ = sol.parallel_derivation_depth(obs, qs, qo, latin_only=True)
            if d_lat is not None:
                st["episode_rej_shortcut"] += 1
                continue
            d_full, _, _ = sol.parallel_derivation_depth(obs, qs, qo, latin_only=False)
            if slice_name == "d2_ambig":
                if cert.label != "abstain" or d_full is not None:
                    st["episode_rej_cert"] += 1
                    continue
                sol.verify_certificate(obs, qs, qo, cert)
                st["episode_accepted"] += 1
                return Episode(
                    tuple(obs), qs, qo, "abstain", ABSTAIN_CLASS, family, slice_name, None, False,
                    _table_tuple(t), depth_tag=hops,
                )
            else:
                if cert.label != "forced" or cert.value != v_true:
                    st["episode_rej_cert"] += 1
                    continue
                if d_full != hops:
                    st["episode_rej_shortcut"] += 1
                    continue
                sol.verify_certificate(obs, qs, qo, cert)
                st["episode_accepted"] += 1
                return Episode(
                    tuple(obs), qs, qo, "forced", v_true, family, slice_name, hops, False,
                    _table_tuple(t), depth_tag=hops,
                )

        raise ValueError(f"unknown slice_name: {slice_name}")
    raise RuntimeError(f"failed to generate episode for {family}:{slice_name}")


def _gen_pair_episode(slice_name, family, rng, desired_val, stats):
    """Generate and certify one paired edit or two-record binding-swap episode."""
    key = f"{family}:{slice_name}"
    st = stats.setdefault(key, _new_stats_bucket())
    base_key = f"{key}:base_a"
    for _ in range(500):
        st["episode_attempts"] += 1
        raw_t = _pick_table(family, rng)
        raw_qs = int(rng.integers(N_STATES))
        raw_qo = int(rng.integers(N_STATES))
        t, qs, qo = _random_relabel_table(raw_t, rng, raw_qs, raw_qo, desired_val=desired_val)
        v_a = int(t[qo, qs])

        if slice_name == "pair_d2_binding_swap":
            b = qo
            t1 = qs
            y1 = v_a
            ops_other = [o for o in range(N_STATES) if o != b]
            rng.shuffle(ops_other)
            a1, a2, a3, op_k = ops_other[0], ops_other[1], ops_other[2], ops_other[3]
            s1 = int(np.flatnonzero(t[a1] == t1)[0])
            t2_cands = [x for x in range(N_STATES) if x != t1]
            rng.shuffle(t2_cands)
            t2, t3 = t2_cands[0], t2_cands[1]
            s2 = int(np.flatnonzero(t[a2] == t2)[0])
            s3 = int(np.flatnonzero(t[a3] == t3)[0])
            y2 = int(t[b, t2])
            y3 = int(t[b, t3])
            if len({y1, y2, y3}) != 3:
                st["episode_rej_shortcut"] += 1
                continue
            t_keep = int(rng.integers(N_STATES))
            v_keep = int(t[op_k, t_keep])

            base_shared = [
                (s1, (a1, b), y1),
                (s2, (a2, b), y2),
                (s3, (a3,), t3),
                (s3, (a3, b), y3),
            ]
            for s in range(N_STATES):
                if s != t_keep:
                    base_shared.append((s, (op_k,), int(t[op_k, s])))

            obs_a = list(base_shared) + [(s1, (a1,), t1), (s2, (a2,), t2)]
            obs_b = list(base_shared) + [(s1, (a1,), t2), (s2, (a2,), t1)]
            rng.shuffle(obs_a)
            rng.shuffle(obs_b)

            ca1 = sol.solve_query(obs_a, t1, b)
            ca2 = sol.solve_query(obs_a, t2, b)
            cak = sol.solve_query(obs_a, t_keep, op_k)
            if not (
                ca1.label == "forced" and ca1.value == y1
                and ca2.label == "forced" and ca2.value == y2
                and cak.label == "forced" and cak.value == v_keep
            ):
                st["episode_rej_cert"] += 1
                continue
            if (
                sol.parallel_derivation_depth(obs_a, t1, b, latin_only=True)[0] is not None
                or sol.parallel_derivation_depth(obs_a, t2, b, latin_only=True)[0] is not None
            ):
                st["episode_rej_shortcut"] += 1
                continue

            cb1 = sol.solve_query(obs_b, t1, b)
            if cb1.label == "inconsistent":
                st["episode_rej_unsat"] += 1
                continue
            cb2 = sol.solve_query(obs_b, t2, b)
            cbk = sol.solve_query(obs_b, t_keep, op_k)
            if not (
                cb1.label == "forced" and cb1.value == y2
                and cb2.label == "forced" and cb2.value == y1
                and cbk.label == "forced" and cbk.value == v_keep
            ):
                st["episode_rej_cert"] += 1
                continue
            for o, qs_i, qo_i, c_i in (
                (obs_a, t1, b, ca1), (obs_a, t2, b, ca2), (obs_a, t_keep, op_k, cak),
                (obs_b, t1, b, cb1), (obs_b, t2, b, cb2), (obs_b, t_keep, op_k, cbk),
            ):
                sol.verify_certificate(o, qs_i, qo_i, c_i)

            t_tup = _table_tuple(t)
            t_b_tup = cb1.witness_1
            side_a = (
                Episode(tuple(obs_a), t1, b, "forced", y1, family, slice_name, 1, False, t_tup, 1),
                Episode(tuple(obs_a), t2, b, "forced", y2, family, slice_name, 1, False, t_tup, 1),
                Episode(
                    tuple(obs_a), t_keep, op_k, "forced", v_keep, family, slice_name, 1, True,
                    t_tup, 1,
                ),
            )
            side_b = (
                Episode(
                    tuple(obs_b), t1, b, "forced", y2, family, slice_name, 1, False, t_b_tup, 1
                ),
                Episode(
                    tuple(obs_b), t2, b, "forced", y1, family, slice_name, 1, False, t_b_tup, 1
                ),
                Episode(
                    tuple(obs_b), t_keep, op_k, "forced", v_keep, family, slice_name, 1, True,
                    t_b_tup, 1,
                ),
            )
            st["episode_accepted"] += 1
            return PairEpisode(slice_name, family, side_a, side_b)

        if slice_name == "pair_cf_changed":
            ep_a = _gen_single_episode(
                "d2_hop1", family, rng, desired_val, stats, stats_key=base_key
            )
            obs_a = list(ep_a.observations)
            direct_map = {(ops[0], s0): y for s0, ops, y in obs_a if len(ops) == 1}
            target_idx = None
            for i, (s0, ops, y) in enumerate(obs_a):
                if (
                    len(ops) == 2
                    and ops[1] == ep_a.q_op
                    and direct_map.get((ops[0], s0)) == ep_a.q_s
                ):
                    target_idx = i
                    break
            if target_idx is None:
                st["episode_rej_shortcut"] += 1
                continue
            s0, ops, _ = obs_a[target_idx]
            cand_vals = [v for v in range(N_STATES) if v != ep_a.target]
            rng.shuffle(cand_vals)
            found = None
            for v_new in cand_vals:
                st["candidate_attempts"] += 1
                obs_b = list(obs_a)
                obs_b[target_idx] = (s0, ops, v_new)
                cb = sol.solve_query(obs_b, ep_a.q_s, ep_a.q_op)
                if cb.label == "inconsistent":
                    st["candidate_rej_unsat"] += 1
                    continue
                if cb.label == "forced" and cb.value == v_new:
                    sol.verify_certificate(obs_b, ep_a.q_s, ep_a.q_op, cb)
                    found = (obs_b, v_new, cb.witness_1)
                    break
                st["candidate_rej_cert"] += 1
            if found is None:
                st["episode_rej_cert"] += 1
                continue
            obs_b, v_new, tb = found
            ep_b = Episode(
                tuple(obs_b), ep_a.q_s, ep_a.q_op, "forced", v_new, family, slice_name, 1, False,
                tb, 1,
            )
            ep_a2 = Episode(
                ep_a.observations, ep_a.q_s, ep_a.q_op, "forced", ep_a.target, family, slice_name,
                ep_a.proof_depth, ep_a.d1_only_forced, ep_a.base_table, 1,
            )
            st["episode_accepted"] += 1
            return PairEpisode(slice_name, family, (ep_a2,), (ep_b,))

        if slice_name == "pair_cf_unchanged":
            ep_a = _gen_single_episode(
                "d1_partial_line", family, rng, desired_val, stats, stats_key=base_key
            )
            obs_a = list(ep_a.observations)
            bg_idxs = [
                i for i, (s0, ops, _) in enumerate(obs_a)
                if len(ops) == 1 and ops[0] != ep_a.q_op and s0 != ep_a.q_s
            ]
            if not bg_idxs:
                st["episode_rej_shortcut"] += 1
                continue
            drop_i = bg_idxs[int(rng.integers(len(bg_idxs)))]
            drop_s, drop_ops, _ = obs_a[drop_i]
            obs_set = set(obs_a)
            obs_set.remove(obs_a[drop_i])
            t_arr = np.asarray(ep_a.base_table, dtype=np.int64)
            # Explicitly forbid dropped cell so Side B is guaranteed a real 1-record replacement!
            forbid_rep = {(ep_a.q_op, ep_a.q_s), (drop_ops[0], drop_s)}
            added = _add_bg_direct(
                t_arr, obs_set, rng, 1, forbid_rep,
                row_cap={ep_a.q_op: 5}, col_cap={ep_a.q_s: 5},
            )
            if added != 1 or len(set(obs_a) ^ obs_set) != 2:
                st["episode_rej_shortcut"] += 1
                continue
            obs_b = list(obs_set)
            rng.shuffle(obs_b)
            cb = sol.solve_query(obs_b, ep_a.q_s, ep_a.q_op)
            if cb.label != "forced" or cb.value != ep_a.target:
                st["episode_rej_cert"] += 1
                continue
            sol.verify_certificate(obs_b, ep_a.q_s, ep_a.q_op, cb)
            ep_a2 = Episode(
                ep_a.observations, ep_a.q_s, ep_a.q_op, "forced", ep_a.target, family, slice_name,
                1, True, ep_a.base_table, 1,
            )
            ep_b = Episode(
                tuple(obs_b), ep_a.q_s, ep_a.q_op, "forced", ep_a.target, family, slice_name,
                1, True, cb.witness_1, 1,
            )
            st["episode_accepted"] += 1
            return PairEpisode(slice_name, family, (ep_a2,), (ep_b,))

        if slice_name == "pair_cf_det_ambig":
            ep_a = _gen_single_episode(
                "d1_partial_line", family, rng, desired_val, stats, stats_key=base_key
            )
            obs_a = list(ep_a.observations)
            col_idxs = [
                i for i, (s0, ops, _) in enumerate(obs_a)
                if len(ops) == 1 and s0 == ep_a.q_s and ops[0] != ep_a.q_op
            ]
            rng.shuffle(col_idxs)
            found = None
            for idx in col_idxs:
                st["candidate_attempts"] += 1
                obs_b = [o for j, o in enumerate(obs_a) if j != idx]
                cb = sol.solve_query(obs_b, ep_a.q_s, ep_a.q_op)
                if cb.label == "abstain":
                    sol.verify_certificate(obs_b, ep_a.q_s, ep_a.q_op, cb)
                    found = (obs_b, cb.witness_1)
                    break
                st["candidate_rej_cert"] += 1
            if found is None:
                st["episode_rej_cert"] += 1
                continue
            obs_b, tb = found
            ep_a2 = Episode(
                ep_a.observations, ep_a.q_s, ep_a.q_op, "forced", ep_a.target, family, slice_name,
                1, True, ep_a.base_table, 1,
            )
            ep_b = Episode(
                tuple(obs_b), ep_a.q_s, ep_a.q_op, "abstain", ABSTAIN_CLASS, family, slice_name,
                None, False, tb, 1,
            )
            st["episode_accepted"] += 1
            return PairEpisode(slice_name, family, (ep_a2,), (ep_b,))

        raise ValueError(f"unknown pair slice: {slice_name}")
    raise RuntimeError(f"failed to generate pair for {family}:{slice_name}")


def generate_train_pool(seed, per_slice=TRAIN_POOL_PER_SLICE, *, group_only=False):
    """Build deterministic exact-solver-certified training pool (hop 0-1) + rejection log."""
    tag = 104729 if group_only else 104723
    rng = np.random.default_rng(seed * 97 + tag)
    stats = {}
    pool = []
    for sname in SLICES_TRAIN:
        for i in range(per_slice):
            dtag = 1 if sname == "d2_ambig" else None
            ep = _gen_single_episode(
                sname, "train", rng, i % N_STATES, stats, group_only=group_only, depth_tag=dtag
            )
            pool.append(ep)
    return pool, stats


def generate_eval_suite(seed, *, smoke=False):
    """Build deterministic certified evaluation suite across Q8, Z4xZ2, and 52 held-out loops."""
    rng = np.random.default_rng(seed * 131 + 206281)
    n_det = 16 if smoke else 64  # exact multiple of 8 -> exact uniform 1/8 value balance!
    n_amb = 16 if smoke else 64  # exact multiple of 4 -> balanced depth_tag 1..4 on d2_ambig!
    n_pair = 8 if smoke else 32
    stats = {}
    singles = {}
    pairs = {}
    for fam in FAMILIES_TEST:
        for sname in SLICES_DET:
            singles[(fam, sname)] = [
                _gen_single_episode(sname, fam, rng, i % N_STATES, stats) for i in range(n_det)
            ]
        for sname in SLICES_AMBIG:
            singles[(fam, sname)] = [
                _gen_single_episode(
                    sname, fam, rng, None, stats,
                    depth_tag=(1 + (i % 4)) if sname == "d2_ambig" else 1,
                )
                for i in range(n_amb)
            ]
        for pname in SLICES_PAIR:
            pairs[(fam, pname)] = [
                _gen_pair_episode(pname, fam, rng, i % N_STATES, stats) for i in range(n_pair)
            ]
    return {"singles": singles, "pairs": pairs, "rejection_stats": stats}


def digest_episode(ep):
    h = hashlib.sha256()
    h.update(
        f"{ep.q_s}:{ep.q_op}:{ep.target}:{ep.slice_name}:{ep.family}:{ep.depth_tag}:".encode(
            "ascii"
        )
    )
    for s0, ops, y in ep.observations:
        h.update(f"{s0},{','.join(str(o) for o in ops)},{y};".encode("ascii"))
    return h.digest()


def digest_pool(pool):
    h = hashlib.sha256()
    for ep in pool:
        h.update(digest_episode(ep))
    return h.hexdigest()


# --- Encoding & Structural Audit Features ---


def encode_episodes(episodes):
    """Encode list of Episodes into (obs_x, obs_mask, query_x, targets) NumPy arrays."""
    n = len(episodes)
    obs_x = np.zeros((n, M_MAX, OBS_DIM), dtype=np.float32)
    obs_mask = np.zeros((n, M_MAX), dtype=np.bool_)
    query_x = np.zeros((n, QUERY_DIM), dtype=np.float32)
    targets = np.zeros(n, dtype=np.int64)
    for i, ep in enumerate(episodes):
        query_x[i, ep.q_s] = 1.0
        query_x[i, N_STATES + ep.q_op] = 1.0
        targets[i] = ep.target
        for j, (s0, ops, y) in enumerate(ep.observations[:M_MAX]):
            obs_mask[i, j] = True
            obs_x[i, j, len(ops) - 1] = 1.0
            obs_x[i, j, 4 + s0] = 1.0
            for k, op in enumerate(ops):
                obs_x[i, j, 12 + k * N_STATES + op] = 1.0
            obs_x[i, j, 44 + y] = 1.0
    return obs_x, obs_mask, query_x, targets


def extract_structure_features(episodes):
    """Purely structural count/degree/length/prefix-coverage features (zero answer symbols)."""
    feats = np.zeros((len(episodes), STRUCT_DIM), dtype=np.float32)
    for i, ep in enumerate(episodes):
        obs = ep.observations
        n_obs = len(obs)
        n_len = [0, 0, 0, 0]
        row_deg = 0
        col_deg = 0
        qop_word_end = 0
        qop_word_any = 0
        qs_word_start = 0
        qs_direct_out = 0
        ends_for_qop = {}
        for s0, ops, y in obs:
            L = len(ops)
            n_len[L - 1] += 1
            if L == 1:
                if ops[0] == ep.q_op:
                    row_deg += 1
                if s0 == ep.q_s:
                    col_deg += 1
                    qs_direct_out += 1
            else:
                if ops[-1] == ep.q_op:
                    qop_word_end += 1
                    ends_for_qop[y] = ends_for_qop.get(y, 0) + 1
                if ep.q_op in ops:
                    qop_word_any += 1
                if s0 == ep.q_s:
                    qs_word_start += 1
        qb, qu, nb, nu = _word_prefix_counts(obs, ep.q_op)
        n_to_qs, ov_ends = _op_overlap_stats(obs, ep.q_s, ep.q_op)
        n_dup = n_obs - len(set(obs))
        mean_l = sum(len(o[1]) for o in obs) / max(1, n_obs)
        max_end_m = max(ends_for_qop.values()) if ends_for_qop else 0
        feats[i] = [
            n_obs / M_MAX,
            n_len[0] / M_MAX,
            n_len[1] / 20.0,
            n_len[2] / 20.0,
            n_len[3] / 20.0,
            row_deg / 8.0,
            col_deg / 8.0,
            qop_word_end / 10.0,
            qop_word_any / 10.0,
            qs_word_start / 10.0,
            qs_direct_out / 8.0,
            len(ends_for_qop) / 8.0,
            max_end_m / 8.0,
            n_dup / 10.0,
            (M_MAX - n_obs) / M_MAX,
            mean_l / 4.0,
            qb / 10.0,
            qu / 10.0,
            (qb + nb) / 10.0,
            (qu + nu) / 10.0,
            1.0 if qu > 0 else 0.0,
            1.0 if qu == 1 else 0.0,
            n_to_qs / 4.0,
            len(ov_ends) / 4.0,
        ]
    return feats


# --- Neural Inducers & Learned Audit Baselines ---


class SetEncoderInducer(nn.Module):
    """Preregistered primary: permutation-invariant weight-tied 4-step set-attention encoder."""

    def __init__(self, d_model=48, n_heads=4, d_ff=96, n_iters=4):
        super().__init__()
        self.n_iters = int(n_iters)
        self.obs_proj = nn.Linear(OBS_DIM, d_model)
        self.q_proj = nn.Linear(QUERY_DIM, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.out_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, N_STATES + 1)

    def forward(self, obs_x, obs_mask, query_x):
        q_tok = self.q_proj(query_x).unsqueeze(1)  # (B, 1, D)
        o_tok = self.obs_proj(obs_x)  # (B, M, D)
        x = torch.cat([q_tok, o_tok], dim=1)
        pad_mask = torch.cat(
            [torch.zeros(obs_mask.size(0), 1, dtype=torch.bool, device=obs_mask.device), ~obs_mask],
            dim=1,
        )
        for _ in range(self.n_iters):
            h = self.ln1(x)
            a, _ = self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)
            x = x + a
            x = x + self.ffn(self.ln2(x))
        return self.head(self.out_ln(x[:, 0]))


class TransformerInducer(nn.Module):
    """Matched untied 2-layer Transformer with positional embeddings over [query, obs_1..M]."""

    def __init__(self, d_model=32, n_heads=4, d_ff=64):
        super().__init__()
        self.obs_proj = nn.Linear(OBS_DIM, d_model)
        self.q_proj = nn.Linear(QUERY_DIM, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, M_MAX + 1, d_model) * 0.02)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "ln1": nn.LayerNorm(d_model),
                        "attn": nn.MultiheadAttention(d_model, n_heads, batch_first=True),
                        "ln2": nn.LayerNorm(d_model),
                        "ffn": nn.Sequential(
                            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)
                        ),
                    }
                )
                for _ in range(2)
            ]
        )
        self.out_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, N_STATES + 1)

    def forward(self, obs_x, obs_mask, query_x):
        x = torch.cat([self.q_proj(query_x).unsqueeze(1), self.obs_proj(obs_x)], dim=1)
        x = x + self.pos_emb[:, : x.size(1)]
        pad_mask = torch.cat(
            [torch.zeros(obs_mask.size(0), 1, dtype=torch.bool, device=obs_mask.device), ~obs_mask],
            dim=1,
        )
        for layer in self.layers:
            h = layer["ln1"](x)
            a, _ = layer["attn"](h, h, h, key_padding_mask=pad_mask, need_weights=False)
            x = x + a
            x = x + layer["ffn"](layer["ln2"](x))
        return self.head(self.out_ln(x[:, 0]))


class GRUInducer(nn.Module):
    """Matched GRU sequence encoder reading observations followed by query."""

    def __init__(self, d_in=40, d_hidden=48):
        super().__init__()
        self.obs_proj = nn.Linear(OBS_DIM, d_in)
        self.q_proj = nn.Linear(QUERY_DIM, d_in)
        self.gru = nn.GRU(d_in, d_hidden, batch_first=True)
        self.head = nn.Linear(d_hidden, N_STATES + 1)

    def forward(self, obs_x, obs_mask, query_x):
        o = self.obs_proj(obs_x) * obs_mask.unsqueeze(-1).float()
        q = self.q_proj(query_x).unsqueeze(1)
        seq = torch.cat([o, q], dim=1)
        out, _ = self.gru(seq)
        return self.head(out[:, -1])


class FlatMLPInducer(nn.Module):
    """Matched MLP over flattened observations + query (no set structure)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(M_MAX * OBS_DIM + QUERY_DIM, 12),
            nn.GELU(),
            nn.Linear(12, 32),
            nn.GELU(),
            nn.Linear(32, N_STATES + 1),
        )

    def forward(self, obs_x, obs_mask, query_x):
        masked = obs_x * obs_mask.unsqueeze(-1).float()
        flat = torch.cat([masked.reshape(obs_x.size(0), -1), query_x], dim=-1)
        return self.net(flat)


class QueryOnlyPrior(nn.Module):
    """Trained baseline seeing ONLY query (q_s, q_op), zero observations (#6240 Rule 4)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(QUERY_DIM, 32), nn.GELU(), nn.Linear(32, N_STATES + 1)
        )

    def forward(self, query_x):
        return self.net(query_x)


class StructureCueAudit(nn.Module):
    """Trained baseline seeing ONLY structural episode counts/degrees/frequencies (#6240)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STRUCT_DIM, 32), nn.GELU(), nn.Linear(32, N_STATES + 1)
        )
        # Dedicated balanced binary determinacy head (determined vs abstain, no 9-way prior bias).
        self.det_head = nn.Sequential(nn.Linear(STRUCT_DIM, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, struct_x):
        return self.net(struct_x)

    def forward_det(self, struct_x):
        return self.det_head(struct_x).squeeze(-1)


def build_inducer(arm, seed, device):
    off = int.from_bytes(hashlib.sha256(arm.encode("ascii")).digest()[:4], "little") % 100000
    torch.manual_seed(seed * 31 + off)
    if arm in ("set-inducer", "set-inducer-group-only"):
        return SetEncoderInducer().to(device)
    if arm == "transformer-inducer":
        return TransformerInducer().to(device)
    if arm == "gru-inducer":
        return GRUInducer().to(device)
    if arm == "flat-mlp-inducer":
        return FlatMLPInducer().to(device)
    if arm == "query-only-prior":
        return QueryOnlyPrior().to(device)
    if arm == "structure-cue-audit":
        return StructureCueAudit().to(device)
    raise ValueError(f"unknown trainable arm: {arm}")


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def train_model_on_pool(model, arm, pool, seed, steps, batch_size, device, log_fn):
    """Train inducer or learned audit baseline on certified pool with shared batch stream."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    # Shared deterministic batch stream across matched arms for a given seed (#6296).
    rng = np.random.default_rng(seed * 53 + 17001)
    n_pool = len(pool)

    for step in range(1, steps + 1):
        idxs = rng.integers(0, n_pool, size=batch_size)
        batch_eps = [relabel_episode(pool[int(k)], rng) for k in idxs]
        obs_x, obs_m, q_x, tgt = encode_episodes(batch_eps)
        tgt_t = torch.from_numpy(tgt).to(device)
        if arm == "query-only-prior":
            logits = model(torch.from_numpy(q_x).to(device))
        elif arm == "structure-cue-audit":
            sx = torch.from_numpy(extract_structure_features(batch_eps)).to(device)
            logits = model(sx)
            # Train binary determinacy head strictly 1:1 on matched det/ambig slices!
            matched_idx = [
                i for i, e in enumerate(batch_eps)
                if e.slice_name in ("d1_partial_line", "d1_partial_ambig", "d2_hop1", "d2_ambig")
            ]
            if matched_idx:
                idx_t = torch.tensor(matched_idx, dtype=torch.long, device=device)
                is_det = (tgt_t[idx_t] < ABSTAIN_CLASS).float()
                loss_det = F.binary_cross_entropy_with_logits(model.forward_det(sx[idx_t]), is_det)
            else:
                loss_det = torch.tensor(0.0, device=device)
            loss = F.cross_entropy(logits, tgt_t) + loss_det
        else:
            logits = model(
                torch.from_numpy(obs_x).to(device),
                torch.from_numpy(obs_m).to(device),
                torch.from_numpy(q_x).to(device),
            )
            loss = F.cross_entropy(logits, tgt_t)
        if arm == "query-only-prior":
            loss = F.cross_entropy(logits, tgt_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 400 == 0 or step == steps:
            acc = float((logits.argmax(-1) == tgt_t).float().mean().item())
            log_fn({"step": step, "loss": round(float(loss.item()), 5), "acc": round(acc, 4)})
    model.eval()


# --- Deterministic Rule / Floor / Ceiling Baselines (#6240 Rule 4) ---


def predict_exact_solver(episodes):
    preds = np.full(len(episodes), ABSTAIN_CLASS, dtype=np.int64)
    confs = np.zeros(len(episodes), dtype=np.float32)
    for i, ep in enumerate(episodes):
        cert = sol.solve_query(ep.observations, ep.q_s, ep.q_op)
        sol.verify_certificate(ep.observations, ep.q_s, ep.q_op, cert)
        if cert.label == "forced":
            preds[i] = int(cert.value)
            confs[i] = 1.0
        else:
            preds[i] = ABSTAIN_CLASS
            confs[i] = 0.0
    return preds, confs


def predict_observed_only(episodes):
    preds = np.full(len(episodes), ABSTAIN_CLASS, dtype=np.int64)
    confs = np.zeros(len(episodes), dtype=np.float32)
    for i, ep in enumerate(episodes):
        for s0, ops, y in ep.observations:
            if len(ops) == 1 and s0 == ep.q_s and ops[0] == ep.q_op:
                preds[i] = y
                confs[i] = 1.0
                break
    return preds, confs


def predict_always_abstain(episodes):
    return np.full(len(episodes), ABSTAIN_CLASS, dtype=np.int64), np.zeros(
        len(episodes), dtype=np.float32
    )


def predict_missing_symbol(episodes):
    """7/8 single-line Latin completion only (solves d1_7of8, fails d1_partial_line and d2)."""
    preds = np.full(len(episodes), ABSTAIN_CLASS, dtype=np.int64)
    confs = np.zeros(len(episodes), dtype=np.float32)
    for i, ep in enumerate(episodes):
        row_vals = set()
        col_vals = set()
        direct = None
        for s0, ops, y in ep.observations:
            if len(ops) == 1:
                if s0 == ep.q_s and ops[0] == ep.q_op:
                    direct = y
                elif ops[0] == ep.q_op:
                    row_vals.add(y)
                elif s0 == ep.q_s:
                    col_vals.add(y)
        if direct is not None:
            preds[i] = direct
            confs[i] = 1.0
        elif len(row_vals) == 7:
            preds[i] = int((set(range(N_STATES)) - row_vals).pop())
            confs[i] = 1.0
        elif len(col_vals) == 7:
            preds[i] = int((set(range(N_STATES)) - col_vals).pop())
            confs[i] = 1.0
    return preds, confs


def predict_endpoint_copy(episodes):
    """Copy unique or modal endpoint of observed words ending in q_op; abstain on tie/none."""
    preds = np.full(len(episodes), ABSTAIN_CLASS, dtype=np.int64)
    confs = np.zeros(len(episodes), dtype=np.float32)
    for i, ep in enumerate(episodes):
        counts = {}
        for _, ops, y in ep.observations:
            if len(ops) >= 2 and ops[-1] == ep.q_op:
                counts[y] = counts.get(y, 0) + 1
        if counts:
            mx = max(counts.values())
            winners = [v for v, c in counts.items() if c == mx]
            if len(winners) == 1:
                preds[i] = winners[0]
                confs[i] = mx / sum(counts.values())
    return preds, confs


def predict_one_round_join(episodes):
    """Strictly 1-round D2 direct-prefix + length-2 word subtraction (no D1, no chaining)."""
    preds = np.full(len(episodes), ABSTAIN_CLASS, dtype=np.int64)
    confs = np.zeros(len(episodes), dtype=np.float32)
    for i, ep in enumerate(episodes):
        direct = {(ops[0], s0): y for s0, ops, y in ep.observations if len(ops) == 1}
        if (ep.q_op, ep.q_s) in direct:
            preds[i] = direct[(ep.q_op, ep.q_s)]
            confs[i] = 1.0
            continue
        derived = set()
        for s0, ops, y in ep.observations:
            if len(ops) == 2 and ops[1] == ep.q_op and direct.get((ops[0], s0)) == ep.q_s:
                derived.add(y)
        if len(derived) == 1:
            preds[i] = derived.pop()
            confs[i] = 1.0
    return preds, confs


def predict_prefix_coverage(episodes):
    """Copy endpoint of sole unmatched-prefix word ending in q_op; abstain on 0 or ties (#6292)."""
    preds = np.full(len(episodes), ABSTAIN_CLASS, dtype=np.int64)
    confs = np.zeros(len(episodes), dtype=np.float32)
    for i, ep in enumerate(episodes):
        direct_cells = {(ops[0], s0) for s0, ops, _ in ep.observations if len(ops) == 1}
        unmatched_ends = [
            y
            for s0, ops, y in ep.observations
            if len(ops) >= 2 and ops[-1] == ep.q_op and (ops[0], s0) not in direct_cells
        ]
        if len(unmatched_ends) == 1:
            preds[i] = int(unmatched_ends[0])
            confs[i] = 1.0
    return preds, confs


def predict_op_overlap_copy(episodes):
    """#6300 shortcut control: copy first unbound q_op word whose op1 matches a non-q_op->q_s."""
    preds = np.full(len(episodes), ABSTAIN_CLASS, dtype=np.int64)
    confs = np.zeros(len(episodes), dtype=np.float32)
    for i, ep in enumerate(episodes):
        _, ov_ends = _op_overlap_stats(ep.observations, ep.q_s, ep.q_op)
        if ov_ends:
            preds[i] = int(ov_ends[0])
            confs[i] = 1.0 / len(ov_ends)
    return preds, confs


def predict_per_stratum_majority(episodes, train_pool, *, slice_name=None):
    """Per-stratum training majority (fallback to pooled determined training majority; tie->min)."""
    counts = np.zeros(N_STATES, dtype=np.int64)
    if slice_name is not None:
        for ep in train_pool:
            if ep.slice_name == slice_name and ep.target < N_STATES:
                counts[ep.target] += 1
    if counts.sum() == 0:
        for ep in train_pool:
            if ep.target < N_STATES:
                counts[ep.target] += 1
    maj = int(np.argmax(counts))
    return np.full(len(episodes), maj, dtype=np.int64), np.full(
        len(episodes), 1.0 / N_STATES, dtype=np.float32
    )


@torch.no_grad()
def predict_neural_probs(model, arm, episodes, device, *, shuffle_pool=None, shuffle_rng=None):
    """Run frozen neural model and return (pred_class[N], commit_conf[N], abstain_prob[N])."""
    model.eval()
    eval_eps = episodes
    if shuffle_pool is not None:
        n_sp = len(shuffle_pool)
        eval_eps = [
            Episode(
                observations=shuffle_pool[int(shuffle_rng.integers(n_sp))].observations,
                q_s=ep.q_s,
                q_op=ep.q_op,
                label=ep.label,
                target=ep.target,
                family=ep.family,
                slice_name=ep.slice_name,
                proof_depth=ep.proof_depth,
                d1_only_forced=ep.d1_only_forced,
                base_table=ep.base_table,
                depth_tag=ep.depth_tag,
            )
            for ep in episodes
        ]
    obs_x, obs_m, q_x, _ = encode_episodes(eval_eps)
    if arm == "query-only-prior":
        logits = model(torch.from_numpy(q_x).to(device))
    elif arm == "structure-cue-audit":
        sx = torch.from_numpy(extract_structure_features(eval_eps)).to(device)
        logits = model(sx)
    else:
        logits = model(
            torch.from_numpy(obs_x).to(device),
            torch.from_numpy(obs_m).to(device),
            torch.from_numpy(q_x).to(device),
        )
    probs = F.softmax(logits, dim=-1).cpu().numpy()
    preds = probs.argmax(-1).astype(np.int64)
    confs = probs[:, :N_STATES].max(axis=-1).astype(np.float32)
    abstain_p = probs[:, ABSTAIN_CLASS].astype(np.float32)
    return preds, confs, abstain_p


@torch.no_grad()
def predict_neural(model, arm, episodes, device, *, shuffle_pool=None, shuffle_rng=None):
    """Run frozen neural model and return (pred_class[N], commit_conf[N])."""
    preds, confs, _ = predict_neural_probs(
        model, arm, episodes, device, shuffle_pool=shuffle_pool, shuffle_rng=shuffle_rng
    )
    return preds, confs


@torch.no_grad()
def predict_structure_cue_binary_det(model, episodes, device):
    """Balanced binary determinacy predictions (1=det, 0=ambig) from structural counts only."""
    model.eval()
    sx = torch.from_numpy(extract_structure_features(episodes)).to(device)
    logits = model.forward_det(sx).cpu().numpy()
    return (logits >= 0.0).astype(np.int64)


@torch.no_grad()
def predict_query_prior_forced_val(model, episodes, device):
    """Forced-commit value prediction argmax_{0..7} from query-only-prior (ignores abstain)."""
    model.eval()
    _, _, q_x, _ = encode_episodes(episodes)
    logits = model(torch.from_numpy(q_x).to(device)).cpu().numpy()
    return logits[:, :N_STATES].argmax(-1).astype(np.int64)


# --- Scoring with Strict Denominators & Predefined Confidence (#6240 Rule 4) ---


def score_single_predictions(preds, confs, targets, *, is_ambiguous):
    """Score predictions with strict validation, separate denominators, and confidence subsets."""
    preds = np.asarray(preds)
    confs = np.asarray(confs)
    targets = np.asarray(targets)
    if preds.ndim != 1 or confs.shape != preds.shape or targets.shape != preds.shape:
        raise ValueError("shape mismatch in score_single_predictions")
    if not np.issubdtype(preds.dtype, np.integer) or not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("preds and targets must have integer dtype")
    if np.any((preds < 0) | (preds > ABSTAIN_CLASS)):
        raise ValueError("preds out of range 0..8")
    if not np.all(np.isfinite(confs)) or np.any((confs < -1e-6) | (confs > 1.0 + 1e-6)):
        raise ValueError("confs out of range [0, 1]")

    n = int(len(preds))
    committed = preds < ABSTAIN_CLASS
    abstained = preds == ABSTAIN_CLASS
    high_conf = committed & (confs >= HIGH_CONF_THRESH)
    if is_ambiguous:
        if not np.all(targets == ABSTAIN_CLASS):
            raise ValueError("ambiguous slice targets must all equal ABSTAIN_CLASS")
        return {
            "n": n,
            "n_abstain": int(abstained.sum()),
            "n_committed": int(committed.sum()),
            "n_high_conf_wrong": int(high_conf.sum()),
            "abstain_rate": float(abstained.mean()) if n else 0.0,
            "committed_frac": float(committed.mean()) if n else 0.0,
            "high_conf_wrong_rate": float(high_conf.mean()) if n else 0.0,
        }
    if np.any((targets < 0) | (targets >= N_STATES)):
        raise ValueError("determined slice targets must be in 0..7")
    exact = committed & (preds == targets)
    wrong_commit = committed & (preds != targets)
    hc_exact = high_conf & (preds == targets)
    n_hc = int(high_conf.sum())
    val_counts = [int((targets == v).sum()) for v in range(N_STATES)]
    return {
        "n": n,
        "n_exact": int(exact.sum()),
        "n_committed": int(committed.sum()),
        "n_abstain": int(abstained.sum()),
        "n_wrong_commit": int(wrong_commit.sum()),
        "n_high_conf": n_hc,
        "n_high_conf_exact": int(hc_exact.sum()),
        "exact_acc": float(exact.mean()) if n else 0.0,
        "committed_frac": float(committed.mean()) if n else 0.0,
        "abstain_frac": float(abstained.mean()) if n else 0.0,
        "wrong_commit_frac": float(wrong_commit.mean()) if n else 0.0,
        "high_conf_commit_frac": float(high_conf.mean()) if n else 0.0,
        "high_conf_exact_acc": float(hc_exact.sum() / n_hc) if n_hc else 0.0,
        "target_value_counts": val_counts,
    }


def compute_support_sizes(episodes):
    """Offline exact query support |V(O, q)| in 0..8 per episode (never passed to neural models)."""
    sizes = np.empty(len(episodes), dtype=np.int64)
    for i, ep in enumerate(episodes):
        if ep.label == "forced":
            sizes[i] = 1
        else:
            sz = sol.query_support_size(ep.observations, ep.q_s, ep.q_op)
            if sz < 2:
                raise ValueError(f"abstain episode has support size {sz} < 2")
            sizes[i] = sz
    return sizes


def score_by_support_size(preds, confs, abstain_probs, targets, support_sizes):
    """Report abstention, unsupported commits, and confidence stratified by exact |V(O, q)|."""
    preds = np.asarray(preds, dtype=np.int64)
    confs = np.asarray(confs, dtype=np.float32)
    abstain_probs = np.asarray(abstain_probs, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64)
    support_sizes = np.asarray(support_sizes, dtype=np.int64)
    if not (
        preds.ndim == 1
        and confs.shape == preds.shape
        and abstain_probs.shape == preds.shape
        and targets.shape == preds.shape
        and support_sizes.shape == preds.shape
    ):
        raise ValueError("shape mismatch in score_by_support_size")
    out = {}
    for v_sz in sorted(int(x) for x in set(support_sizes.tolist())):
        mask = support_sizes == v_sz
        n = int(mask.sum())
        p_m = preds[mask]
        c_m = confs[mask]
        a_m = abstain_probs[mask]
        t_m = targets[mask]
        abstained = p_m == ABSTAIN_CLASS
        committed = ~abstained
        if v_sz == 1:
            exact = committed & (p_m == t_m)
            unsupported = committed & (p_m != t_m)
        else:
            exact = np.zeros(n, dtype=np.bool_)
            unsupported = committed
        out[str(v_sz)] = {
            "n": n,
            "n_abstain": int(abstained.sum()),
            "abstain_rate": float(abstained.mean()) if n else 0.0,
            "n_unsupported_commit": int(unsupported.sum()),
            "unsupported_commit_rate": float(unsupported.mean()) if n else 0.0,
            "n_exact": int(exact.sum()),
            "exact_acc": float(exact.mean()) if (n and v_sz == 1) else 0.0,
            "mean_commit_conf": float(c_m.mean()) if n else 0.0,
            "mean_abstain_prob": float(a_m.mean()) if n else 0.0,
        }
    return out


def score_pair_predictions(preds_a, targets_a, preds_b, targets_b, slice_name):
    """Score paired counterfactual edits or 6-query two-record binding swaps with side counts."""
    pa = np.asarray(preds_a)
    ta = np.asarray(targets_a)
    pb = np.asarray(preds_b)
    tb = np.asarray(targets_b)
    if pa.shape != ta.shape or pb.shape != tb.shape or pa.shape != pb.shape:
        raise ValueError("pair prediction shape mismatch")
    if not (
        np.issubdtype(pa.dtype, np.integer)
        and np.issubdtype(ta.dtype, np.integer)
        and np.issubdtype(pb.dtype, np.integer)
        and np.issubdtype(tb.dtype, np.integer)
    ):
        raise ValueError("pair arrays must have integer dtype")
    if np.any((pa < 0) | (pa > ABSTAIN_CLASS)) or np.any((pb < 0) | (pb > ABSTAIN_CLASS)):
        raise ValueError("pair predictions out of range 0..8")
    if slice_name == "pair_d2_binding_swap":
        if pa.ndim != 2 or pa.shape[1] != 3:
            raise ValueError("binding swap expects (N, 3) predictions per side")
        swap_ok = np.all(pa[:, :2] == ta[:, :2], axis=1) & np.all(pb[:, :2] == tb[:, :2], axis=1)
        untouched_ok = (pa[:, 2] == ta[:, 2]) & (pb[:, 2] == tb[:, 2])
        both_ok = swap_ok & untouched_ok
        n = int(len(pa))
        return {
            "n_pairs": n,
            "n_pair_exact": int(both_ok.sum()),
            "n_swap_exact": int(swap_ok.sum()),
            "n_untouched_exact": int(untouched_ok.sum()),
            "pair_exact_rate": float(both_ok.mean()) if n else 0.0,
            "swap_exact_rate": float(swap_ok.mean()) if n else 0.0,
            "untouched_inv_rate": float(untouched_ok.mean()) if n else 0.0,
            "side_a_role_value_counts": [
                [int((ta[:, r] == v).sum()) for v in range(N_STATES)] for r in range(3)
            ],
            "side_b_role_value_counts": [
                [int((tb[:, r] == v).sum()) for v in range(N_STATES)] for r in range(3)
            ],
        }
    if pa.ndim != 1:
        raise ValueError("cf pair expects 1D predictions per side")
    ok_a = pa == ta
    ok_b = pb == tb
    both = ok_a & ok_b
    n = int(len(pa))
    n_bins_b = N_STATES + 1 if slice_name == "pair_cf_det_ambig" else N_STATES
    return {
        "n_pairs": n,
        "n_pair_exact": int(both.sum()),
        "n_side_a_exact": int(ok_a.sum()),
        "n_side_b_exact": int(ok_b.sum()),
        "pair_exact_rate": float(both.mean()) if n else 0.0,
        "side_a_value_counts": [int((ta == v).sum()) for v in range(N_STATES)],
        "side_b_value_counts": [int((tb == v).sum()) for v in range(n_bins_b)],
    }


# --- Masked Frozen I-032 B6b-B Downstream Executor (#6240 Rule 5) ---


@dataclass(frozen=True)
class DownstreamBatch:
    node_ids: np.ndarray  # (B, K)
    op_ids: np.ndarray  # (B, 8)
    fields: np.ndarray  # (B, K, 4) op_slot, left, right, halt
    start: np.ndarray  # (B,)
    table: np.ndarray  # (B, 8, 8)
    target_q_s: np.ndarray  # (B,)
    target_q_op: np.ndarray  # (B,)
    route_gt: np.ndarray  # (B, cap(K))
    lengths: np.ndarray  # (B,)
    answer_gt: np.ndarray  # (B,)
    uses_target: np.ndarray  # (B,) bool


def _simulate_symbolic_graph(fields_i, start_i, table_i, k):
    """Exact symbolic rollout of a single routed graph under table_i."""
    branch_map = ec2.BALANCED_NONHOM_BRANCH
    c = cap(k)
    addr = np.full(c, -1, dtype=np.int64)
    cur_node = int(start_i)
    cur_s = 0
    for step in range(c):
        op, left, right, is_last = (int(x) for x in fields_i[cur_node])
        nxt_s = int(table_i[op, cur_s])
        addr[step] = cur_node
        if is_last == 1:
            return nxt_s, step + 1, addr
        cur_node = right if int(branch_map[nxt_s]) == 1 else left
        cur_s = nxt_s
    return -1, -1, addr


def _build_downstream_graphs(episodes, rng, *, use_target, k=12):
    """Build genuine start=0 routed d1-8 graphs; certify swapped-target divergence (#6292)."""
    branch_map = ec2.BALANCED_NONHOM_BRANCH
    n = len(episodes)
    c = cap(k)
    node_ids = np.zeros((n, k), dtype=np.int64)
    op_ids = np.zeros((n, N_STATES), dtype=np.int64)
    fields = np.zeros((n, k, 4), dtype=np.int64)
    starts = np.zeros(n, dtype=np.int64)
    tables = np.zeros((n, N_STATES, N_STATES), dtype=np.int64)
    q_s_arr = np.zeros(n, dtype=np.int64)
    q_op_arr = np.zeros(n, dtype=np.int64)
    routes = np.full((n, c), -1, dtype=np.int64)
    lengths = np.zeros(n, dtype=np.int64)
    answers = np.zeros(n, dtype=np.int64)
    uses_arr = np.full(n, bool(use_target), dtype=np.bool_)

    for i, ep in enumerate(episodes):
        t = np.asarray(ep.base_table, dtype=np.int64)
        tables[i] = t
        q_s_arr[i] = ep.q_s
        q_op_arr[i] = ep.q_op
        node_ids[i] = rng.choice(np.arange(512, 1024), k, replace=False)
        op_ids[i] = rng.choice(np.arange(512, 1024), N_STATES, replace=False)
        swap_t = t.copy()
        swap_t[ep.q_op, ep.q_s] = (int(t[ep.q_op, ep.q_s]) + 1) % N_STATES

        min_d = 2 if (use_target and ep.q_s != 0) else 1
        built = False
        for _ in range(100):
            d = int(rng.integers(min_d, 9))
            if use_target:
                ops_seq = []
                cur_s = 0
                if ep.q_s == 0:
                    ops_seq.append(ep.q_op)
                    cur_s = int(t[ep.q_op, 0])
                else:
                    op_pre = int(np.flatnonzero(t[:, 0] == ep.q_s)[0])
                    ops_seq.append(op_pre)
                    ops_seq.append(ep.q_op)
                    cur_s = int(t[ep.q_op, ep.q_s])
                while len(ops_seq) < d:
                    u = int(rng.integers(N_STATES))
                    ops_seq.append(u)
                    cur_s = int(t[u, cur_s])
            else:
                ops_seq = []
                cur_s = 0
                for _ in range(d):
                    cands = [u for u in range(N_STATES) if not (cur_s == ep.q_s and u == ep.q_op)]
                    u = cands[int(rng.integers(len(cands)))]
                    ops_seq.append(u)
                    cur_s = int(t[u, cur_s])

            perm = rng.permutation(k)
            chain = perm[:d]
            cand_fields = np.zeros((k, 4), dtype=np.int64)
            cand_route = np.full(c, -1, dtype=np.int64)
            cur_s = 0
            for step in range(d):
                node = int(chain[step])
                op = ops_seq[step]
                nxt_s = int(t[op, cur_s])
                br = int(branch_map[nxt_s])
                is_last = 1 if step == d - 1 else 0
                nxt_node = int(chain[step + 1]) if step + 1 < d else node
                decoy = int(perm[d]) if d < k else int(chain[0])
                left = nxt_node if br == 0 else decoy
                right = decoy if br == 0 else nxt_node
                cand_fields[node] = (op, left, right, is_last)
                cand_route[step] = node
                cur_s = nxt_s
            cand_ans = cur_s
            for extra in perm[d:]:
                cand_fields[int(extra)] = (
                    int(rng.integers(N_STATES)),
                    int(rng.integers(k)),
                    int(rng.integers(k)),
                    0,
                )
            if use_target:
                sw_ans, sw_stop, sw_addr = _simulate_symbolic_graph(
                    cand_fields, int(chain[0]), swap_t, k
                )
                # Certify swapped target NEVER achieves an exact joint match (#6292/#6295)!
                if sw_ans == cand_ans and sw_stop == d and np.array_equal(sw_addr, cand_route):
                    continue
            fields[i] = cand_fields
            starts[i] = int(chain[0])
            lengths[i] = d
            routes[i] = cand_route
            answers[i] = cand_ans
            built = True
            break
        if not built:
            raise RuntimeError(f"failed to certify swap-divergent graph for episode {i}")

    return DownstreamBatch(
        node_ids=node_ids,
        op_ids=op_ids,
        fields=fields,
        start=starts,
        table=tables,
        target_q_s=q_s_arr,
        target_q_op=q_op_arr,
        route_gt=routes,
        lengths=lengths,
        answer_gt=answers,
        uses_target=uses_arr,
    )


def build_masked_op_cartridge(table, present_mask, op_keys):
    """Build masked slot-factored cartridge using fixed declared BALANCED_NONHOM_BRANCH."""
    branch_map = ec2.BALANCED_NONHOM_BRANCH
    bsz = table.shape[0]
    vals = np.zeros((bsz, N_STATES, N_STATES, N_STATES + 1), dtype=np.float32)
    for b in range(bsz):
        for s in range(N_STATES):
            for u in range(N_STATES):
                if present_mask[b, s, u]:
                    ns = int(table[b, u, s])
                    vals[b, s, u, ns] = 1.0
                    vals[b, s, u, N_STATES] = float(branch_map[ns])
    return (
        op_keys,
        torch.from_numpy(vals).to(op_keys.device),
        torch.from_numpy(present_mask.astype(np.bool_)).to(op_keys.device),
    )


@torch.no_grad()
def rollout_masked_b6b(core, ds_batch, present_mask, table_override, device):
    """Clean-reader restart masked rollout on frozen B6b-B; missing cells return pred=-1."""
    core.eval()
    g_keys, g_raw, query = ec2.build_graph_tensors(ds_batch, device)
    op_keys = torch.from_numpy(ec2.op_dictionary()[ds_batch.op_ids]).to(device)
    op_k, op_v, p_mask = build_masked_op_cartridge(table_override, present_mask, op_keys)

    bsz, k, _ = g_keys.shape
    c = cap(k)
    rows = torch.arange(bsz, device=device)
    # Clean-reader restart: fresh core.start every pass!
    h = core.start.expand(bsz, -1).clone()

    stopped = torch.zeros(bsz, dtype=torch.bool, device=device)
    missing_hit = torch.zeros(bsz, dtype=torch.bool, device=device)
    stop_step = torch.full((bsz,), -1, dtype=torch.long, device=device)
    pred = torch.full((bsz,), -1, dtype=torch.long, device=device)
    addr = torch.full((bsz, c), -1, dtype=torch.long, device=device)
    first_use_state = torch.full((bsz,), -1, dtype=torch.long, device=device)
    tgt_s_t = torch.from_numpy(ds_batch.target_q_s).to(device)
    tgt_u_t = torch.from_numpy(ds_batch.target_q_op).to(device)

    for step in range(c):
        active = ~stopped
        if not bool(active.any().item()):
            break
        scores_g = (query[:, None] @ g_keys.transpose(1, 2)).squeeze(1)
        g_idx = unique(scores_g)
        valid_g = g_idx >= 0
        g_safe = g_idx.clamp(min=0)
        raw = g_raw[rows, g_safe]
        left_q, right_q, op_q, h_bit = raw.split([WIDTH, WIDTH, ec2.OP_WIDTH, 1], -1)

        cont = active & valid_g
        if not bool(cont.any().item()):
            break
        s_slot = (
            torch.zeros(bsz, dtype=torch.long, device=device)
            if step == 0
            else core._recurrent_logits(h).argmax(-1)
        )
        u_slot = (op_q[:, None] @ op_k.transpose(1, 2)).squeeze(1).argmax(-1)
        is_present = p_mask[rows, s_slot, u_slot]

        hit_miss = cont & (~is_present)
        if bool(hit_miss.any().item()):
            missing_hit = missing_hit | hit_miss
            addr[hit_miss, step] = g_idx[hit_miss]
            pred[hit_miss] = -1  # explicit "missing" return (#6240 Rule 5)
            stop_step[hit_miss] = step + 1
            stopped = stopped | hit_miss

        advance = cont & is_present
        if bool(advance.any().item()):
            addr[advance, step] = g_idx[advance]
            payload = op_v[rows, s_slot, u_slot]  # (B, 9)
            next_oh, br_read = payload.split([N_STATES, 1], -1)
            h_next = F.normalize(core.state_embed(next_oh), dim=-1, eps=1e-6)
            dec_cur = unique(core.decoder(h_next))
            is_first_tgt = (
                advance & (s_slot == tgt_s_t) & (u_slot == tgt_u_t) & (first_use_state < 0)
            )
            if bool(is_first_tgt.any().item()):
                first_use_state[is_first_tgt] = dec_cur[is_first_tgt]
            br_logit = core.branch_head(torch.cat((br_read, h_next), dim=1))[:, 0]
            h_logit = core.halt_head(torch.cat((h_bit, h_next), dim=1))[:, 0]
            go_right = (br_logit >= 0).unsqueeze(-1)
            next_q = torch.where(go_right, right_q, left_q)
            h = torch.where(advance.unsqueeze(-1), h_next, h)
            query = torch.where(advance.unsqueeze(-1), next_q, query)

            hit_halt = advance & (h_logit >= 0)
            if bool(hit_halt.any().item()):
                pred[hit_halt] = dec_cur[hit_halt]
                stop_step[hit_halt] = step + 1
                stopped = stopped | hit_halt

    return {
        "pred": pred.cpu().numpy(),
        "stopped": stopped.cpu().numpy(),
        "missing_hit": missing_hit.cpu().numpy(),
        "stop_step": stop_step.cpu().numpy(),
        "addr": addr.cpu().numpy(),
        "first_use_state": first_use_state.cpu().numpy(),
    }


def validate_downstream_arrays(out, ds_batch, k=12):
    """Validate exact keys, shapes, dtypes, value ranges, and termination invariants (#6295)."""
    n = int(len(ds_batch.lengths))
    c = cap(k)
    req = ("pred", "stopped", "missing_hit", "stop_step", "addr", "first_use_state")
    if set(out.keys()) != set(req):
        raise ValueError(f"downstream array keys mismatch: {sorted(out.keys())}")
    pred = np.asarray(out["pred"])
    stopped = np.asarray(out["stopped"])
    missing = np.asarray(out["missing_hit"])
    stop_step = np.asarray(out["stop_step"])
    addr = np.asarray(out["addr"])
    fus = np.asarray(out["first_use_state"])

    if pred.shape != (n,) or not np.issubdtype(pred.dtype, np.integer):
        raise ValueError("invalid pred shape/dtype")
    if stopped.shape != (n,) or stopped.dtype != np.bool_:
        raise ValueError("invalid stopped shape/dtype")
    if missing.shape != (n,) or missing.dtype != np.bool_:
        raise ValueError("invalid missing_hit shape/dtype")
    if stop_step.shape != (n,) or not np.issubdtype(stop_step.dtype, np.integer):
        raise ValueError("invalid stop_step shape/dtype")
    if addr.shape != (n, c) or not np.issubdtype(addr.dtype, np.integer):
        raise ValueError("invalid addr shape/dtype")
    if fus.shape != (n,) or not np.issubdtype(fus.dtype, np.integer):
        raise ValueError("invalid first_use_state shape/dtype")

    if np.any((pred < -1) | (pred >= N_STATES)):
        raise ValueError("pred out of range [-1..7]")
    if np.any((fus < -1) | (fus >= N_STATES)):
        raise ValueError("first_use_state out of range [-1..7]")
    if np.any(missing & (~stopped | (pred != -1) | (stop_step < 1) | (stop_step > c))):
        raise ValueError("missing_hit termination invariant violated")
    if np.any((~stopped) & ((pred != -1) | (stop_step != -1))):
        raise ValueError("unstopped rollout invariant violated")
    if np.any(stopped & (~missing) & ((stop_step < 1) | (stop_step > c))):
        raise ValueError("stopped stop_step range violated")
    for i in range(n):
        if stopped[i]:
            st = int(stop_step[i])
            if np.any((addr[i, :st] < 0) | (addr[i, :st] >= k)):
                raise ValueError("stopped addr prefix out of range")
            if np.any(addr[i, st:] != -1):
                raise ValueError("stopped addr suffix must be -1")
        else:
            if np.any((addr[i] < -1) | (addr[i] >= k)):
                raise ValueError("unstopped addr out of range")


def score_downstream_rollout(out, ds_batch, *, ref_out=None, k=12):
    """Score exact joint (stopped + answer + route + stop) and explicit missing hits (#6295)."""
    validate_downstream_arrays(out, ds_batch, k=k)
    n = int(len(ds_batch.lengths))
    exact_ans = out["stopped"] & (~out["missing_hit"]) & (out["pred"] == ds_batch.answer_gt)
    exact_stop = out["stopped"] & (out["stop_step"] == ds_batch.lengths) & (~out["missing_hit"])
    exact_route = np.all(out["addr"] == ds_batch.route_gt, axis=1)
    joint = exact_ans & exact_stop & exact_route
    explicit_missing = (
        out["stopped"] & out["missing_hit"] & (out["pred"] == -1) & (out["stop_step"] >= 1)
    )
    res = {
        "n": n,
        "n_joint": int(joint.sum()),
        "joint_rate": float(joint.mean()) if n else 0.0,
        "n_explicit_missing": int(explicit_missing.sum()),
        "explicit_missing_rate": float(explicit_missing.mean()) if n else 0.0,
    }
    if ref_out is not None:
        validate_downstream_arrays(ref_out, ds_batch, k=k)
        diverged_first = (out["first_use_state"] >= 0) & (
            out["first_use_state"] != ref_out["first_use_state"]
        )
        res["n_first_use_diverged"] = int(diverged_first.sum())
        res["first_use_diverged_rate"] = float(diverged_first.mean()) if n else 0.0
        res["n_final_reconverged"] = int(exact_ans.sum())
        res["final_reconvergence_rate"] = float(exact_ans.mean()) if n else 0.0
    return res


def evaluate_downstream_masked(core, episodes, preds, seed, device):
    """Run all 4 clean-restart masked passes (induced, removed, swapped, exact-solver)."""
    rng = np.random.default_rng(seed * 193 + 506281)
    ds_tgt = _build_downstream_graphs(episodes, rng, use_target=True, k=12)
    ds_ret = _build_downstream_graphs(episodes, rng, use_target=False, k=12)
    n = len(episodes)

    base_mask = np.ones((n, N_STATES, N_STATES), dtype=np.bool_)
    for i, ep in enumerate(episodes):
        base_mask[i, ep.q_s, ep.q_op] = False

    ind_mask = base_mask.copy()
    ind_table = ds_tgt.table.copy()
    for i, ep in enumerate(episodes):
        if int(preds[i]) < N_STATES:
            ind_mask[i, ep.q_s, ep.q_op] = True
            ind_table[i, ep.q_op, ep.q_s] = int(preds[i])
    out_ind_tgt = rollout_masked_b6b(core, ds_tgt, ind_mask, ind_table, device)
    out_ind_ret = rollout_masked_b6b(core, ds_ret, ind_mask, ind_table, device)
    out_base_ret = rollout_masked_b6b(core, ds_ret, base_mask, ds_ret.table, device)

    out_rem_tgt = rollout_masked_b6b(core, ds_tgt, base_mask, ds_tgt.table, device)

    swap_mask = np.ones((n, N_STATES, N_STATES), dtype=np.bool_)
    swap_table = ds_tgt.table.copy()
    for i, ep in enumerate(episodes):
        swap_table[i, ep.q_op, ep.q_s] = (int(ds_tgt.table[i, ep.q_op, ep.q_s]) + 1) % N_STATES
    out_swap_tgt = rollout_masked_b6b(core, ds_tgt, swap_mask, swap_table, device)

    full_mask = np.ones((n, N_STATES, N_STATES), dtype=np.bool_)
    out_sol_tgt = rollout_masked_b6b(core, ds_tgt, full_mask, ds_tgt.table, device)
    out_sol_ret = rollout_masked_b6b(core, ds_ret, full_mask, ds_ret.table, device)

    base_ret_ok = (
        out_base_ret["stopped"]
        & (~out_base_ret["missing_hit"])
        & (out_base_ret["pred"] == ds_ret.answer_gt)
        & (out_base_ret["stop_step"] == ds_ret.lengths)
        & np.all(out_base_ret["addr"] == ds_ret.route_gt, axis=1)
    )
    ind_ret_ok = (
        out_ind_ret["stopped"]
        & (~out_ind_ret["missing_hit"])
        & (out_ind_ret["pred"] == ds_ret.answer_gt)
        & (out_ind_ret["stop_step"] == ds_ret.lengths)
        & np.all(out_ind_ret["addr"] == ds_ret.route_gt, axis=1)
    )
    n_regressions = int((base_ret_ok & (~ind_ret_ok)).sum())

    return {
        "with_induced_target": score_downstream_rollout(out_ind_tgt, ds_tgt),
        "with_induced_retained": {
            **score_downstream_rollout(out_ind_ret, ds_ret),
            "n_regressions": n_regressions,
        },
        "removed_target": score_downstream_rollout(out_rem_tgt, ds_tgt),
        "swapped_target": score_downstream_rollout(
            out_swap_tgt, ds_tgt, ref_out=out_sol_tgt
        ),
        "with_exact_solver_target": score_downstream_rollout(out_sol_tgt, ds_tgt),
        "with_exact_solver_retained": score_downstream_rollout(out_sol_ret, ds_ret),
    }, {
        "ds_tgt": ds_tgt,
        "ds_ret": ds_ret,
        "out_ind_tgt": out_ind_tgt,
        "out_ind_ret": out_ind_ret,
        "out_base_ret": out_base_ret,
        "out_rem_tgt": out_rem_tgt,
        "out_swap_tgt": out_swap_tgt,
        "out_sol_tgt": out_sol_tgt,
        "out_sol_ret": out_sol_ret,
    }
