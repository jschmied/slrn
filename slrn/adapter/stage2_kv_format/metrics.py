"""15-cluster bootstrap, duplicate-free copy + rotated category quartet joins, per-position reporting, and 4b-F verdict."""

import hashlib

import numpy as np

from ..bench import require
from ..stage2_slot_patch.metrics import counts
from .protocol import (
    BOOTSTRAP_DRAWS_SHA,
    BOOTSTRAP_SEED,
    N_CAT_ROWS,
    N_CLUSTERS,
    N_COPY_ROWS,
    N_H1,
    TAIL,
)

H1_FLOOR = 0.90
CHAIN_LIMITS = {"category": 0.80, "copy": 0.80, "all_four": 0.70}


def draws(n_clusters=N_CLUSTERS, n_draws=200000):
    arr = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, n_clusters, size=(n_draws, n_clusters), dtype=np.int64
    )
    if n_clusters == N_CLUSTERS and n_draws == 200000:
        pin = hashlib.sha256(np.ascontiguousarray(arr, dtype="<i8").tobytes()).hexdigest()
        require(pin == BOOTSTRAP_DRAWS_SHA, f"bootstrap draw pin drift: {pin}")
    return arr


def intervals(index, n_clusters=N_CLUSTERS):
    weights = np.zeros((len(index), n_clusters), dtype=np.float32)
    np.add.at(weights, (np.arange(len(index))[:, None], index), 1)
    cache = {}

    def interval(x, contrast=False):
        arr = np.asarray(x, dtype=np.float32)
        require(arr.shape == (n_clusters,), f"expected ({n_clusters},) cluster rates, got {arr.shape}")
        key = (contrast, arr.tobytes())
        if key not in cache:
            samples = (weights @ arr).astype(np.float64) / n_clusters
            q = [0.025, 0.975] if contrast else TAIL
            cache[key] = np.quantile(samples, q, method="linear").tolist()
        return cache[key]

    return interval


def check_task_scores(rows, a, candidates, *, allow_chain_invalid=False):
    """Verify full-vocab greedy and candidate recount for uniform-task rows (copy or category)."""
    gold = np.asarray([r["gold"] for r in rows], dtype=np.int64)
    require(np.array_equal(a["gold"], gold), "task gold drift")
    if allow_chain_invalid and "chain_invalid" in a:
        valid = ~np.asarray(a["chain_invalid"], dtype=bool)
    else:
        valid = np.ones(len(gold), dtype=bool)
    for k, v in a.items():
        if k == "chain_invalid":
            continue
        require(np.isfinite(v[valid] if v.ndim == 1 else v).all(), f"nonfinite {k}")
    ids = np.asarray(candidates, dtype=np.int64)
    z = a["candidate"]
    require(z.shape == (len(gold), len(ids)) and np.isin(gold, ids).all(), "task candidates")
    if not valid.any():
        return
    zv = z[valid]
    gv = gold[valid]
    match = gv[:, None] == ids
    good = zv[match]
    rival = np.where(match, -np.inf, zv).max(1)
    ties = zv == zv.max(1, keepdims=True)
    forced = np.where(ties, ids, np.iinfo(np.int64).max).min(1)
    other = a["other"][valid]
    idx = a["other_id"][valid]
    top = np.where((good > other) | ((good == other) & (gv < idx)), gv, idx)
    high = np.maximum(good, other)
    lse = a["lse"][valid]
    require(
        (other >= rival).all()
        and (gv != idx).all()
        and (lse >= high).all()
        and (a["ties"][valid] >= 1 + (other == good)).all(),
        "rival or tie drift",
    )
    for key, val in (
        ("top", top),
        ("top_logit", high),
        ("forced", forced),
        ("forced_ties", ties.sum(1)),
        ("margin", good - other),
        ("forced_margin", good - rival),
        ("nll", lse - good),
    ):
        require(np.array_equal(val, a[key][valid]), f"recount drift {key}")


def _pair_cluster_map(panel):
    p2c = {}
    for b in panel["banks"]:
        for p in b["pair_indices"]:
            p2c[p] = b["cluster_id"]
    require(len(p2c) == 60, "expected 60 pairs across 15 clusters")
    return p2c


def summarize_ceiling(
    panel,
    copy_data,
    cat_data,
    interval,
    *,
    allow_chain_invalid=True,
    expected_copy_invalid=None,
    expected_cat_invalid=None,
):
    """Join 120 unique copy outcomes + 480 rotated category outcomes explicitly by h1_id and (pair_idx, rotation)."""
    copy_rows = panel["copy_rows"]
    cat_rows = panel["cat_rows"]
    require(len(copy_rows) == N_COPY_ROWS and len(cat_rows) == N_CAT_ROWS, "row count drift")

    if allow_chain_invalid:
        require(
            "chain_invalid" in copy_data and "chain_invalid" in cat_data,
            "missing required chain_invalid masks",
        )
        cp_inv = copy_data["chain_invalid"]
        ct_inv = cat_data["chain_invalid"]
        require(
            isinstance(cp_inv, np.ndarray)
            and cp_inv.dtype == np.bool_
            and cp_inv.shape == (N_COPY_ROWS,)
            and isinstance(ct_inv, np.ndarray)
            and ct_inv.dtype == np.bool_
            and ct_inv.shape == (N_CAT_ROWS,),
            "chain_invalid mask dtype or shape drift",
        )
        if expected_copy_invalid is not None:
            require(
                np.array_equal(cp_inv, expected_copy_invalid),
                "copy chain_invalid mask mismatch against TEXT-H1 misses",
            )
        if expected_cat_invalid is not None:
            require(
                np.array_equal(ct_inv, expected_cat_invalid),
                "category chain_invalid mask mismatch against TEXT-H1 misses",
            )

    check_task_scores(
        copy_rows, copy_data, panel["candidates"]["copy"], allow_chain_invalid=allow_chain_invalid
    )
    check_task_scores(
        cat_rows, cat_data, panel["candidates"]["category"], allow_chain_invalid=allow_chain_invalid
    )

    copy_hits = copy_data["top"] == copy_data["gold"]
    cat_hits = cat_data["top"] == cat_data["gold"]
    copy_forced = copy_data["forced"] == copy_data["gold"]
    cat_forced = cat_data["forced"] == cat_data["gold"]
    if allow_chain_invalid:
        cp_valid = ~copy_data["chain_invalid"]
        ct_valid = ~cat_data["chain_invalid"]
        copy_hits = copy_hits & cp_valid
        cat_hits = cat_hits & ct_valid
        copy_forced = copy_forced & cp_valid
        cat_forced = cat_forced & ct_valid

    # Map copy hits explicitly by h1_id (never relying on row order!).
    copy_hit_by_h1 = {cr["h1_id"]: bool(copy_hits[i]) for i, cr in enumerate(copy_rows)}
    require(len(copy_hit_by_h1) == N_H1, "copy h1 coverage")

    # Join category endpoints explicitly by (pair_idx, rotation) (#4856).
    cat_by_pr = {}
    for i, cr in enumerate(cat_rows):
        cat_by_pr.setdefault((cr["pair_idx"], cr["rotation"]), []).append((i, cr))
    require(
        len(cat_by_pr) == 240 and all(len(v) == 2 for v in cat_by_pr.values()),
        "expected 240 (pair_idx, rotation) pairs of 2 endpoints",
    )

    p2c = _pair_cluster_map(panel)
    quartets_pair = np.zeros((60, 4), dtype=bool)
    cluster_quartets = [[] for _ in range(N_CLUSTERS)]
    for (p, rot), pair_entries in sorted(cat_by_pr.items()):
        (i0, r0), (i1, r1) = pair_entries
        require(
            r0["role"] != r1["role"] and r0["opp_h1_id"] == r1["h1_id"],
            f"endpoint join mismatch pair={p} rot={rot}",
        )
        q_ok = bool(
            copy_hit_by_h1[r0["h1_id"]]
            and copy_hit_by_h1[r1["h1_id"]]
            and cat_hits[i0]
            and cat_hits[i1]
        )
        quartets_pair[p, rot] = q_ok
        cluster_quartets[p2c[p]].append(q_ok)

    # Assert exact 8 copy, 32 category, and 16 quartet observations per reciprocal cluster (#4856).
    copy_cl = np.zeros(N_CLUSTERS, dtype=np.float64)
    cat_cl = np.zeros(N_CLUSTERS, dtype=np.float64)
    all4_cl = np.zeros(N_CLUSTERS, dtype=np.float64)
    for c_id in range(N_CLUSTERS):
        cp_c = [bool(copy_hits[i]) for i, r in enumerate(copy_rows) if r["cluster_id"] == c_id]
        ct_c = [bool(cat_hits[i]) for i, r in enumerate(cat_rows) if r["cluster_id"] == c_id]
        q_c = cluster_quartets[c_id]
        require(
            len(cp_c) == 8 and len(ct_c) == 32 and len(q_c) == 16,
            f"cluster {c_id} observation counts drift: copy={len(cp_c)} cat={len(ct_c)} q={len(q_c)}",
        )
        copy_cl[c_id] = float(np.mean(cp_c))
        cat_cl[c_id] = float(np.mean(ct_c))
        all4_cl[c_id] = float(np.mean(q_c))

    # Per-position accuracy (option slot 0..3) on category; explicit N/A on copy (#4846/#4848).
    cat_by_pos = {}
    for pos in range(4):
        idx_p = [i for i, r in enumerate(cat_rows) if r["position"] == pos]
        require(len(idx_p) == 120, f"expected 120 category rows at pos {pos}")
        cat_by_pos[str(pos)] = counts(cat_hits[idx_p])

    both_endpoints = quartets_pair.all(axis=1)  # all 4 rotations required (#4856)

    # Report category first, then copy (120 unique, position N/A), then all_four.
    summary = {
        "effective_n": N_CLUSTERS,
        "category": {
            **counts(cat_hits),
            "lb": interval(cat_cl),
            "forced": counts(cat_forced),
            "by_position": cat_by_pos,
        },
        "copy": {
            **counts(copy_hits),
            "lb": interval(copy_cl),
            "forced": counts(copy_forced),
            "unique_contexts": N_COPY_ROWS,
            "position": "N/A",
        },
        "all_four": {
            **counts(quartets_pair),
            "lb": interval(all4_cl),
        },
        "both_endpoints_correct": counts(both_endpoints),
        "per_cluster": {
            "category": cat_cl.tolist(),
            "copy": copy_cl.tolist(),
            "all_four": all4_cl.tolist(),
        },
    }
    rates = {"category": cat_cl, "copy": copy_cl, "all_four": all4_cl}
    checks = {
        k: {
            "rate": float(rates[k].mean()),
            "lb": summary[k]["lb"],
            "minimum": floor,
            "passed": bool(summary[k]["lb"] >= floor),
        }
        for k, floor in CHAIN_LIMITS.items()
    }
    summary["checks"] = checks
    summary["passed"] = all(v["passed"] for v in checks.values())
    return summary, rates


def check_text_null(panel, null_copy, null_copy_meta, null_cat, null_cat_meta, interval):
    """Verify TEXT-NULL-CHECK raw opposing logits equality (explicit opp_h1_id & (pair_idx, rot)) and 0/240 all_four."""
    summary, _ = summarize_ceiling(
        panel, null_copy, null_cat, interval, allow_chain_invalid=False
    )
    copy_top = null_copy["top"]
    copy_top_eq = all(
        int(copy_top[r["h1_id"]]) == int(copy_top[r["opp_h1_id"]]) for r in panel["copy_rows"]
    )
    cat_top = null_cat["top"]
    cat_top_eq = all(
        int(cat_top[r["row_idx"]]) == int(cat_top[r["opponent_row"]]) for r in panel["cat_rows"]
    )
    copy_logits_eq = bool(null_copy_meta.get("opposing_logits_equal", False))
    cat_logits_eq = bool(null_cat_meta.get("opposing_logits_equal", False))
    prov_ok = bool(
        null_copy_meta.get("provenance_verified", False)
        and null_cat_meta.get("provenance_verified", False)
    )
    zero_all4 = summary["all_four"]["hits"] == 0
    zero_both = summary["both_endpoints_correct"]["hits"] == 0
    return {
        "passed": bool(
            copy_logits_eq
            and cat_logits_eq
            and copy_top_eq
            and cat_top_eq
            and prov_ok
            and zero_all4
            and zero_both
        ),
        "copy_opposing_logits_equal": copy_logits_eq,
        "category_opposing_logits_equal": cat_logits_eq,
        "copy_opposing_top_equal": copy_top_eq,
        "category_opposing_top_equal": cat_top_eq,
        "provenance_verified": prov_ok,
        "all_four": summary["all_four"],
        "both_endpoints_correct": summary["both_endpoints_correct"],
        "category": summary["category"],
        "copy": summary["copy"],
    }


def decide(integrity_checks, h1_summary, s_2turn, s_masked):
    """Ordered Step 4b-F verdict: inconclusive -> PASS_BOTH -> PASS_2TURN_ONLY -> FAIL_FORMAT."""
    failed_int = [k for k, v in integrity_checks.items() if not v.get("passed", False)]
    if failed_int:
        return {
            "interpretation": "inconclusive",
            "failed_integrity": failed_int,
            "decision": "stop_for_review",
        }
    if not h1_summary["passed"] or not s_2turn["passed"]:
        return {
            "interpretation": "FAIL_FORMAT",
            "failed_integrity": [],
            "decision": "stop_for_review",
        }
    if s_masked["passed"]:
        return {
            "interpretation": "PASS_BOTH",
            "failed_integrity": [],
            "decision": "stop_for_review",
        }
    return {
        "interpretation": "PASS_2TURN_ONLY",
        "failed_integrity": [],
        "decision": "stop_for_review",
    }


def recount_full(panel, data, meta, replay_checks, index15):
    """Full reload-from-disk recount for Step 4b-F."""
    interval = intervals(index15)
    check_task_scores(
        panel["h1_rows"], data["TEXT-H1"], panel["candidates"]["copy"], allow_chain_invalid=False
    )
    h1_hits = data["TEXT-H1"]["top"] == data["TEXT-H1"]["gold"]
    h1_cl = np.zeros(N_CLUSTERS, dtype=np.float64)
    for c_id in range(N_CLUSTERS):
        vals = [bool(h1_hits[i]) for i, r in enumerate(panel["h1_rows"]) if r["cluster_id"] == c_id]
        require(len(vals) == 8, f"expected 8 H1 rows in cluster {c_id}")
        h1_cl[c_id] = float(np.mean(vals))
    h1_lb = interval(h1_cl)
    h1_summary = {
        "copy": {**counts(h1_hits), "lb": h1_lb, "minimum": H1_FLOOR},
        "passed": bool(h1_lb >= H1_FLOOR),
        "per_cluster": h1_cl.tolist(),
    }

    h1_miss_by_id = {
        r["h1_id"]: (not bool(h1_hits[i])) for i, r in enumerate(panel["h1_rows"])
    }
    exp_copy_invalid = np.asarray(
        [h1_miss_by_id[r["h1_id"]] for r in panel["copy_rows"]], dtype=bool
    )
    exp_cat_invalid = np.asarray(
        [h1_miss_by_id[r["h1_id"]] for r in panel["cat_rows"]], dtype=bool
    )

    s_2turn, _ = summarize_ceiling(
        panel,
        data["TEXT-CHAIN-2TURN-copy"],
        data["TEXT-CHAIN-2TURN-category"],
        interval,
        allow_chain_invalid=True,
        expected_copy_invalid=exp_copy_invalid,
        expected_cat_invalid=exp_cat_invalid,
    )
    s_masked, _ = summarize_ceiling(
        panel,
        data["TEXT-CHAIN-MASKED-1B-copy"],
        data["TEXT-CHAIN-MASKED-1B-category"],
        interval,
        allow_chain_invalid=True,
        expected_copy_invalid=exp_copy_invalid,
        expected_cat_invalid=exp_cat_invalid,
    )
    null_chk = check_text_null(
        panel,
        data["TEXT-NULL-CHECK-copy"],
        meta["TEXT-NULL-CHECK-copy"],
        data["TEXT-NULL-CHECK-category"],
        meta["TEXT-NULL-CHECK-category"],
        interval,
    )

    prov_arms = [
        "TEXT-CHAIN-2TURN-copy",
        "TEXT-CHAIN-2TURN-category",
        "TEXT-CHAIN-MASKED-1B-copy",
        "TEXT-CHAIN-MASKED-1B-category",
        "TEXT-NULL-CHECK-copy",
        "TEXT-NULL-CHECK-category",
    ]
    prov_ok = all(meta.get(a, {}).get("provenance_verified") is True for a in prov_arms)
    replay_ok = bool(
        replay_checks.get("copy", {}).get("passed", False)
        and replay_checks.get("category", {}).get("passed", False)
    )
    integrity_checks = {
        "replay_copy": replay_checks["copy"],
        "replay_category": replay_checks["category"],
        "replay_all": {"passed": replay_ok},
        "noncarrier_kv_provenance": {"passed": prov_ok, "arms_checked": prov_arms},
        "text_null_0_of_240": null_chk,
    }
    verdict = decide(integrity_checks, h1_summary, s_2turn, s_masked)
    return {
        **verdict,
        "effective_n": N_CLUSTERS,
        "integrity_checks": integrity_checks,
        "text_h1": h1_summary,
        "text_chain_2turn": s_2turn,
        "text_chain_masked_1b": s_masked,
        "text_null": null_chk,
    }
