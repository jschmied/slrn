"""Whole-bank bootstrap (n=30), #4864/#4900 mask join checks, WRONG-Q/PERM-H1/null recount, and 4c verdict."""

import hashlib

import numpy as np

from ..bench import require
from ..stage2_slot_patch.metrics import counts
from .protocol import (
    BOOTSTRAP_DRAWS_SHA,
    BOOTSTRAP_SEED,
    N_BANKS,
    N_H1,
    N_H2_ROWS,
    N_QUARTETS,
    TAIL,
)

H1_FLOOR = 0.90
POSITIVE_LIMITS = {"category": 0.80, "copy": 0.80, "all_four": 0.70}
PASS_LIMITS = {
    "category": 0.80,
    "copy": 0.80,
    "all_four": 0.70,
    "noninferiority": -0.15,
    "wrong_q_old_gold_max": 0.05,
    "perm_h1_all_four": 0.70,
}


def draws(n_banks=N_BANKS, n_draws=200000):
    arr = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, n_banks, size=(n_draws, n_banks), dtype=np.int64
    )
    if n_banks == N_BANKS and n_draws == 200000:
        pin = hashlib.sha256(np.ascontiguousarray(arr, dtype="<i8").tobytes()).hexdigest()
        require(pin == BOOTSTRAP_DRAWS_SHA, f"bootstrap draw pin drift: {pin}")
    return arr


def intervals(index, n_banks=N_BANKS):
    weights = np.zeros((len(index), n_banks), dtype=np.float32)
    np.add.at(weights, (np.arange(len(index))[:, None], index), 1)
    cache = {}

    def interval(x, contrast=False):
        arr = np.asarray(x, dtype=np.float32)
        require(arr.shape == (n_banks,), f"expected ({n_banks},) bank rates, got {arr.shape}")
        key = (contrast, arr.tobytes())
        if key not in cache:
            samples = (weights @ arr).astype(np.float64) / n_banks
            q = [0.025, 0.975] if contrast else TAIL
            cache[key] = np.quantile(samples, q, method="linear").tolist()
        return cache[key]

    return interval


def check_h1_scores(rows, a, candidates, *, gold_key="gold"):
    gold = np.asarray([r[gold_key] for r in rows], dtype=np.int64)
    require(
        np.array_equal(a["gold"], gold) and all(np.isfinite(v).all() for v in a.values()),
        f"H1 target or finite drift ({gold_key})",
    )
    ids = np.asarray(candidates, dtype=np.int64)
    z = a["candidate"]
    require(z.shape == (len(gold), len(ids)) and np.isin(gold, ids).all(), "H1 candidates")
    match = gold[:, None] == ids
    good = z[match]
    rival = np.where(match, -np.inf, z).max(1)
    ties = z == z.max(1, keepdims=True)
    forced = np.where(ties, ids, np.iinfo(np.int64).max).min(1)
    other = a["other"]
    idx = a["other_id"]
    top = np.where((good > other) | ((good == other) & (gold < idx)), gold, idx)
    high = np.maximum(good, other)
    lse = a["lse"]
    require(
        (other >= rival).all()
        and (gold != idx).all()
        and (lse >= high).all()
        and (a["ties"] >= 1 + (other == good)).all(),
        "H1 rival/tie drift",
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
        require(np.array_equal(val, a[key]), f"H1 logit recount {key}")


def check_h2_scores(
    panel,
    a,
    *,
    gold_key="gold",
    allow_chain_invalid=False,
    expected_chain_invalid=None,
):
    """Verify full-vocab greedy, candidate recount, and strict chain_invalid mask rules on 960 Hop-2 rows."""
    rows = panel["h2_rows"]
    gold = np.asarray([r[gold_key] for r in rows], dtype=np.int64)
    require(len(rows) == N_H2_ROWS and np.array_equal(a["gold"], gold), f"H2 gold drift ({gold_key})")

    if allow_chain_invalid:
        require("chain_invalid" in a, "missing required chain_invalid mask")
        mask = a["chain_invalid"]
        require(
            isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.shape == (N_H2_ROWS,),
            "chain_invalid mask dtype or shape drift",
        )
        if expected_chain_invalid is not None:
            require(
                np.array_equal(mask, expected_chain_invalid),
                "chain_invalid mask mismatch against expected H1 misses",
            )
    else:
        require("chain_invalid" not in a, "unexpected chain_invalid mask on unmasked arm")

    for k, v in a.items():
        if k == "chain_invalid":
            continue
        require(np.isfinite(v).all(), f"nonfinite {k}")

    for j, task in enumerate(("copy", "category")):
        ids = np.asarray(panel["candidates"][task], dtype=np.int64)
        g = gold[j::2]
        z = a[f"{task}_logits"]
        require(z.shape == (N_H2_ROWS // 2, len(ids)) and np.isin(g, ids).all(), f"H2 candidates {task}")
        match = g[:, None] == ids
        good = z[match]
        rival = np.where(match, -np.inf, z).max(1)
        ties = z == z.max(1, keepdims=True)
        forced = np.where(ties, ids, np.iinfo(np.int64).max).min(1)
        other = a["other"][j::2]
        idx = a["other_id"][j::2]
        top = np.where((good > other) | ((good == other) & (g < idx)), g, idx)
        high = np.maximum(good, other)
        lse = a["lse"][j::2]
        require(
            (other >= rival).all()
            and (g != idx).all()
            and (lse >= high).all()
            and (a["ties"][j::2] >= 1 + (other == good)).all(),
            f"H2 rival/tie drift {task}",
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
            require(np.array_equal(val, a[key][j::2]), f"H2 recount drift {task} {key}")


def _pair_bank_map(panel):
    p2b = {}
    for b in panel["banks"]:
        for p in b["pair_indices"]:
            p2b[p] = b["bank_id"]
    require(len(p2b) == 60, "expected 60 pairs across 30 banks")
    return p2b


def summarize_h2_arm(
    panel,
    a,
    interval,
    *,
    gold_key="gold",
    pos_key="position",
    allow_chain_invalid=False,
    expected_chain_invalid=None,
):
    """Summarize 960 Hop-2 rows (480 copy + 480 category, 240 quartets, 30 disjoint banks)."""
    check_h2_scores(
        panel,
        a,
        gold_key=gold_key,
        allow_chain_invalid=allow_chain_invalid,
        expected_chain_invalid=expected_chain_invalid,
    )
    rows = panel["h2_rows"]
    hits = a["top"] == a["gold"]
    forced_hits = a["forced"] == a["gold"]
    if allow_chain_invalid:
        valid = ~a["chain_invalid"]
        hits = hits & valid
        forced_hits = forced_hits & valid

    copy_hits = hits[0::2]
    cat_hits = hits[1::2]
    copy_forced = forced_hits[0::2]
    cat_forced = forced_hits[1::2]

    quartets = hits.reshape(N_QUARTETS, 4).all(axis=1)
    both_endpoints = quartets.reshape(60, 4).all(axis=1)

    p2b = _pair_bank_map(panel)
    bank_copy = np.zeros(N_BANKS, dtype=np.float64)
    bank_cat = np.zeros(N_BANKS, dtype=np.float64)
    bank_all4 = np.zeros(N_BANKS, dtype=np.float64)
    for b_id in range(N_BANKS):
        cp_idx = [i // 2 for i, r in enumerate(rows) if i % 2 == 0 and r["bank_id"] == b_id]
        ct_idx = [i // 2 for i, r in enumerate(rows) if i % 2 == 1 and r["bank_id"] == b_id]
        q_idx = [p * 4 + rot for p in range(60) if p2b[p] == b_id for rot in range(4)]
        require(
            len(cp_idx) == 16 and len(ct_idx) == 16 and len(q_idx) == 8,
            f"bank {b_id} counts drift",
        )
        bank_copy[b_id] = float(copy_hits[cp_idx].mean())
        bank_cat[b_id] = float(cat_hits[ct_idx].mean())
        bank_all4[b_id] = float(quartets[q_idx].mean())

    cat_by_pos = {}
    for pos in range(4):
        idx_p = [i // 2 for i, r in enumerate(rows) if i % 2 == 1 and r[pos_key] == pos]
        require(len(idx_p) == 120, f"expected 120 category rows at {pos_key}={pos}")
        cat_by_pos[str(pos)] = counts(cat_hits[idx_p])

    summary = {
        "effective_n": N_BANKS,
        "category": {
            **counts(cat_hits),
            "lb": interval(bank_cat),
            "forced": counts(cat_forced),
            "by_position": cat_by_pos,
        },
        "copy": {
            **counts(copy_hits),
            "lb": interval(bank_copy),
            "forced": counts(copy_forced),
        },
        "all_four": {
            **counts(quartets),
            "lb": interval(bank_all4),
        },
        "both_endpoints_correct": counts(both_endpoints),
        "per_bank": {
            "category": bank_cat.tolist(),
            "copy": bank_copy.tolist(),
            "all_four": bank_all4.tolist(),
        },
    }
    rates = {"category": bank_cat, "copy": bank_copy, "all_four": bank_all4}
    return summary, rates


def _rate(c):
    return float(c["hits"] / c["total"])


def check_positive_control(summary):
    checks = {
        k: {
            "rate": _rate(summary[k]),
            "lb": summary[k]["lb"],
            "minimum": floor,
            "passed": bool(summary[k]["lb"] >= floor),
        }
        for k, floor in POSITIVE_LIMITS.items()
    }
    return {**summary, "checks": checks, "passed": all(v["passed"] for v in checks.values())}


def check_null_arm(panel, null_data, null_meta, interval):
    """Verify identical-carrier 0/240 null: raw opposing logits equal before any mask, 0/240 all_four, 0/60 both."""
    summary, _ = summarize_h2_arm(panel, null_data, interval, allow_chain_invalid=False)
    rows = panel["h2_rows"]
    opp = np.asarray([r["opponent_row"] for r in rows], dtype=np.int64)
    stored_eq = bool(
        np.array_equal(null_data["top"], null_data["top"][opp])
        and np.array_equal(null_data["top_logit"], null_data["top_logit"][opp])
        and np.array_equal(null_data["lse"], null_data["lse"][opp])
        and np.array_equal(null_data["copy_logits"], null_data["copy_logits"][opp[0::2] // 2])
        and np.array_equal(null_data["category_logits"], null_data["category_logits"][opp[1::2] // 2])
    )
    runtime_eq = bool(null_meta.get("opposing_logits_equal", False))
    prov_ok = bool(
        null_meta.get("provenance_verified", False)
        and null_meta.get("slot_hash_verified", False)
        and null_meta.get("noun_id_excluded", False)
    )
    zero_all4 = summary["all_four"]["hits"] == 0
    zero_both = summary["both_endpoints_correct"]["hits"] == 0
    return {
        "passed": bool(runtime_eq and stored_eq and prov_ok and zero_all4 and zero_both),
        "opposing_logits_equal": runtime_eq,
        "stored_opposing_equal": stored_eq,
        "provenance_verified": prov_ok,
        "all_four": summary["all_four"],
        "both_endpoints_correct": summary["both_endpoints_correct"],
        "category": summary["category"],
        "copy": summary["copy"],
    }


def check_wrong_q(
    panel,
    orig_data,
    wq_data,
    wq_meta,
    interval,
    *,
    allow_chain_invalid=False,
    expected_chain_invalid=None,
):
    """Verify WRONG-Q raw reordered logits vs original[opponent_row] BEFORE masking + strict reversal (<5%)."""
    old_summary, _ = summarize_h2_arm(
        panel,
        wq_data,
        interval,
        gold_key="gold",
        allow_chain_invalid=allow_chain_invalid,
        expected_chain_invalid=expected_chain_invalid,
    )
    rows = panel["h2_rows"]
    opp = np.asarray([r["opponent_row"] for r in rows], dtype=np.int64)
    stored_reorder_eq = bool(
        np.array_equal(wq_data["top"], orig_data["top"][opp])
        and np.array_equal(wq_data["top_logit"], orig_data["top_logit"][opp])
        and np.array_equal(wq_data["lse"], orig_data["lse"][opp])
        and np.array_equal(wq_data["copy_logits"], orig_data["copy_logits"][opp[0::2] // 2])
        and np.array_equal(wq_data["category_logits"], orig_data["category_logits"][opp[1::2] // 2])
    )
    runtime_reorder_eq = bool(wq_meta.get("reordered_logits_equal", False))

    orig_hits = orig_data["top"] == orig_data["gold"]
    new_gold_hits = wq_data["top"] == orig_data["gold"][opp]
    if allow_chain_invalid:
        orig_hits = orig_hits & (~orig_data["chain_invalid"])
        new_gold_hits = new_gold_hits & (~wq_data["chain_invalid"])
    hits_reorder_eq = bool(np.array_equal(new_gold_hits, orig_hits[opp]))
    orig_all4 = int(orig_hits.reshape(N_QUARTETS, 4).all(axis=1).sum())
    new_all4 = int(new_gold_hits.reshape(N_QUARTETS, 4).all(axis=1).sum())
    reorder_ok = bool(runtime_reorder_eq and stored_reorder_eq and hits_reorder_eq and new_all4 == orig_all4)
    reversal_ok = bool(_rate(old_summary["all_four"]) < PASS_LIMITS["wrong_q_old_gold_max"])

    return {
        "reorder_identity_passed": reorder_ok,
        "reordered_logits_equal": runtime_reorder_eq,
        "stored_reorder_equal": stored_reorder_eq,
        "new_gold_all_four_hits": new_all4,
        "orig_all_four_hits": orig_all4,
        "reversal_passed": reversal_ok,
        "old_gold_all_four": old_summary["all_four"],
        "old_gold_category": old_summary["category"],
        "old_gold_copy": old_summary["copy"],
        "old_gold_both_endpoints": old_summary["both_endpoints_correct"],
    }


def evaluate_transplant_arm(arm_summary, arm_rates, ref_rates, wq_res, perm_summary, interval):
    """Evaluate all 6 registered pass criteria for a transplant arm (with paired per-bank noninferiority)."""
    diff_bank = arm_rates["all_four"] - ref_rates["all_four"]
    ni_lb = interval(diff_bank)
    ni_mean = float(diff_bank.mean())
    checks = {
        "category": {
            "rate": _rate(arm_summary["category"]),
            "lb": arm_summary["category"]["lb"],
            "minimum": PASS_LIMITS["category"],
            "passed": bool(arm_summary["category"]["lb"] >= PASS_LIMITS["category"]),
        },
        "copy": {
            "rate": _rate(arm_summary["copy"]),
            "lb": arm_summary["copy"]["lb"],
            "minimum": PASS_LIMITS["copy"],
            "passed": bool(arm_summary["copy"]["lb"] >= PASS_LIMITS["copy"]),
        },
        "all_four": {
            "rate": _rate(arm_summary["all_four"]),
            "lb": arm_summary["all_four"]["lb"],
            "minimum": PASS_LIMITS["all_four"],
            "passed": bool(arm_summary["all_four"]["lb"] >= PASS_LIMITS["all_four"]),
        },
        "noninferiority": {
            "paired_mean_diff": ni_mean,
            "lb": ni_lb,
            "minimum": PASS_LIMITS["noninferiority"],
            "passed": bool(ni_lb > PASS_LIMITS["noninferiority"]),
        },
        "wrong_q_reversal": {
            "old_gold_rate": _rate(wq_res["old_gold_all_four"]),
            "maximum": PASS_LIMITS["wrong_q_old_gold_max"],
            "reorder_identity_passed": wq_res["reorder_identity_passed"],
            "passed": bool(wq_res["reorder_identity_passed"] and wq_res["reversal_passed"]),
        },
        "perm_h1": {
            "rate": _rate(perm_summary["all_four"]),
            "lb": perm_summary["all_four"]["lb"],
            "minimum": PASS_LIMITS["perm_h1_all_four"],
            "passed": bool(perm_summary["all_four"]["lb"] >= PASS_LIMITS["perm_h1_all_four"]),
        },
    }
    failed = [k for k, v in checks.items() if not v["passed"]]
    return {
        "passed": len(failed) == 0,
        "failed_criteria": failed,
        "checks": checks,
        "arm": arm_summary,
        "wrong_q": wq_res,
        "perm_h1": perm_summary,
    }


def decide(stage1_checks, latent_eval, text_eval):
    """Strict 4-way ordered verdict: inconclusive -> PASS_LATENT -> TEXT_ONLY_EXIT2_TRIGGER -> FAIL_BOTH_CARRIERS.

    PASS_LATENT stands even if KV-TRANSPLANT-TEXT misses; descriptive TEXT-COLON cannot alter verdict (#4896/#4900).
    """
    failed_s1 = [k for k, v in stage1_checks.items() if not v.get("passed", False)]
    if failed_s1:
        return {
            "interpretation": "inconclusive",
            "failed_stage1": failed_s1,
            "exit2_trigger_fired": False,
            "decision": "stop_for_review",
        }
    if latent_eval["passed"]:
        return {
            "interpretation": "PASS_LATENT",
            "failed_stage1": [],
            "exit2_trigger_fired": False,
            "decision": "stop_for_review",
        }
    if text_eval["passed"]:
        return {
            "interpretation": "TEXT_ONLY_EXIT2_TRIGGER",
            "failed_stage1": [],
            "exit2_trigger_fired": True,
            "decision": "stop_for_review",
        }
    return {
        "interpretation": "FAIL_BOTH_CARRIERS",
        "failed_stage1": [],
        "exit2_trigger_fired": False,
        "decision": "stop_for_review",
    }


def recount_full(panel, data, meta, replay_checks, h1_self_patch, prefix_checks, index30):
    """Full reload-from-disk recount enforcing every #4864/#4898/#4900 invariant."""
    interval = intervals(index30)

    # 1. TEXT-H1 & PERM-TEXT-H1 (120 rows each).
    check_h1_scores(panel["h1_rows"], data["TEXT-H1"], panel["candidates"]["copy"], gold_key="gold")
    check_h1_scores(
        panel["h1_rows"], data["PERM-TEXT-H1"], panel["candidates"]["copy"], gold_key="perm_gold"
    )
    h1_hits = data["TEXT-H1"]["top"] == data["TEXT-H1"]["gold"]
    perm_h1_hits = data["PERM-TEXT-H1"]["top"] == data["PERM-TEXT-H1"]["gold"]

    h1_bank = np.zeros(N_BANKS, dtype=np.float64)
    perm_h1_bank = np.zeros(N_BANKS, dtype=np.float64)
    for b_id in range(N_BANKS):
        idx_b = [i for i, r in enumerate(panel["h1_rows"]) if r["bank_id"] == b_id]
        require(len(idx_b) == 4, f"bank {b_id} h1 count drift")
        h1_bank[b_id] = float(h1_hits[idx_b].mean())
        perm_h1_bank[b_id] = float(perm_h1_hits[idx_b].mean())
    h1_lb = interval(h1_bank)
    text_h1_summary = {
        "copy": {**counts(h1_hits), "lb": h1_lb, "minimum": H1_FLOOR},
        "passed": bool(h1_lb >= H1_FLOOR),
        "per_bank": h1_bank.tolist(),
    }
    perm_text_h1_summary = {
        "copy": {**counts(perm_h1_hits), "lb": interval(perm_h1_bank)},
        "per_bank": perm_h1_bank.tolist(),
    }

    # Exact #4900 pt 4 chain_invalid join masks!
    h1_miss_by_id = {r["h1_id"]: (not bool(h1_hits[i])) for i, r in enumerate(panel["h1_rows"])}
    perm_miss_by_id = {
        r["h1_id"]: (not bool(perm_h1_hits[i])) for i, r in enumerate(panel["h1_rows"])
    }
    exp_mask_h1 = np.asarray([h1_miss_by_id[r["h1_id"]] for r in panel["h2_rows"]], dtype=bool)
    exp_mask_opp = np.asarray([h1_miss_by_id[r["opp_h1_id"]] for r in panel["h2_rows"]], dtype=bool)
    exp_mask_perm = np.asarray([perm_miss_by_id[r["h1_id"]] for r in panel["h2_rows"]], dtype=bool)

    # 2. Positive controls (KV-SELF-NATIVE, KV-SELF-OFFSET-21, KV-SELF-OFFSET-22).
    s_nat, _ = summarize_h2_arm(
        panel, data["KV-SELF-NATIVE"], interval, allow_chain_invalid=True, expected_chain_invalid=exp_mask_h1
    )
    s_off21, r_off21 = summarize_h2_arm(
        panel, data["KV-SELF-OFFSET-21"], interval, allow_chain_invalid=True, expected_chain_invalid=exp_mask_h1
    )
    s_off22, r_off22 = summarize_h2_arm(
        panel, data["KV-SELF-OFFSET-22"], interval, allow_chain_invalid=True, expected_chain_invalid=exp_mask_h1
    )
    pos_nat = check_positive_control(s_nat)
    pos_21 = check_positive_control(s_off21)
    pos_22 = check_positive_control(s_off22)

    # 3. Identical-carrier 0/240 nulls (all 3 strictly unmasked!).
    null_lat = check_null_arm(panel, data["KV-NULL-LATENT"], meta["KV-NULL-LATENT"], interval)
    null_tcol = check_null_arm(
        panel, data["KV-NULL-TEXT-COLON"], meta["KV-NULL-TEXT-COLON"], interval
    )
    null_txt = check_null_arm(panel, data["KV-NULL-TEXT"], meta["KV-NULL-TEXT"], interval)

    # 4. Primary KV-TRANSPLANT-LATENT (unmasked) + WRONG-Q-LATENT + PERM-H1-LATENT.
    s_lat, r_lat = summarize_h2_arm(
        panel, data["KV-TRANSPLANT-LATENT"], interval, allow_chain_invalid=False
    )
    wq_lat = check_wrong_q(
        panel,
        data["KV-TRANSPLANT-LATENT"],
        data["WRONG-Q-LATENT"],
        meta["WRONG-Q-LATENT"],
        interval,
        allow_chain_invalid=False,
    )
    perm_lat, _ = summarize_h2_arm(
        panel,
        data["PERM-H1-LATENT"],
        interval,
        gold_key="perm_gold",
        pos_key="perm_position",
        allow_chain_invalid=False,
    )
    eval_lat = evaluate_transplant_arm(s_lat, r_lat, r_off21, wq_lat, perm_lat, interval)

    # 5. Descriptive KV-TRANSPLANT-TEXT-COLON (unmasked, cannot rescue primary!).
    s_tcol, r_tcol = summarize_h2_arm(
        panel, data["KV-TRANSPLANT-TEXT-COLON"], interval, allow_chain_invalid=False
    )
    wq_tcol = check_wrong_q(
        panel,
        data["KV-TRANSPLANT-TEXT-COLON"],
        data["WRONG-Q-TEXT-COLON"],
        meta["WRONG-Q-TEXT-COLON"],
        interval,
        allow_chain_invalid=False,
    )
    perm_tcol, _ = summarize_h2_arm(
        panel,
        data["PERM-H1-TEXT-COLON"],
        interval,
        gold_key="perm_gold",
        pos_key="perm_position",
        allow_chain_invalid=False,
    )
    eval_tcol = evaluate_transplant_arm(s_tcol, r_tcol, r_off21, wq_tcol, perm_tcol, interval)

    # 6. Token-backed diagnostic KV-TRANSPLANT-TEXT (masked by h1_id / opp_h1_id / perm_h1_id!).
    s_txt, r_txt = summarize_h2_arm(
        panel,
        data["KV-TRANSPLANT-TEXT"],
        interval,
        allow_chain_invalid=True,
        expected_chain_invalid=exp_mask_h1,
    )
    wq_txt = check_wrong_q(
        panel,
        data["KV-TRANSPLANT-TEXT"],
        data["WRONG-Q-TEXT"],
        meta["WRONG-Q-TEXT"],
        interval,
        allow_chain_invalid=True,
        expected_chain_invalid=exp_mask_opp,
    )
    perm_txt, _ = summarize_h2_arm(
        panel,
        data["PERM-H1-TEXT"],
        interval,
        gold_key="perm_gold",
        pos_key="perm_position",
        allow_chain_invalid=True,
        expected_chain_invalid=exp_mask_perm,
    )
    eval_txt = evaluate_transplant_arm(s_txt, r_txt, r_off22, wq_txt, perm_txt, interval)

    # 7. Stage-1 integrity & control gate aggregation.
    transplant_arms = [
        "KV-TRANSPLANT-LATENT",
        "KV-TRANSPLANT-TEXT-COLON",
        "KV-TRANSPLANT-TEXT",
        "KV-NULL-LATENT",
        "KV-NULL-TEXT-COLON",
        "KV-NULL-TEXT",
        "WRONG-Q-LATENT",
        "WRONG-Q-TEXT-COLON",
        "WRONG-Q-TEXT",
        "PERM-H1-LATENT",
        "PERM-H1-TEXT-COLON",
        "PERM-H1-TEXT",
    ]
    prov_ok = all(
        meta.get(a, {}).get("provenance_verified") is True
        and meta.get(a, {}).get("slot_hash_verified") is True
        and meta.get(a, {}).get("noun_id_excluded") is True
        for a in transplant_arms
    )
    replay_ok = all(replay_checks.get(k, {}).get("passed") is True for k in ("offset_0", "offset_21", "offset_22"))
    prefix_ok = bool(prefix_checks.get("passed", False))
    h1_sp_ok = bool(h1_self_patch.get("passed", False))

    stage1_checks = {
        "replay_offset_0": replay_checks["offset_0"],
        "replay_offset_21": replay_checks["offset_21"],
        "replay_offset_22": replay_checks["offset_22"],
        "replay_all": {"passed": replay_ok},
        "h1_self_patch": h1_self_patch,
        "prefix45_only_slot44_varies": prefix_checks,
        "noncarrier_and_slot_provenance": {"passed": prov_ok, "arms_checked": transplant_arms},
        "text_h1": {"passed": text_h1_summary["passed"], "lb": text_h1_summary["copy"]["lb"]},
        "kv_self_native": {"passed": pos_nat["passed"]},
        "kv_self_offset_21": {"passed": pos_21["passed"]},
        "kv_self_offset_22": {"passed": pos_22["passed"]},
        "kv_null_latent": null_lat,
        "kv_null_text_colon": null_tcol,
        "kv_null_text": null_txt,
        "wrong_q_reorder_latent": {"passed": wq_lat["reorder_identity_passed"]},
        "wrong_q_reorder_text_colon": {"passed": wq_tcol["reorder_identity_passed"]},
        "wrong_q_reorder_text": {"passed": wq_txt["reorder_identity_passed"]},
    }
    require(h1_sp_ok == stage1_checks["h1_self_patch"]["passed"], "h1 self patch drift")
    verdict = decide(stage1_checks, eval_lat, eval_txt)
    return {
        **verdict,
        "effective_n": N_BANKS,
        "stage1_checks": stage1_checks,
        "text_h1": text_h1_summary,
        "perm_text_h1": perm_text_h1_summary,
        "positive_controls": {
            "KV-SELF-NATIVE": pos_nat,
            "KV-SELF-OFFSET-21": pos_21,
            "KV-SELF-OFFSET-22": pos_22,
        },
        "primary_latent": eval_lat,
        "diagnostic_text_colon": eval_tcol,
        "diagnostic_text": eval_txt,
        "null_controls": {
            "KV-NULL-LATENT": null_lat,
            "KV-NULL-TEXT-COLON": null_tcol,
            "KV-NULL-TEXT": null_txt,
        },
    }
