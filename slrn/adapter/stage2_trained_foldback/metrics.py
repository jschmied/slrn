"""Whole-bank bootstrap (n=30), terminal val_miss recount, exact Step 4a eval recount, and 5-way verdict."""

import hashlib

import numpy as np

from ..bench import require
from ..stage2_slot_patch.metrics import counts
from .protocol import (
    BOOTSTRAP_DRAWS_SHA,
    BOOTSTRAP_SEED,
    N_BANKS,
    N_H2_ROWS,
    N_QUARTETS,
    TAIL,
)

H1_FLOOR = 0.90
VAL_COPY_FLOOR = 0.50
VAL_WRONG_Q_MAX = 0.10
GOLD_H2_LIMITS = {
    "category": 0.80,
    "copy": 0.80,
    "all_four": 0.50,
    "category_gain": 0.0,
    "copy_gain": 0.0,
}
CHAIN_LIMITS = {"category": 0.80, "copy": 0.80, "all_four": 0.70}
ORACLE_FLOOR = 0.70
PASS_LIMITS = {
    "category": 0.80,
    "copy": 0.80,
    "all_four": 0.70,
    "noninferiority": -0.15,
    "wrong_q_old_gold_max": 0.05,
    "perm_h1_all_four": 0.70,
}
PARTIAL_LIMITS = {
    "all_four": 0.40,
    "wrong_q_old_gold_max": 0.05,
    "perm_h1_all_four": 0.40,
}


def _rate(c):
    return float(c["hits"] / c["total"])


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


def check_single_task_scores(rows, a, candidates, *, gold_key="gold"):
    gold = np.asarray([r[gold_key] for r in rows], dtype=np.int64)
    require(
        np.array_equal(a["gold"], gold) and all(np.isfinite(v).all() for v in a.values()),
        f"single-task target or finite drift ({gold_key})",
    )
    ids = np.asarray(candidates, dtype=np.int64)
    z = a["candidate"]
    require(z.shape == (len(gold), len(ids)) and np.isin(gold, ids).all(), "single-task candidates")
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
        "single-task rival/tie drift",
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
        require(np.array_equal(val, a[key]), f"single-task recount drift {key}")


def check_h2_scores(
    panel,
    a,
    *,
    gold_key="gold",
    allow_chain_invalid=False,
    expected_chain_invalid=None,
):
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
                "chain_invalid mask mismatch against TEXT-H1 misses",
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


def check_val_recount(panel, val_copy, val_copy_meta, val_wq, val_wq_meta):
    """Recount chosen-checkpoint validation copy & within-bank derangement reversal strictly from disk."""
    rows = panel["val_contexts"]
    cands = panel["candidates"]["val_copy"]
    check_single_task_scores(rows, val_copy, cands, gold_key="gold")
    check_single_task_scores(rows, val_wq, cands, gold_key="gold")

    der = np.asarray([r["deranged_ctx_idx"] for r in rows], dtype=np.int64)
    stored_reorder_eq = bool(
        np.array_equal(val_wq["top"], val_copy["top"][der])
        and np.array_equal(val_wq["top_logit"], val_copy["top_logit"][der])
        and np.array_equal(val_wq["lse"], val_copy["lse"][der])
        and np.array_equal(val_wq["candidate"], val_copy["candidate"][der])
    )
    runtime_reorder_eq = bool(val_wq_meta.get("reordered_logits_equal", False))
    reorder_ok = bool(stored_reorder_eq and runtime_reorder_eq)

    copy_hits = val_copy["top"] == val_copy["gold"]
    wq_old_hits = val_wq["top"] == val_wq["gold"]
    copy_c = counts(copy_hits)
    wq_c = counts(wq_old_hits)
    mean_ce = float(np.mean(val_copy["nll"].astype(np.float64)))
    acc_ok = bool(_rate(copy_c) >= VAL_COPY_FLOOR)
    rev_ok = bool(_rate(wq_c) < VAL_WRONG_Q_MAX)
    return {
        "copy": {**copy_c, "rate": _rate(copy_c), "minimum": VAL_COPY_FLOOR, "passed": acc_ok},
        "mean_ce": mean_ce,
        "wrong_q": {
            "reorder_identity_passed": reorder_ok,
            "stored_reorder_equal": stored_reorder_eq,
            "reordered_logits_equal": runtime_reorder_eq,
            "old_gold": {**wq_c, "rate": _rate(wq_c), "maximum": VAL_WRONG_Q_MAX, "passed": rev_ok},
        },
        "gate_passed": bool(reorder_ok and acc_ok and rev_ok),
        "integrity_passed": bool(reorder_ok),
    }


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
        require(len(cp_idx) == 16 and len(ct_idx) == 16 and len(q_idx) == 8, f"bank {b_id} counts")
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
        "all_four": {**counts(quartets), "lb": interval(bank_all4)},
        "both_endpoints_correct": counts(both_endpoints),
        "per_bank": {
            "category": bank_cat.tolist(),
            "copy": bank_copy.tolist(),
            "all_four": bank_all4.tolist(),
        },
    }
    rates = {"category": bank_cat, "copy": bank_copy, "all_four": bank_all4}
    return summary, rates


def check_gold_h2_screen(s_gold, r_gold, r_neut, interval):
    """Exact Step 4a GOLD-H2 screen: category>=80%, copy>=80%, all_four>=50%, positive gains over N."""
    cat_gain_lb = interval(r_gold["category"] - r_neut["category"])
    copy_gain_lb = interval(r_gold["copy"] - r_neut["copy"])
    checks = {
        "category": {"lb": s_gold["category"]["lb"], "minimum": GOLD_H2_LIMITS["category"], "passed": bool(s_gold["category"]["lb"] >= GOLD_H2_LIMITS["category"])},
        "copy": {"lb": s_gold["copy"]["lb"], "minimum": GOLD_H2_LIMITS["copy"], "passed": bool(s_gold["copy"]["lb"] >= GOLD_H2_LIMITS["copy"])},
        "all_four": {"lb": s_gold["all_four"]["lb"], "minimum": GOLD_H2_LIMITS["all_four"], "passed": bool(s_gold["all_four"]["lb"] >= GOLD_H2_LIMITS["all_four"])},
        "category_gain": {"lb": cat_gain_lb, "minimum": GOLD_H2_LIMITS["category_gain"], "passed": bool(cat_gain_lb > GOLD_H2_LIMITS["category_gain"])},
        "copy_gain": {"lb": copy_gain_lb, "minimum": GOLD_H2_LIMITS["copy_gain"], "passed": bool(copy_gain_lb > GOLD_H2_LIMITS["copy_gain"])},
    }
    return {**s_gold, "checks": checks, "passed": all(v["passed"] for v in checks.values())}


def check_chain_screen(s_chain):
    checks = {
        k: {"lb": s_chain[k]["lb"], "minimum": floor, "passed": bool(s_chain[k]["lb"] >= floor)}
        for k, floor in CHAIN_LIMITS.items()
    }
    return {**s_chain, "checks": checks, "passed": all(v["passed"] for v in checks.values())}


def check_null_h1(panel, null_data, null_meta, interval):
    summary, _ = summarize_h2_arm(panel, null_data, interval, allow_chain_invalid=False)
    opp = np.asarray([r["opponent_row"] for r in panel["h2_rows"]], dtype=np.int64)
    stored_eq = bool(
        np.array_equal(null_data["top"], null_data["top"][opp])
        and np.array_equal(null_data["top_logit"], null_data["top_logit"][opp])
        and np.array_equal(null_data["lse"], null_data["lse"][opp])
        and np.array_equal(null_data["copy_logits"], null_data["copy_logits"][opp[0::2] // 2])
        and np.array_equal(null_data["category_logits"], null_data["category_logits"][opp[1::2] // 2])
    )
    runtime_eq = bool(null_meta.get("opposing_logits_equal", False))
    zero_all4 = summary["all_four"]["hits"] == 0
    zero_both = summary["both_endpoints_correct"]["hits"] == 0
    return {
        "passed": bool(runtime_eq and stored_eq and zero_all4 and zero_both),
        "opposing_logits_equal": runtime_eq,
        "stored_opposing_equal": stored_eq,
        "all_four": summary["all_four"],
        "both_endpoints_correct": summary["both_endpoints_correct"],
        "category": summary["category"],
        "copy": summary["copy"],
    }


def check_wrong_q(panel, orig_data, wq_data, wq_meta, interval):
    old_summary, _ = summarize_h2_arm(panel, wq_data, interval, gold_key="gold", allow_chain_invalid=False)
    opp = np.asarray([r["opponent_row"] for r in panel["h2_rows"]], dtype=np.int64)
    stored_eq = bool(
        np.array_equal(wq_data["top"], orig_data["top"][opp])
        and np.array_equal(wq_data["top_logit"], orig_data["top_logit"][opp])
        and np.array_equal(wq_data["lse"], orig_data["lse"][opp])
        and np.array_equal(wq_data["copy_logits"], orig_data["copy_logits"][opp[0::2] // 2])
        and np.array_equal(wq_data["category_logits"], orig_data["category_logits"][opp[1::2] // 2])
    )
    runtime_eq = bool(wq_meta.get("reordered_logits_equal", False))
    orig_hits = orig_data["top"] == orig_data["gold"]
    new_hits = wq_data["top"] == orig_data["gold"][opp]
    hits_eq = bool(np.array_equal(new_hits, orig_hits[opp]))
    orig_all4 = int(orig_hits.reshape(N_QUARTETS, 4).all(axis=1).sum())
    new_all4 = int(new_hits.reshape(N_QUARTETS, 4).all(axis=1).sum())
    reorder_ok = bool(runtime_eq and stored_eq and hits_eq and new_all4 == orig_all4)
    reversal_ok = bool(_rate(old_summary["all_four"]) < PASS_LIMITS["wrong_q_old_gold_max"])
    return {
        "reorder_identity_passed": reorder_ok,
        "reordered_logits_equal": runtime_eq,
        "stored_reorder_equal": stored_eq,
        "new_gold_all_four_hits": new_all4,
        "orig_all_four_hits": orig_all4,
        "reversal_passed": reversal_ok,
        "old_gold_all_four": old_summary["all_four"],
        "old_gold_category": old_summary["category"],
        "old_gold_copy": old_summary["copy"],
        "old_gold_both_endpoints": old_summary["both_endpoints_correct"],
    }


def decide_val_only(integrity_checks, val_res):
    failed_int = [k for k, v in integrity_checks.items() if not v.get("passed", False)]
    if failed_int or not val_res["integrity_passed"]:
        return {"interpretation": "inconclusive", "failed_integrity": failed_int, "decision": "stop_for_review"}
    require(not val_res["gate_passed"], "decide_val_only called when validation gate passed")
    return {"interpretation": "val_miss", "failed_integrity": [], "decision": "stop_for_review"}


def decide_full(integrity_checks, val_res, arm_eval):
    """Strict 5-way ordered verdict: inconclusive -> val_miss -> PASS -> PARTIAL -> FAIL."""
    failed_int = [k for k, v in integrity_checks.items() if not v.get("passed", False)]
    if failed_int or not val_res["integrity_passed"]:
        return {"interpretation": "inconclusive", "failed_integrity": failed_int, "decision": "stop_for_review"}
    if not val_res["gate_passed"]:
        return {"interpretation": "val_miss", "failed_integrity": [], "decision": "stop_for_review"}
    if arm_eval["pass_all"]:
        return {"interpretation": "PASS", "failed_integrity": [], "decision": "stop_for_review"}
    if arm_eval["partial_all"]:
        return {"interpretation": "PARTIAL", "failed_integrity": [], "decision": "stop_for_review"}
    return {"interpretation": "FAIL", "failed_integrity": [], "decision": "stop_for_review"}


def recount_val_only(panel, val_copy, val_copy_meta, val_wq, val_wq_meta, h1_sp, h2_sp, val_report):
    val_res = check_val_recount(panel, val_copy, val_copy_meta, val_wq, val_wq_meta)
    integrity = {
        "h1_self_patch": h1_sp,
        "h2_self_patch": h2_sp,
        "adapter_reload_verified": {"passed": bool(val_report.get("reload_verified", False))},
        "val_wrong_q_reorder": {"passed": val_res["wrong_q"]["reorder_identity_passed"]},
    }
    verdict = decide_val_only(integrity, val_res)
    return {
        **verdict,
        "eval_executed": False,
        "integrity_checks": integrity,
        "validation": {**val_res, "fit": val_report.get("fit", {}), "selected_epoch": val_report.get("selected_epoch")},
    }


def recount_full(
    panel,
    val_copy,
    val_copy_meta,
    val_wq,
    val_wq_meta,
    eval_data,
    eval_meta,
    h1_sp,
    h2_sp,
    val_report,
    index30,
):
    interval = intervals(index30)
    val_res = check_val_recount(panel, val_copy, val_copy_meta, val_wq, val_wq_meta)

    check_single_task_scores(panel["h1_rows"], eval_data["TEXT-H1"], panel["candidates"]["copy"], gold_key="gold")
    h1_hits = eval_data["TEXT-H1"]["top"] == eval_data["TEXT-H1"]["gold"]
    h1_bank = np.zeros(N_BANKS, dtype=np.float64)
    for b_id in range(N_BANKS):
        idx_b = [i for i, r in enumerate(panel["h1_rows"]) if r["bank_id"] == b_id]
        require(len(idx_b) == 4, f"bank {b_id} h1 count")
        h1_bank[b_id] = float(h1_hits[idx_b].mean())
    h1_lb = interval(h1_bank)
    text_h1_sum = {"copy": {**counts(h1_hits), "lb": h1_lb, "minimum": H1_FLOOR}, "passed": bool(h1_lb >= H1_FLOOR)}

    h1_miss_by_id = {r["h1_id"]: (not bool(h1_hits[i])) for i, r in enumerate(panel["h1_rows"])}
    exp_chain_mask = np.asarray([h1_miss_by_id[r["h1_id"]] for r in panel["h2_rows"]], dtype=bool)

    s_gold, r_gold = summarize_h2_arm(panel, eval_data["GOLD-H2"], interval, allow_chain_invalid=False)
    s_neut, r_neut = summarize_h2_arm(panel, eval_data["N"], interval, allow_chain_invalid=False)
    gold_screen = check_gold_h2_screen(s_gold, r_gold, r_neut, interval)

    s_chain, r_chain = summarize_h2_arm(
        panel, eval_data["TEXT-CHAIN"], interval, allow_chain_invalid=True, expected_chain_invalid=exp_chain_mask
    )
    chain_screen = check_chain_screen(s_chain)

    s_oracle, _ = summarize_h2_arm(panel, eval_data["ORACLE-U"], interval, allow_chain_invalid=False)
    oracle_ok = bool(s_oracle["all_four"]["lb"] >= ORACLE_FLOOR)

    s_fold, r_fold = summarize_h2_arm(panel, eval_data["TRAINED-FOLD-28"], interval, allow_chain_invalid=False)
    null_res = check_null_h1(panel, eval_data["NULL-H1"], eval_meta["NULL-H1"], interval)
    wq_res = check_wrong_q(panel, eval_data["TRAINED-FOLD-28"], eval_data["WRONG-Q"], eval_meta["WRONG-Q"], interval)
    s_perm, _ = summarize_h2_arm(
        panel, eval_data["PERM-H1"], interval, gold_key="perm_gold", pos_key="perm_position", allow_chain_invalid=False
    )

    ni_diff = r_fold["all_four"] - r_chain["all_four"]
    ni_lb = interval(ni_diff)
    pass_checks = {
        "category": {"rate": _rate(s_fold["category"]), "lb": s_fold["category"]["lb"], "minimum": PASS_LIMITS["category"], "passed": bool(s_fold["category"]["lb"] >= PASS_LIMITS["category"])},
        "copy": {"rate": _rate(s_fold["copy"]), "lb": s_fold["copy"]["lb"], "minimum": PASS_LIMITS["copy"], "passed": bool(s_fold["copy"]["lb"] >= PASS_LIMITS["copy"])},
        "all_four": {"rate": _rate(s_fold["all_four"]), "lb": s_fold["all_four"]["lb"], "minimum": PASS_LIMITS["all_four"], "passed": bool(s_fold["all_four"]["lb"] >= PASS_LIMITS["all_four"])},
        "noninferiority": {"paired_mean_diff": float(ni_diff.mean()), "lb": ni_lb, "minimum": PASS_LIMITS["noninferiority"], "passed": bool(ni_lb > PASS_LIMITS["noninferiority"])},
        "wrong_q_reversal": {"old_gold_rate": _rate(wq_res["old_gold_all_four"]), "maximum": PASS_LIMITS["wrong_q_old_gold_max"], "passed": bool(wq_res["reorder_identity_passed"] and wq_res["reversal_passed"])},
        "perm_h1": {"rate": _rate(s_perm["all_four"]), "lb": s_perm["all_four"]["lb"], "minimum": PASS_LIMITS["perm_h1_all_four"], "passed": bool(s_perm["all_four"]["lb"] >= PASS_LIMITS["perm_h1_all_four"])},
    }
    partial_checks = {
        "all_four": {"lb": s_fold["all_four"]["lb"], "minimum": PARTIAL_LIMITS["all_four"], "passed": bool(s_fold["all_four"]["lb"] >= PARTIAL_LIMITS["all_four"])},
        "wrong_q_reversal": {"old_gold_rate": _rate(wq_res["old_gold_all_four"]), "maximum": PARTIAL_LIMITS["wrong_q_old_gold_max"], "passed": bool(wq_res["reorder_identity_passed"] and wq_res["reversal_passed"])},
        "perm_h1": {"lb": s_perm["all_four"]["lb"], "minimum": PARTIAL_LIMITS["perm_h1_all_four"], "passed": bool(s_perm["all_four"]["lb"] >= PARTIAL_LIMITS["perm_h1_all_four"])},
    }
    arm_eval = {
        "pass_all": all(v["passed"] for v in pass_checks.values()),
        "partial_all": all(v["passed"] for v in partial_checks.values()),
        "pass_checks": pass_checks,
        "partial_checks": partial_checks,
        "arm": s_fold,
        "wrong_q": wq_res,
        "perm_h1": s_perm,
    }

    reuse_ok = bool(eval_meta.get("TRAINED-FOLD-28", {}).get("reuse_verified", False))
    integrity = {
        "h1_self_patch": h1_sp,
        "h2_self_patch": h2_sp,
        "adapter_reload_verified": {"passed": bool(val_report.get("reload_verified", False))},
        "val_wrong_q_reorder": {"passed": val_res["wrong_q"]["reorder_identity_passed"]},
        "text_h1": {"passed": text_h1_sum["passed"], "lb": text_h1_sum["copy"]["lb"]},
        "gold_h2": {"passed": gold_screen["passed"]},
        "text_chain": {"passed": chain_screen["passed"]},
        "oracle_u": {"passed": oracle_ok, "lb": s_oracle["all_four"]["lb"]},
        "null_h1": null_res,
        "wrong_q_reorder": {"passed": wq_res["reorder_identity_passed"]},
        "reuse_8_rows_verified": {"passed": reuse_ok},
    }
    verdict = decide_full(integrity, val_res, arm_eval)
    return {
        **verdict,
        "eval_executed": True,
        "effective_n": N_BANKS,
        "integrity_checks": integrity,
        "validation": {**val_res, "fit": val_report.get("fit", {}), "selected_epoch": val_report.get("selected_epoch")},
        "stage1_references": {
            "TEXT-H1": text_h1_sum,
            "GOLD-H2": gold_screen,
            "N": s_neut,
            "TEXT-CHAIN": chain_screen,
            "ORACLE-U": {**s_oracle, "passed": oracle_ok},
        },
        "trained_fold_28": arm_eval,
        "null_h1": null_res,
    }
