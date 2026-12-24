"""Whole-bank bootstrap (n=30), verbatim tfb1 floors/integrity, ridge/distillation metadata, and 5-way verdict."""

import math

import numpy as np

from ..bench import require
from ..stage2_slot_patch.metrics import counts
from ..stage2_trained_foldback.metrics import (
    CHAIN_LIMITS,
    GOLD_H2_LIMITS,
    H1_FLOOR,
    ORACLE_FLOOR,
    PARTIAL_LIMITS,
    PASS_LIMITS,
    VAL_COPY_FLOOR,
    VAL_WRONG_Q_MAX,
    _rate,
    check_chain_screen,
    check_gold_h2_screen,
    check_h2_scores,
    check_null_h1,
    check_single_task_scores,
    check_val_recount,
    check_wrong_q,
    decide_full,
    decide_val_only,
    draws,
    intervals,
    summarize_h2_arm,
)
from .protocol import N_BANKS, RIDGE_LAMBDAS

__all__ = [
    "CHAIN_LIMITS",
    "GOLD_H2_LIMITS",
    "H1_FLOOR",
    "ORACLE_FLOOR",
    "PARTIAL_LIMITS",
    "PASS_LIMITS",
    "VAL_COPY_FLOOR",
    "VAL_WRONG_Q_MAX",
    "category_supervision_mode",
    "check_chain_screen",
    "check_gold_h2_screen",
    "check_h2_scores",
    "check_null_h1",
    "check_ridge_init",
    "check_single_task_scores",
    "check_val_recount",
    "check_wrong_q",
    "decide_full",
    "decide_val_only",
    "draws",
    "intervals",
    "recount_full",
    "recount_pre_train_inconclusive",
    "recount_val_only",
    "summarize_h2_arm",
]


def category_supervision_mode(selected_epoch):
    """Distinguish Epoch-0 ridge-only winner from semantically distilled Epochs 1..12 (#5032/#5034)."""
    require(isinstance(selected_epoch, int) and selected_epoch >= 0, f"invalid selected_epoch: {selected_epoch!r}")
    if selected_epoch == 0:
        return "ridge_only_no_distillation"
    return "indirect_semantic_distillation"


def check_ridge_init(ridge_init):
    """Verify all six pre-registered ridge lambda scores are recorded and finite in pre-eval seals."""
    if not isinstance(ridge_init, dict):
        return {"passed": False, "reason": "missing ridge_init dict"}
    cands = ridge_init.get("candidates")
    if not isinstance(cands, list) or len(cands) != len(RIDGE_LAMBDAS):
        return {"passed": False, "reason": "expected 6 ridge lambda scores"}
    seen = [float(c["lambda"]) for c in cands if isinstance(c, dict) and "lambda" in c]
    if seen != list(RIDGE_LAMBDAS):
        return {"passed": False, "reason": "ridge lambda grid drift"}
    best_lam = None
    best_ce = float("inf")
    for c in cands:
        ce = c.get("val_copy_ce")
        if not isinstance(ce, (int, float)) or isinstance(ce, bool) or not math.isfinite(float(ce)):
            return {"passed": False, "reason": "nonfinite ridge val_copy_ce"}
        ce_f = float(ce)
        lam_f = float(c["lambda"])
        if ce_f < best_ce or (ce_f == best_ce and (best_lam is None or lam_f > best_lam)):
            best_ce = ce_f
            best_lam = lam_f
    sel_ok = float(ridge_init.get("selected_lambda", -1.0)) == best_lam
    return {
        "passed": bool(sel_ok),
        "selected_lambda": ridge_init.get("selected_lambda"),
        "expected_lambda": best_lam,
        "best_val_copy_ce": best_ce,
        "count": len(cands),
    }


def _common_metadata(panel, val_report, diag_decision):
    sel_ep = int(val_report["selected_epoch"])
    mode = category_supervision_mode(sel_ep)
    return {
        "scope": "one_primary_bundle_level_verdict_no_component_attribution",
        "category_supervision_mode": mode,
        "distillation_applied": bool(sel_ep >= 1),
        "p_branch": panel["p_branch"],
        "val_receiver_changed_from_tfb1": bool(panel["val_receiver_changed_from_tfb1"]),
        "diagnostic": diag_decision,
    }


def recount_pre_train_inconclusive(panel, h1_sp, h2_sp, h2_sem_sp, diag_decision):
    """Emit sealed inconclusive record when pre-training non-eval self-patch integrity fails."""
    integrity = {
        "h1_self_patch": h1_sp,
        "h2_self_patch": h2_sp,
        "h2_sem_self_patch": h2_sem_sp,
    }
    failed = [k for k, v in integrity.items() if not v.get("passed", False)]
    require(len(failed) > 0, "recount_pre_train_inconclusive called with all self-patch checks passing")
    return {
        "interpretation": "inconclusive",
        "failed_integrity": failed,
        "decision": "stop_for_review",
        "scope": "one_primary_bundle_level_verdict_no_component_attribution",
        "category_supervision_mode": None,
        "distillation_applied": False,
        "p_branch": panel["p_branch"],
        "val_receiver_changed_from_tfb1": bool(panel["val_receiver_changed_from_tfb1"]),
        "diagnostic": diag_decision,
        "eval_executed": False,
        "integrity_checks": integrity,
    }


def recount_val_only(
    panel,
    val_copy,
    val_copy_meta,
    val_wq,
    val_wq_meta,
    h1_sp,
    h2_sp,
    h2_sem_sp,
    ridge_init,
    val_report,
    diag_decision,
):
    val_res = check_val_recount(panel, val_copy, val_copy_meta, val_wq, val_wq_meta)
    ridge_chk = check_ridge_init(ridge_init)
    integrity = {
        "h1_self_patch": h1_sp,
        "h2_self_patch": h2_sp,
        "h2_sem_self_patch": h2_sem_sp,
        "ridge_init": ridge_chk,
        "adapter_reload_verified": {"passed": bool(val_report.get("reload_verified", False))},
        "val_wrong_q_reorder": {"passed": val_res["wrong_q"]["reorder_identity_passed"]},
    }
    verdict = decide_val_only(integrity, val_res)
    return {
        **verdict,
        **_common_metadata(panel, val_report, diag_decision),
        "eval_executed": False,
        "integrity_checks": integrity,
        "validation": {
            **val_res,
            "fit": val_report.get("fit", {}),
            "selected_epoch": val_report.get("selected_epoch"),
            "selected_lambda": val_report.get("selected_lambda"),
            "val_sem_kl": val_report.get("val_sem_kl"),
            "offline_logit_lens": val_report.get("offline_logit_lens", {}),
        },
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
    h2_sem_sp,
    ridge_init,
    val_report,
    diag_decision,
    index30,
):
    interval = intervals(index30)
    val_res = check_val_recount(panel, val_copy, val_copy_meta, val_wq, val_wq_meta)
    ridge_chk = check_ridge_init(ridge_init)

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

    s_fold, r_fold = summarize_h2_arm(panel, eval_data["TRAINED-FOLD-26-28"], interval, allow_chain_invalid=False)
    null_res = check_null_h1(panel, eval_data["NULL-H1"], eval_meta["NULL-H1"], interval)
    wq_res = check_wrong_q(panel, eval_data["TRAINED-FOLD-26-28"], eval_data["WRONG-Q"], eval_meta["WRONG-Q"], interval)
    s_perm, _ = summarize_h2_arm(
        panel, eval_data["PERM-H1"], interval, gold_key="perm_gold", pos_key="perm_position", allow_chain_invalid=False
    )

    ni_diff = r_fold["all_four"] - r_chain["all_four"]
    ni_lb = interval(ni_diff)
    pass_checks = {
        "category": {
            "rate": _rate(s_fold["category"]),
            "lb": s_fold["category"]["lb"],
            "minimum": PASS_LIMITS["category"],
            "passed": bool(s_fold["category"]["lb"] >= PASS_LIMITS["category"]),
        },
        "copy": {
            "rate": _rate(s_fold["copy"]),
            "lb": s_fold["copy"]["lb"],
            "minimum": PASS_LIMITS["copy"],
            "passed": bool(s_fold["copy"]["lb"] >= PASS_LIMITS["copy"]),
        },
        "all_four": {
            "rate": _rate(s_fold["all_four"]),
            "lb": s_fold["all_four"]["lb"],
            "minimum": PASS_LIMITS["all_four"],
            "passed": bool(s_fold["all_four"]["lb"] >= PASS_LIMITS["all_four"]),
        },
        "noninferiority": {
            "paired_mean_diff": float(ni_diff.mean()),
            "lb": ni_lb,
            "minimum": PASS_LIMITS["noninferiority"],
            "passed": bool(ni_lb > PASS_LIMITS["noninferiority"]),
        },
        "wrong_q_reversal": {
            "old_gold_rate": _rate(wq_res["old_gold_all_four"]),
            "maximum": PASS_LIMITS["wrong_q_old_gold_max"],
            "passed": bool(wq_res["reorder_identity_passed"] and wq_res["reversal_passed"]),
        },
        "perm_h1": {
            "rate": _rate(s_perm["all_four"]),
            "lb": s_perm["all_four"]["lb"],
            "minimum": PASS_LIMITS["perm_h1_all_four"],
            "passed": bool(s_perm["all_four"]["lb"] >= PASS_LIMITS["perm_h1_all_four"]),
        },
    }
    partial_checks = {
        "all_four": {
            "lb": s_fold["all_four"]["lb"],
            "minimum": PARTIAL_LIMITS["all_four"],
            "passed": bool(s_fold["all_four"]["lb"] >= PARTIAL_LIMITS["all_four"]),
        },
        "wrong_q_reversal": {
            "old_gold_rate": _rate(wq_res["old_gold_all_four"]),
            "maximum": PARTIAL_LIMITS["wrong_q_old_gold_max"],
            "passed": bool(wq_res["reorder_identity_passed"] and wq_res["reversal_passed"]),
        },
        "perm_h1": {
            "lb": s_perm["all_four"]["lb"],
            "minimum": PARTIAL_LIMITS["perm_h1_all_four"],
            "passed": bool(s_perm["all_four"]["lb"] >= PARTIAL_LIMITS["perm_h1_all_four"]),
        },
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

    reuse_ok = bool(eval_meta.get("TRAINED-FOLD-26-28", {}).get("reuse_verified", False))
    integrity = {
        "h1_self_patch": h1_sp,
        "h2_self_patch": h2_sp,
        "h2_sem_self_patch": h2_sem_sp,
        "ridge_init": ridge_chk,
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
        **_common_metadata(panel, val_report, diag_decision),
        "eval_executed": True,
        "effective_n": N_BANKS,
        "integrity_checks": integrity,
        "validation": {
            **val_res,
            "fit": val_report.get("fit", {}),
            "selected_epoch": val_report.get("selected_epoch"),
            "selected_lambda": val_report.get("selected_lambda"),
            "val_sem_kl": val_report.get("val_sem_kl"),
            "offline_logit_lens": val_report.get("offline_logit_lens", {}),
        },
        "stage1_references": {
            "TEXT-H1": text_h1_sum,
            "GOLD-H2": gold_screen,
            "N": s_neut,
            "TEXT-CHAIN": chain_screen,
            "ORACLE-U": {**s_oracle, "passed": oracle_ok},
        },
        "trained_fold_26_28": arm_eval,
        "null_h1": null_res,
    }
