"""Whole-bank bootstrap, Stage 1 text/chain screen, WRONG-Q reorder check, PERM-H1, and ordered verdict."""

import numpy as np

from ..bench import require
from ..stage2_slot_patch.metrics import counts
from .protocol import BOOTSTRAP_SEED, N_BANKS, PRIMARY_ARMS, STEP2_RES_RECON_SHA, TAIL

SCREEN_H1_FLOOR = 0.90
SCREEN_H2_LIMITS = {
    "category": 0.80,
    "copy": 0.80,
    "all_four": 0.50,
    "category_gain": 0.0,
    "copy_gain": 0.0,
}
SCREEN_CHAIN_LIMITS = {"category": 0.80, "copy": 0.80, "all_four": 0.70}
ORACLE_FLOOR = 0.70
PASS_LIMITS = {
    "category": 0.80,
    "copy": 0.80,
    "all_four": 0.70,
    "chain_diff": -0.15,
    "wrong_q_old_gold_max": 0.05,
    "perm_h1_all_four": 0.70,
}
PARTIAL_LIMITS = {
    "all_four": 0.40,
    "wrong_q_old_gold_max": 0.05,
    "perm_h1_all_four": 0.40,
}


def draws(n_banks=N_BANKS, n_draws=200000):
    return np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, n_banks, size=(n_draws, n_banks), dtype=np.int64
    )


def intervals(index, n_banks=N_BANKS):
    """Exact whole-bank bootstrap quantile evaluator (float32 weights -> FP64 linear quantiles)."""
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


def check_h1_scores(panel, a):
    """Verify full-vocab greedy and candidate recount for 120 Hop-1 rows."""
    gold = np.asarray([r["gold"] for r in panel["h1_rows"]], dtype=np.int64)
    require(
        np.array_equal(a["gold"], gold) and all(np.isfinite(v).all() for v in a.values()),
        "H1 target or finite drift",
    )
    ids = np.asarray(panel["candidates"]["copy"], dtype=np.int64)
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


def check_h2_scores(panel, a, *, gold_key="gold", allow_chain_invalid=False):
    """Verify full-vocab greedy and candidate recount for 960 Hop-2 rows."""
    gold = np.asarray([r[gold_key] for r in panel["h2_rows"]], dtype=np.int64)
    require(np.array_equal(a["gold"], gold), f"H2 gold drift ({gold_key})")
    if allow_chain_invalid and "chain_invalid" in a:
        valid = ~np.asarray(a["chain_invalid"], dtype=bool)
    else:
        valid = np.ones(len(gold), dtype=bool)
    for k, v in a.items():
        if k == "chain_invalid":
            continue
        require(np.isfinite(v[valid] if v.ndim == 1 else v).all(), f"H2 nonfinite {k}")
    for j, task in enumerate(("copy", "category")):
        ids = np.asarray(panel["candidates"][task], dtype=np.int64)
        z = a[f"{task}_logits"]
        g = gold[j::2]
        v_mask = valid[j::2]
        require(z.shape == (480, len(ids)) and np.isin(g, ids).all(), f"H2 {task} candidates")
        if not v_mask.any():
            continue
        zv = z[v_mask]
        gv = g[v_mask]
        match = gv[:, None] == ids
        good = zv[match]
        rival = np.where(match, -np.inf, zv).max(1)
        ties = zv == zv.max(1, keepdims=True)
        forced = np.where(ties, ids, np.iinfo(np.int64).max).min(1)
        other = a["other"][j::2][v_mask]
        idx = a["other_id"][j::2][v_mask]
        top = np.where((good > other) | ((good == other) & (gv < idx)), gv, idx)
        high = np.maximum(good, other)
        lse = a["lse"][j::2][v_mask]
        require(
            (other >= rival).all()
            and (gv != idx).all()
            and (lse >= high).all()
            and (a["ties"][j::2][v_mask] >= 1 + (other == good)).all(),
            f"H2 {task} rival/tie drift",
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
            require(np.array_equal(val, a[key][j::2][v_mask]), f"H2 {task} recount {key}")


def _bank_pair_indices(panel):
    """Map each bank b in 0..29 to its 2 Step-1 pair indices (each pair has 16 contiguous rows)."""
    return [b["pair_indices"] for b in panel["banks"]]


def summarize_h2_arm(panel, a, interval, *, gold_key="gold", allow_chain_invalid=False):
    """Summarize 960 Hop-2 rows aggregated into 30 disjoint banks (category first, then copy, all_four)."""
    check_h2_scores(panel, a, gold_key=gold_key, allow_chain_invalid=allow_chain_invalid)
    top = a["top"]
    gold = a["gold"]
    hits = top == gold
    if allow_chain_invalid and "chain_invalid" in a:
        hits = hits & (~np.asarray(a["chain_invalid"], dtype=bool))
    forced_hits = a["forced"] == gold

    # Reshape 960 rows into (60 pairs, 4 rotations, 2 donors, 2 tasks [copy=0, cat=1]).
    h_pair = hits.reshape(60, 4, 2, 2)
    quartets_pair = h_pair.all(axis=(2, 3))  # (60, 4)
    both_endpoints_pair = h_pair.all(axis=(1, 2, 3))  # (60,)

    # Aggregate into 30 disjoint banks (each bank = 2 complementary Step-1 pairs).
    cat_bank = np.zeros(N_BANKS, dtype=np.float64)
    copy_bank = np.zeros(N_BANKS, dtype=np.float64)
    all4_bank = np.zeros(N_BANKS, dtype=np.float64)
    for b_id, (p0, p1) in enumerate(_bank_pair_indices(panel)):
        cat_bank[b_id] = h_pair[[p0, p1], :, :, 1].mean()
        copy_bank[b_id] = h_pair[[p0, p1], :, :, 0].mean()
        all4_bank[b_id] = quartets_pair[[p0, p1], :].mean()

    rates = {"category": cat_bank, "copy": copy_bank, "all_four": all4_bank}

    # Report category first, then copy and all_four.
    cat_ix = np.arange(1, 960, 2)
    copy_ix = np.arange(0, 960, 2)
    summary = {
        "category": {
            **counts(hits[cat_ix]),
            "lb": interval(cat_bank),
            "forced": counts(forced_hits[cat_ix]),
        },
        "copy": {
            **counts(hits[copy_ix]),
            "lb": interval(copy_bank),
            "forced": counts(forced_hits[copy_ix]),
        },
        "all_four": {
            **counts(quartets_pair),
            "lb": interval(all4_bank),
        },
        "both_endpoints_correct": counts(both_endpoints_pair),
        "ties": int((a["ties"] > 1).sum()),
        "forced_ties": int((a["forced_ties"] > 1).sum()),
        "per_bank": {
            "category": cat_bank.tolist(),
            "copy": copy_bank.tolist(),
            "all_four": all4_bank.tolist(),
        },
    }
    return summary, rates, hits, quartets_pair


def verify_wrong_q_reorder(panel, ord_data, wrong_q_data, interval):
    """Assert exact WRONG-Q reorder identity and compute strict old-gold reversal rate."""
    opp_idx = np.arange(960, dtype=np.int64) ^ 2
    row_equal = bool(np.array_equal(wrong_q_data["top"], ord_data["top"][opp_idx]))
    gold_orig = np.asarray([r["gold"] for r in panel["h2_rows"]], dtype=np.int64)
    gold_new = gold_orig[opp_idx]

    # Verify new_gold_all_four == ordinary all_four (exact reorder identity).
    ord_summary, ord_rates, _, _ = summarize_h2_arm(panel, ord_data, interval, gold_key="gold")
    wq_new_hits = wrong_q_data["top"] == gold_new
    wq_new_h = wq_new_hits.reshape(60, 4, 2, 2)
    wq_new_q = wq_new_h.all(axis=(2, 3))
    wq_new_all4_bank = np.zeros(N_BANKS, dtype=np.float64)
    for b_id, (p0, p1) in enumerate(_bank_pair_indices(panel)):
        wq_new_all4_bank[b_id] = wq_new_q[[p0, p1], :].mean()
    metric_equal = bool(np.array_equal(wq_new_all4_bank, ord_rates["all_four"]))

    # Strict old-gold reversal: predicting the old (pre-swap) gold across all 4 quartet rows.
    old_hits = wrong_q_data["top"] == gold_orig
    old_h = old_hits.reshape(60, 4, 2, 2)
    old_q = old_h.all(axis=(2, 3))
    old_all4_bank = np.zeros(N_BANKS, dtype=np.float64)
    for b_id, (p0, p1) in enumerate(_bank_pair_indices(panel)):
        old_all4_bank[b_id] = old_q[[p0, p1], :].mean()

    old_cat_ix = np.arange(1, 960, 2)
    old_copy_ix = np.arange(0, 960, 2)
    old_rate = float(old_all4_bank.mean())
    return {
        "reorder_row_exact": row_equal,
        "reorder_metric_exact": metric_equal,
        "reorder_verified": bool(row_equal and metric_equal),
        "new_gold_all_four_rate": float(wq_new_all4_bank.mean()),
        "new_gold_all_four_lb": interval(wq_new_all4_bank),
        "ordinary_all_four_rate": float(ord_rates["all_four"].mean()),
        "old_gold_all_four": counts(old_q),
        "old_gold_all_four_rate": old_rate,
        "old_gold_category": counts(old_hits[old_cat_ix]),
        "old_gold_copy": counts(old_hits[old_copy_ix]),
        "both_endpoints_correct": ord_summary["both_endpoints_correct"],
    }


def summarize_perm_h1(panel, ord_hits, ord_quartets, perm_data, interval):
    """Score independent PERM-H1 moved noun & category from the new permuted bank."""
    perm_summary, perm_rates, perm_hits, perm_quartets = summarize_h2_arm(
        panel, perm_data, interval, gold_key="perm_gold"
    )
    # Fixed-q pre-perm + post-perm both-correct across all 120 (bank, q) selections (8 H2 rows each).
    both_h1_flags = []
    for h1_id in range(len(panel["h1_rows"])):
        row_ids = [r["row_idx"] for r in panel["h2_rows"] if r["h1_id"] == h1_id]
        require(len(row_ids) == 8, "expected 8 H2 rows per H1 selection")
        both_h1_flags.append(bool(ord_hits[row_ids].all() and perm_hits[row_ids].all()))
    both_quartets = ord_quartets & perm_quartets
    perm_summary["fixed_q_both_correct_h1"] = counts(np.asarray(both_h1_flags, dtype=bool))
    perm_summary["fixed_q_both_correct_quartets"] = counts(both_quartets)
    return perm_summary, perm_rates


def screen_text(panel, text_h1, gold_h2, neutral_h2, text_chain, index30):
    """Stage 1 pre-patch gate on TEXT-H1, GOLD-H2 vs N, and actual decoded TEXT-CHAIN."""
    interval = intervals(index30)

    # Verify neutral duplicates across opponents.
    for k in ("top", "ties", "top_logit", "lse", "copy_logits", "category_logits"):
        v = neutral_h2[k]
        other = np.arange(len(v)) ^ (1 if v.ndim == 2 else 2)
        require(np.array_equal(v, v[other]), f"H2 neutral duplicate drift {k}")

    check_h1_scores(panel, text_h1)
    h1_hits = (text_h1["top"] == text_h1["gold"]).reshape(N_BANKS, 4)
    h1_bank = h1_hits.mean(axis=1)
    h1_lb = interval(h1_bank)
    h1_summary = {
        "copy": {**counts(h1_hits), "lb": h1_lb, "minimum": SCREEN_H1_FLOOR},
        "passed": bool(h1_lb >= SCREEN_H1_FLOOR),
        "per_bank": h1_bank.tolist(),
    }

    gold_summary, gold_rates, _, _ = summarize_h2_arm(panel, gold_h2, interval)
    neut_summary, neut_rates, _, _ = summarize_h2_arm(panel, neutral_h2, interval)
    chain_summary, chain_rates, _, _ = summarize_h2_arm(
        panel, text_chain, interval, allow_chain_invalid=True
    )

    gold_checks = {}
    for key, floor in SCREEN_H2_LIMITS.items():
        if key.endswith("_gain"):
            base_k = key[:-5]
            vec = gold_rates[base_k] - neut_rates[base_k]
            lb = interval(vec)
            ok = bool(lb > floor)
        else:
            vec = gold_rates[key]
            lb = interval(vec)
            ok = bool(lb >= floor)
        gold_checks[key] = {"rate": float(vec.mean()), "lb": lb, "minimum": floor, "passed": ok}

    chain_checks = {}
    for key, floor in SCREEN_CHAIN_LIMITS.items():
        vec = chain_rates[key]
        lb = interval(vec)
        ok = bool(lb >= floor)
        chain_checks[key] = {"rate": float(vec.mean()), "lb": lb, "minimum": floor, "passed": ok}

    missed = []
    if not h1_summary["passed"]:
        missed.append("TEXT-H1:copy")
    for k, v in gold_checks.items():
        if not v["passed"]:
            missed.append(f"GOLD-H2:{k}")
    for k, v in chain_checks.items():
        if not v["passed"]:
            missed.append(f"TEXT-CHAIN:{k}")

    return {
        "passed": len(missed) == 0,
        "missed": missed,
        "text_h1": h1_summary,
        "gold_h2": {**gold_summary, "checks": gold_checks},
        "neutral_h2": neut_summary,
        "text_chain": {**chain_summary, "checks": chain_checks},
    }


def decide(screen, preconditions, eligible_arms, arm_gates, *, ridge_overfit):
    """Single ordered Step 4a decision rule (#4769/#4770).

    Order:
    1. Stage 1 text/chain gate -> text_miss
    2. Stage 2 shared integrity preconditions -> inconclusive (broken seal/identity always invalidates)
    3. Stage 2b ridge eligibility (overfit ridge excluded, reported separately)
    4. Stage 3 per-eligible-arm controls: PASS_DIRECT -> PASS_RECON -> PARTIAL -> FAIL
    """
    if not screen.get("passed", False):
        return {
            "interpretation": "text_miss",
            "winner": None,
            "eligible_arms": [],
            "passing_arms": [],
            "partial_arms": [],
            "failed_preconditions": [],
            "ridge_overfit": None,
            "decision": "stop_for_review",
        }

    failed_pre = [k for k, v in preconditions.items() if not v.get("passed", False)]
    if failed_pre:
        return {
            "interpretation": "inconclusive",
            "winner": None,
            "eligible_arms": list(eligible_arms),
            "passing_arms": [],
            "partial_arms": [],
            "failed_preconditions": failed_pre,
            "ridge_overfit": bool(ridge_overfit),
            "decision": "stop_for_review",
        }

    passing = [a for a in eligible_arms if arm_gates[a]["passed"]]
    partial = [a for a in eligible_arms if arm_gates[a]["partial_passed"]]

    if "FOLD-DIRECT-28" in passing:
        interp, winner = "PASS_DIRECT", "FOLD-DIRECT-28"
    elif "FOLD-RIDGE-28" in passing and not ridge_overfit:
        interp, winner = "PASS_RECON", "FOLD-RIDGE-28"
    elif partial:
        interp, winner = "PARTIAL", None
    else:
        interp, winner = "FAIL", None

    return {
        "interpretation": interp,
        "winner": winner,
        "eligible_arms": list(eligible_arms),
        "passing_arms": passing,
        "partial_arms": partial,
        "failed_preconditions": [],
        "ridge_overfit": bool(ridge_overfit),
        "decision": "stop_for_review",
    }


def recount_full(
    panel,
    stage1_data,
    arm_data,
    arm_meta,
    index30,
    *,
    screen,
    recon_meta,
    ridge_seal,
    self_patch,
    logit_lens,
    strict_pin=True,
):
    """Full reload-from-disk recount covering Stage 2 preconditions, Stage 2b, Stage 3, and diagnostics."""
    interval = intervals(index30)

    # Re-verify Stage 1 text chain bank rates for matched paired noninferiority contrasts.
    _, chain_rates, _, _ = summarize_h2_arm(
        panel, stage1_data["TEXT-CHAIN"], interval, allow_chain_invalid=True
    )
    _, gold_rates, _, _ = summarize_h2_arm(panel, stage1_data["GOLD-H2"], interval)

    oracle_summary, oracle_rates, _, _ = summarize_h2_arm(panel, arm_data["ORACLE-U"], interval)
    oracle_lb = oracle_summary["all_four"]["lb"]

    ridge_overfit = bool(ridge_seal["primary"]["ridge_overfit"])
    eligible_arms = ["FOLD-DIRECT-28"] if ridge_overfit else list(PRIMARY_ARMS)
    executed_primary = [a for a in PRIMARY_ARMS if a in arm_data]

    # Enforce that an overfit ridge map was left unrun!
    overfit_unrun_ok = (not ridge_overfit) or ("FOLD-RIDGE-28" not in executed_primary)

    # Evaluate every eligible primary arm, its WRONG-Q reorder check, and independent PERM-H1.
    primary_outcomes = {}
    wrong_q_checks = {}
    perm_outcomes = {}
    arm_gates = {}
    paired_vs_chain = {}
    paired_vs_oracle = {}

    for arm in eligible_arms:
        require(arm in arm_data, f"missing eligible primary arm {arm}")
        summary, rates, hits, quartets = summarize_h2_arm(panel, arm_data[arm], interval)
        primary_outcomes[arm] = summary

        wq_name = f"WRONGQ-{arm}"
        require(wq_name in arm_data, f"missing WRONG-Q data for {arm}")
        wq = verify_wrong_q_reorder(panel, arm_data[arm], arm_data[wq_name], interval)
        wrong_q_checks[arm] = wq

        pm_name = f"PERM-{arm}"
        require(pm_name in arm_data, f"missing PERM-H1 data for {arm}")
        pm_summary, pm_rates = summarize_perm_h1(panel, hits, quartets, arm_data[pm_name], interval)
        perm_outcomes[arm] = pm_summary

        # Matched paired differences vs TEXT-CHAIN and ORACLE-U (category first, copy, all_four).
        diff_chain = {}
        diff_oracle = {}
        for metric in ("category", "copy", "all_four"):
            dc = rates[metric] - chain_rates[metric]
            do = rates[metric] - oracle_rates[metric]
            diff_chain[metric] = {
                "rate": float(dc.mean()),
                "lb": interval(dc),
                "ci95": interval(dc, True),
            }
            diff_oracle[metric] = {
                "rate": float(do.mean()),
                "lb": interval(do),
                "ci95": interval(do, True),
            }
        paired_vs_chain[arm] = diff_chain
        paired_vs_oracle[arm] = diff_oracle

        # Five non-redundant primary checks (WRONG-Q new_gold counted once via all_four).
        checks = {
            "category": {
                "rate": float(rates["category"].mean()),
                "lb": summary["category"]["lb"],
                "minimum": PASS_LIMITS["category"],
                "passed": bool(summary["category"]["lb"] >= PASS_LIMITS["category"]),
            },
            "copy": {
                "rate": float(rates["copy"].mean()),
                "lb": summary["copy"]["lb"],
                "minimum": PASS_LIMITS["copy"],
                "passed": bool(summary["copy"]["lb"] >= PASS_LIMITS["copy"]),
            },
            "all_four": {
                "rate": float(rates["all_four"].mean()),
                "lb": summary["all_four"]["lb"],
                "minimum": PASS_LIMITS["all_four"],
                "passed": bool(summary["all_four"]["lb"] >= PASS_LIMITS["all_four"]),
            },
            "chain_noninferiority": {
                "rate": diff_chain["all_four"]["rate"],
                "lb": diff_chain["all_four"]["lb"],
                "ci95": diff_chain["all_four"]["ci95"],
                "minimum": PASS_LIMITS["chain_diff"],
                "passed": bool(diff_chain["all_four"]["lb"] > PASS_LIMITS["chain_diff"]),
            },
            "wrong_q_old_gold": {
                "rate": wq["old_gold_all_four_rate"],
                "maximum": PASS_LIMITS["wrong_q_old_gold_max"],
                "passed": bool(wq["old_gold_all_four_rate"] < PASS_LIMITS["wrong_q_old_gold_max"]),
            },
            "perm_h1_all_four": {
                "rate": float(pm_rates["all_four"].mean()),
                "lb": pm_summary["all_four"]["lb"],
                "minimum": PASS_LIMITS["perm_h1_all_four"],
                "passed": bool(pm_summary["all_four"]["lb"] >= PASS_LIMITS["perm_h1_all_four"]),
            },
        }
        partial_checks = {
            "all_four": {
                "lb": summary["all_four"]["lb"],
                "minimum": PARTIAL_LIMITS["all_four"],
                "passed": bool(summary["all_four"]["lb"] >= PARTIAL_LIMITS["all_four"]),
            },
            "wrong_q_old_gold": {
                "rate": wq["old_gold_all_four_rate"],
                "maximum": PARTIAL_LIMITS["wrong_q_old_gold_max"],
                "passed": bool(wq["old_gold_all_four_rate"] < PARTIAL_LIMITS["wrong_q_old_gold_max"]),
            },
            "perm_h1_all_four": {
                "lb": pm_summary["all_four"]["lb"],
                "minimum": PARTIAL_LIMITS["perm_h1_all_four"],
                "passed": bool(pm_summary["all_four"]["lb"] >= PARTIAL_LIMITS["perm_h1_all_four"]),
            },
        }
        arm_gates[arm] = {
            "checks": checks,
            "passed": all(v["passed"] for v in checks.values()),
            "partial_checks": partial_checks,
            "partial_passed": all(v["passed"] for v in partial_checks.values()),
        }

    # Shared Stage 2 integrity & validity preconditions (any miss -> inconclusive).
    audit = panel["audit"]
    pin_ok = bool(
        recon_meta.get("pin_verified")
        and (not strict_pin or recon_meta.get("sha256") == STEP2_RES_RECON_SHA)
    )
    reuse_ok = all(
        arm_meta.get(a, {}).get("vector_reuse", {}).get("verified") is True
        and arm_meta.get(a, {}).get("vector_reuse", {}).get("unique_vectors") == 120
        for a in executed_primary
    )
    wq_reorder_ok = all(
        wrong_q_checks[a]["reorder_verified"]
        and arm_meta.get(f"WRONGQ-{a}", {}).get("wrong_q_tensor_exact", True) is True
        for a in eligible_arms
    )
    norm_ok = bool(ridge_seal.get("norm_match_valid", False))

    preconditions = {
        "disjoint_and_single_token": {
            "passed": bool(
                audit["overlap"] == 0
                and audit["token_overlap"] == 0
                and audit["single_token_verified"] is True
            )
        },
        "pinned_recon_sha": {"passed": pin_ok, "sha256": recon_meta.get("sha256")},
        "self_patch_h1": {
            "passed": bool(self_patch.get("h1", {}).get("all_passed", False)),
            "batches": self_patch.get("h1", {}).get("batches_checked", 0),
        },
        "self_patch_h2": {
            "passed": bool(self_patch.get("h2", {}).get("all_passed", False)),
            "batches": self_patch.get("h2", {}).get("batches_checked", 0),
        },
        "norm_match_valid": {"passed": norm_ok},
        "vector_reuse_exact": {"passed": reuse_ok},
        "overfit_ridge_unrun": {"passed": overfit_unrun_ok},
        "wrong_q_reorder_exact": {"passed": wq_reorder_ok},
        "oracle_u_all_four": {
            "rate": float(oracle_rates["all_four"].mean()),
            "lb": oracle_lb,
            "minimum": ORACLE_FLOOR,
            "passed": bool(oracle_lb >= ORACLE_FLOOR),
        },
    }

    # Strictly descriptive diagnostics (any additional executed arms in arm_data).
    reserved_arms = {
        "ORACLE-U",
        *PRIMARY_ARMS,
        *(f"WRONGQ-{a}" for a in PRIMARY_ARMS),
        *(f"PERM-{a}" for a in PRIMARY_ARMS),
    }
    diagnostics = {}
    for name in sorted(arm_data):
        if name in reserved_arms:
            continue
        gkey = "perm_gold" if name.startswith("PERM-") else "gold"
        dsummary, _, _, _ = summarize_h2_arm(panel, arm_data[name], interval, gold_key=gkey)
        diagnostics[name] = dsummary

    # Contrast between FOLD-RIDGE-28 and FOLD-DIRECT-28 if both eligible.
    arm_contrasts = {}
    if "FOLD-RIDGE-28" in primary_outcomes and "FOLD-DIRECT-28" in primary_outcomes:
        _, r_dir, _, _ = summarize_h2_arm(panel, arm_data["FOLD-DIRECT-28"], interval)
        _, r_rdg, _, _ = summarize_h2_arm(panel, arm_data["FOLD-RIDGE-28"], interval)
        arm_contrasts["FOLD-RIDGE-28_minus_FOLD-DIRECT-28"] = {
            m: {
                "rate": float((r_rdg[m] - r_dir[m]).mean()),
                "ci95": interval(r_rdg[m] - r_dir[m], True),
            }
            for m in ("category", "copy", "all_four")
        }

    verdict = decide(
        screen,
        preconditions,
        eligible_arms,
        arm_gates,
        ridge_overfit=ridge_overfit,
    )
    return {
        **verdict,
        "executed_primary_arms": executed_primary,
        "screen": screen,
        "preconditions": preconditions,
        "oracle_u": oracle_summary,
        "primary_outcomes": primary_outcomes,
        "primary_gates": arm_gates,
        "wrong_q": wrong_q_checks,
        "perm_h1": perm_outcomes,
        "paired_vs_text_chain": paired_vs_chain,
        "paired_vs_oracle_u": paired_vs_oracle,
        "arm_contrasts": arm_contrasts,
        "diagnostics": diagnostics,
        "ridge_seal": ridge_seal,
        "logit_lens": logit_lens,
        "recon_meta": recon_meta,
        "self_patch_identity": self_patch,
        "gold_h2_all_four_rate": float(gold_rates["all_four"].mean()),
    }
