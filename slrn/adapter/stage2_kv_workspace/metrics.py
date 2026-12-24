"""15 reciprocal-pair cluster bootstrap, staged screens, provenance/null precedence, and Exit-2 matrix."""

import hashlib

import numpy as np

from ..bench import require
from ..stage2_latent_foldback.metrics import check_h1_scores, check_h2_scores
from ..stage2_slot_patch.metrics import counts
from .protocol import (
    BOOTSTRAP_DRAWS_SHA,
    BOOTSTRAP_SEED,
    N_CLUSTERS,
    PRIMARY_ARMS,
    STEP2_RES_RECON_SHA,
    TAIL,
)

SCREEN_H1_FLOOR = 0.90
SCREEN_CHAIN_LIMITS = {"category": 0.80, "copy": 0.80, "all_four": 0.70}
ORACLE_FLOOR = 0.70
INTACT_FLOOR = 0.70
SINGLE_FLOOR = 0.40
RECOMP_FLOOR = 0.40
PASS_LIMITS = {
    "category": 0.80,
    "copy": 0.80,
    "all_four": 0.70,
    "chain_diff": -0.15,
    "swap_old_gold_max": 0.05,
    "decoy_leak_max": 0.05,
    "perm_h1_all_four": 0.70,
}
PARTIAL_LIMITS = {
    "all_four": 0.40,
    "swap_old_gold_max": 0.05,
    "decoy_leak_max": 0.05,
    "perm_h1_all_four": 0.40,
}


def draws(n_clusters=N_CLUSTERS, n_draws=200000):
    arr = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, n_clusters, size=(n_draws, n_clusters), dtype=np.int64
    )
    if n_clusters == N_CLUSTERS and n_draws == 200000:
        pin = hashlib.sha256(np.ascontiguousarray(arr, dtype="<i8").tobytes()).hexdigest()
        require(pin == BOOTSTRAP_DRAWS_SHA, f"bootstrap draw pin drift: {pin}")
    return arr


def intervals(index, n_clusters=N_CLUSTERS):
    """Exact 15-cluster whole-pair bootstrap quantile evaluator (float32 weights -> FP64 linear quantiles)."""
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


def _cluster_pair_indices(panel):
    """Map each reciprocal decoy-pair cluster c in 0..14 to its 4 Step-1 pair indices."""
    clusters = [[] for _ in range(N_CLUSTERS)]
    for b in panel["banks"]:
        clusters[b["cluster_id"]].extend(b["pair_indices"])
    require(all(len(ps) == 4 for ps in clusters), "expected 4 Step-1 pairs per cluster")
    return clusters


def summarize_h2_arm(panel, a, interval, *, gold_key="gold", allow_chain_invalid=False):
    """Summarize 960 Turn-2 rows aggregated over 15 reciprocal decoy-pair clusters (category first)."""
    check_h2_scores(panel, a, gold_key=gold_key, allow_chain_invalid=allow_chain_invalid)
    top = a["top"]
    gold = a["gold"]
    hits = top == gold
    if allow_chain_invalid and "chain_invalid" in a:
        hits = hits & (~np.asarray(a["chain_invalid"], dtype=bool))
    forced_hits = a["forced"] == gold

    h_pair = hits.reshape(60, 4, 2, 2)
    quartets_pair = h_pair.all(axis=(2, 3))  # (60, 4)
    both_endpoints_pair = h_pair.all(axis=(1, 2, 3))  # (60,)

    cat_cl = np.zeros(N_CLUSTERS, dtype=np.float64)
    copy_cl = np.zeros(N_CLUSTERS, dtype=np.float64)
    all4_cl = np.zeros(N_CLUSTERS, dtype=np.float64)
    for c_id, pair_ids in enumerate(_cluster_pair_indices(panel)):
        cat_cl[c_id] = h_pair[pair_ids, :, :, 1].mean()
        copy_cl[c_id] = h_pair[pair_ids, :, :, 0].mean()
        all4_cl[c_id] = quartets_pair[pair_ids, :].mean()

    rates = {"category": cat_cl, "copy": copy_cl, "all_four": all4_cl}
    cat_ix = np.arange(1, 960, 2)
    copy_ix = np.arange(0, 960, 2)
    summary = {
        "effective_n": N_CLUSTERS,
        "category": {
            **counts(hits[cat_ix]),
            "lb": interval(cat_cl),
            "forced": counts(forced_hits[cat_ix]),
        },
        "copy": {
            **counts(hits[copy_ix]),
            "lb": interval(copy_cl),
            "forced": counts(forced_hits[copy_ix]),
        },
        "all_four": {
            **counts(quartets_pair),
            "lb": interval(all4_cl),
        },
        "both_endpoints_correct": counts(both_endpoints_pair),
        "ties": int((a["ties"] > 1).sum()),
        "forced_ties": int((a["forced_ties"] > 1).sum()),
        "per_cluster": {
            "category": cat_cl.tolist(),
            "copy": copy_cl.tolist(),
            "all_four": all4_cl.tolist(),
        },
    }
    return summary, rates, hits, quartets_pair


def summarize_conditional_on_h1(panel, hits, quartets_pair, per_h1_correct):
    """Descriptive primary metrics conditional on Hop-1 correct (#4807 item 2 & #4812).

    Requires BOTH opposing H1 selections correct for an all_four quartet; marks empty subsets undefined.
    """
    ok = np.asarray(per_h1_correct, dtype=bool)
    require(len(ok) == len(panel["h1_rows"]), "per_h1_correct length mismatch")
    row_ok = np.asarray([ok[r["h1_id"]] for r in panel["h2_rows"]], dtype=bool)

    def _subset_counts(arr, mask):
        tot = int(mask.sum())
        if tot == 0:
            return {"hits": 0, "total": 0, "rate": None, "undefined": True}
        h = int(arr[mask].sum())
        return {"hits": h, "total": tot, "rate": float(h / tot), "undefined": False}

    cat_ix = np.arange(1, 960, 2)
    copy_ix = np.arange(0, 960, 2)
    # Quartet (p, rot) is eligible iff BOTH role=0 and role=1 Hop-1 selections were correct!
    q_mask = np.zeros((60, 4), dtype=bool)
    for p in range(60):
        h1_r0 = panel["h2_rows"][p * 16]["h1_id"]
        h1_r1 = panel["h2_rows"][p * 16 + 2]["h1_id"]
        if ok[h1_r0] and ok[h1_r1]:
            q_mask[p, :] = True

    return {
        "h1_correct": {"hits": int(ok.sum()), "total": int(len(ok))},
        "category": _subset_counts(hits[cat_ix], row_ok[cat_ix]),
        "copy": _subset_counts(hits[copy_ix], row_ok[copy_ix]),
        "all_four": _subset_counts(quartets_pair.reshape(-1), q_mask.reshape(-1)),
    }


def check_structural_null(panel, null_data, null_meta, interval):
    """Pre-scoring structural 0/240 null check: bit-exact opposing logits & exact 0/240 all_four."""
    summary, _, _, _ = summarize_h2_arm(panel, null_data, interval)
    opp_idx = np.arange(960, dtype=np.int64) ^ 2
    top_equal = bool(np.array_equal(null_data["top"], null_data["top"][opp_idx]))
    logits_equal = bool(null_meta.get("opposing_logits_equal", False))
    prov_ok = bool(null_meta.get("provenance_verified", False))
    zero_all4 = summary["all_four"]["hits"] == 0
    zero_both = summary["both_endpoints_correct"]["hits"] == 0
    return {
        "passed": bool(logits_equal and top_equal and prov_ok and zero_all4 and zero_both),
        "opposing_logits_equal": logits_equal,
        "opposing_top_equal": top_equal,
        "provenance_verified": prov_ok,
        "all_four": summary["all_four"],
        "both_endpoints_correct": summary["both_endpoints_correct"],
        "category": summary["category"],
        "copy": summary["copy"],
    }


def verify_swap_donor(panel, ord_data, swap_data, swap_meta, interval):
    """Assert exact SWAP-DONOR reorder identity and compute old-gold strict reversal rate."""
    opp_idx = np.arange(960, dtype=np.int64) ^ 2
    row_equal = bool(np.array_equal(swap_data["top"], ord_data["top"][opp_idx]))
    tensor_equal = bool(swap_meta.get("swap_tensor_exact", False))
    gold_orig = np.asarray([r["gold"] for r in panel["h2_rows"]], dtype=np.int64)
    gold_new = gold_orig[opp_idx]

    ord_summary, ord_rates, _, _ = summarize_h2_arm(panel, ord_data, interval)
    sw_new_q = (swap_data["top"] == gold_new).reshape(60, 4, 2, 2).all(axis=(2, 3))
    sw_new_cl = np.zeros(N_CLUSTERS, dtype=np.float64)
    for c_id, pair_ids in enumerate(_cluster_pair_indices(panel)):
        sw_new_cl[c_id] = sw_new_q[pair_ids, :].mean()
    metric_equal = bool(np.array_equal(sw_new_cl, ord_rates["all_four"]))

    old_hits = swap_data["top"] == gold_orig
    old_q = old_hits.reshape(60, 4, 2, 2).all(axis=(2, 3))
    old_cl = np.zeros(N_CLUSTERS, dtype=np.float64)
    for c_id, pair_ids in enumerate(_cluster_pair_indices(panel)):
        old_cl[c_id] = old_q[pair_ids, :].mean()

    cat_ix = np.arange(1, 960, 2)
    copy_ix = np.arange(0, 960, 2)
    return {
        "reorder_tensor_exact": tensor_equal,
        "reorder_row_exact": row_equal,
        "reorder_metric_exact": metric_equal,
        "reorder_verified": bool(tensor_equal and row_equal and metric_equal),
        "new_gold_all_four_rate": float(sw_new_cl.mean()),
        "new_gold_all_four_lb": interval(sw_new_cl),
        "old_gold_all_four": counts(old_q),
        "old_gold_all_four_rate": float(old_cl.mean()),
        "old_gold_category": counts(old_hits[cat_ix]),
        "old_gold_copy": counts(old_hits[copy_ix]),
        "both_endpoints_correct": ord_summary["both_endpoints_correct"],
    }


def summarize_perm_h1(panel, ord_hits, ord_quartets, perm_data, interval):
    """Score independent fixed-q PERM-H1 moved noun & category from the new permuted bank."""
    perm_summary, perm_rates, perm_hits, perm_quartets = summarize_h2_arm(
        panel, perm_data, interval, gold_key="perm_gold"
    )
    both_h1 = []
    for h1_id in range(len(panel["h1_rows"])):
        rids = [r["row_idx"] for r in panel["h2_rows"] if r["h1_id"] == h1_id]
        require(len(rids) == 8, "expected 8 rows per H1 selection")
        both_h1.append(bool(ord_hits[rids].all() and perm_hits[rids].all()))
    perm_summary["fixed_q_both_correct_h1"] = counts(np.asarray(both_h1, dtype=bool))
    perm_summary["fixed_q_both_correct_quartets"] = counts(ord_quartets & perm_quartets)
    return perm_summary, perm_rates, perm_hits, perm_quartets


def score_decoy_leakage(panel, arm_data, interval):
    """Score KV-DECOY-MULTI predictions against decoy bank slot-q targets B_decoy(b)[q]."""
    decoy_gold = np.asarray([r["decoy_gold"] for r in panel["h2_rows"]], dtype=np.int64)
    hits = arm_data["top"] == decoy_gold
    h_pair = hits.reshape(60, 4, 2, 2)
    q_pair = h_pair.all(axis=(2, 3))
    cl = np.zeros(N_CLUSTERS, dtype=np.float64)
    for c_id, pair_ids in enumerate(_cluster_pair_indices(panel)):
        cl[c_id] = q_pair[pair_ids, :].mean()
    cat_ix = np.arange(1, 960, 2)
    copy_ix = np.arange(0, 960, 2)
    return {
        "decoy_q_category": counts(hits[cat_ix]),
        "decoy_q_copy": counts(hits[copy_ix]),
        "decoy_q_all_four": counts(q_pair),
        "decoy_q_all_four_rate": float(cl.mean()),
        "decoy_q_all_four_lb": interval(cl),
    }


def evaluate_recomp_probe(panel, probe_data, swap_data, swap_meta, interval):
    """Evaluate paired endpoint recomputation probe on fixed real bank (#4810 item 3)."""
    summary, _, _, _ = summarize_h2_arm(panel, probe_data, interval)
    sw = verify_swap_donor(panel, probe_data, swap_data, swap_meta, interval)
    positive = bool(
        summary["all_four"]["lb"] >= RECOMP_FLOOR
        and summary["both_endpoints_correct"]["hits"] > 0
        and sw["old_gold_all_four_rate"] < PASS_LIMITS["swap_old_gold_max"]
    )
    return {
        "positive": positive,
        "summary": summary,
        "swap": sw,
    }


def _chain_gate(summary, rates, interval):
    checks = {}
    for key, floor in SCREEN_CHAIN_LIMITS.items():
        lb = summary[key]["lb"]
        checks[key] = {
            "rate": float(rates[key].mean()),
            "lb": lb,
            "minimum": floor,
            "passed": bool(lb >= floor),
        }
    return checks


def screen_stage1a(panel, text_h1, chain_2turn, chain_masked_1b, text_null, text_null_meta, replay_check, index15):
    """Stage 1A pre-patch pure-text screen + replay & text-null integrity checks."""
    interval = intervals(index15)
    check_h1_scores(panel, text_h1)
    h1_hits = (text_h1["top"] == text_h1["gold"]).reshape(N_CLUSTERS, 8)
    h1_cl = h1_hits.mean(axis=1)
    h1_lb = interval(h1_cl)
    h1_sum = {
        "copy": {**counts(h1_hits), "lb": h1_lb, "minimum": SCREEN_H1_FLOOR},
        "passed": bool(h1_lb >= SCREEN_H1_FLOOR),
        "per_cluster": h1_cl.tolist(),
    }

    s_2t, r_2t, _, _ = summarize_h2_arm(panel, chain_2turn, interval, allow_chain_invalid=True)
    s_m1, r_m1, _, _ = summarize_h2_arm(panel, chain_masked_1b, interval, allow_chain_invalid=True)
    c_2t = _chain_gate(s_2t, r_2t, interval)
    c_m1 = _chain_gate(s_m1, r_m1, interval)
    null_chk = check_structural_null(panel, text_null, text_null_meta, interval)

    integrity_checks = {
        "kv_replay_identities": replay_check,
        "text_null_0_of_240": null_chk,
    }
    integrity_passed = bool(replay_check.get("passed", False) and null_chk["passed"])

    missed = []
    if not h1_sum["passed"]:
        missed.append("TEXT-H1:copy")
    for name, chks in (("TEXT-CHAIN-2TURN", c_2t), ("TEXT-CHAIN-MASKED-1B", c_m1)):
        for k, v in chks.items():
            if not v["passed"]:
                missed.append(f"{name}:{k}")

    return {
        "integrity_passed": integrity_passed,
        "integrity_checks": integrity_checks,
        "passed": len(missed) == 0,
        "missed": missed,
        "text_h1": h1_sum,
        "text_chain_2turn": {**s_2t, "checks": c_2t},
        "text_chain_masked_1b": {**s_m1, "checks": c_m1},
    }


def screen_stage1b(panel, chain_decoy, chain_decoy_meta, self_patch_h1, recon_meta, index15, *, strict_pin=True):
    """Stage 1B separately sealed matched injected-decoy ceiling check."""
    interval = intervals(index15)
    s_dec, r_dec, _, _ = summarize_h2_arm(panel, chain_decoy, interval, allow_chain_invalid=True)
    c_dec = _chain_gate(s_dec, r_dec, interval)
    pin_ok = bool(
        recon_meta.get("pin_verified")
        and (not strict_pin or recon_meta.get("sha256") == STEP2_RES_RECON_SHA)
    )
    prov_ok = bool(chain_decoy_meta.get("provenance_verified", False))
    sp_ok = bool(self_patch_h1.get("all_passed", False))
    integrity_checks = {
        "pinned_recon_sha": {"passed": pin_ok, "sha256": recon_meta.get("sha256")},
        "self_patch_h1": {"passed": sp_ok, "batches": self_patch_h1.get("batches_checked", 0)},
        "decoy_ceiling_provenance": {"passed": prov_ok},
    }
    integrity_passed = bool(pin_ok and sp_ok and prov_ok)
    missed = [f"TEXT-CHAIN-DECOY:{k}" for k, v in c_dec.items() if not v["passed"]]
    return {
        "integrity_passed": integrity_passed,
        "integrity_checks": integrity_checks,
        "passed": len(missed) == 0,
        "missed": missed,
        "text_chain_decoy": {**s_dec, "checks": c_dec},
    }


def decide(
    screen1a,
    screen1b,
    preconditions,
    arm_gates,
    *,
    intact_strong=False,
    single_readable=False,
    recomp_positive=False,
):
    """Single ordered Step 4b decision rule with integrity precedence over text_miss (#4809)."""
    # 1. Stage-1A integrity/provenance/replay/null failure ALWAYS invalidates (even if text misses)!
    if not screen1a.get("integrity_passed", False):
        failed = [
            k for k, v in screen1a.get("integrity_checks", {}).items() if not v.get("passed", False)
        ]
        return {
            "interpretation": "inconclusive",
            "winner": None,
            "passing_arms": [],
            "partial_arms": [],
            "failed_preconditions": failed,
            "exit2_guidance": None,
            "decision": "stop_for_review",
        }
    if not screen1a.get("passed", False):
        return {
            "interpretation": "text_miss",
            "winner": None,
            "passing_arms": [],
            "partial_arms": [],
            "failed_preconditions": [],
            "exit2_guidance": None,
            "decision": "stop_for_review",
        }
    if screen1b is not None:
        if not screen1b.get("integrity_passed", False):
            failed = [
                k
                for k, v in screen1b.get("integrity_checks", {}).items()
                if not v.get("passed", False)
            ]
            return {
                "interpretation": "inconclusive",
                "winner": None,
                "passing_arms": [],
                "partial_arms": [],
                "failed_preconditions": failed,
                "exit2_guidance": None,
                "decision": "stop_for_review",
            }
        if not screen1b.get("passed", False):
            return {
                "interpretation": "text_miss",
                "winner": None,
                "passing_arms": [],
                "partial_arms": [],
                "failed_preconditions": [],
                "exit2_guidance": None,
                "decision": "stop_for_review",
            }

    # 2. Shared Stage-2 integrity, provenance, structural null & KV-ORACLE-TOKEN preconditions.
    failed_pre = [k for k, v in preconditions.items() if not v.get("passed", False)]
    if failed_pre:
        return {
            "interpretation": "inconclusive",
            "winner": None,
            "passing_arms": [],
            "partial_arms": [],
            "failed_preconditions": failed_pre,
            "exit2_guidance": None,
            "decision": "stop_for_review",
        }

    # 3. Ordered primary decision (unconditional).
    passing = [a for a in PRIMARY_ARMS if arm_gates[a]["passed"]]
    partial = [a for a in PRIMARY_ARMS if arm_gates[a]["partial_passed"]]

    if "KV-ANSWER-1B" in passing:
        interp, winner, guidance = "PASS_1B", "KV-ANSWER-1B", None
    elif "KV-DECOY-MULTI" in passing:
        interp, winner, guidance = "PASS_MULTI", "KV-DECOY-MULTI", None
    elif partial:
        interp, winner, guidance = "PARTIAL", None, None
    else:
        interp, winner = "FAIL", None
        if intact_strong and not single_readable:
            guidance = "exit2_indicated_continuation_only"
        elif intact_strong and single_readable:
            guidance = "diagnose_4slot_vs_injection"
        else:
            guidance = "exit2_indicated_turn_continuation"

    return {
        "interpretation": interp,
        "winner": winner,
        "passing_arms": passing,
        "partial_arms": partial,
        "failed_preconditions": [],
        "exit2_guidance": guidance,
        "exit2_signals": {
            "intact_strong": bool(intact_strong),
            "single_readable": bool(single_readable),
            "recomp_positive": bool(recomp_positive),
        },
        "decision": "stop_for_review",
    }


def recount_full(
    panel,
    stage1_data,
    arm_data,
    arm_meta,
    index15,
    *,
    screen1a,
    screen1b,
    integrity,
    recon_meta,
    hop1_readout,
    strict_pin=True,
):
    """Full reload-from-disk recount covering Stage 2 preconditions, Stage 3 decision, and diagnostics."""
    interval = intervals(index15)

    # Matched Stage-1 ceilings.
    _, r_m1, _, _ = summarize_h2_arm(
        panel, stage1_data["TEXT-CHAIN-MASKED-1B"], interval, allow_chain_invalid=True
    )
    _, r_dec, _, _ = summarize_h2_arm(
        panel, stage1_data["TEXT-CHAIN-DECOY"], interval, allow_chain_invalid=True
    )
    ceilings = {"KV-ANSWER-1B": r_m1, "KV-DECOY-MULTI": r_dec}

    # Pre-scoring structural 0/240 nulls through each primary splice.
    null_1b = check_structural_null(panel, arm_data["KV-NULL-1B"], arm_meta["KV-NULL-1B"], interval)
    null_multi = check_structural_null(
        panel, arm_data["KV-NULL-MULTI"], arm_meta["KV-NULL-MULTI"], interval
    )

    # KV-ORACLE-TOKEN Stage-2 precondition (miss -> inconclusive, NEVER FAIL!).
    oracle_sum, oracle_rates, _, _ = summarize_h2_arm(panel, arm_data["KV-ORACLE-TOKEN"], interval)

    # Primary arms, SWAP-DONOR, PERM-H1, decoy leakage, and conditional Hop-1 summaries.
    primary_outcomes = {}
    swap_checks = {}
    perm_outcomes = {}
    decoy_leakage = {}
    paired_vs_ceiling = {}
    conditional_h1 = {}
    arm_gates = {}

    orig_h1_ok = hop1_readout["orig"]["per_h1_correct"]
    perm_h1_ok = hop1_readout["perm"]["per_h1_correct"]

    for arm in PRIMARY_ARMS:
        summary, rates, hits, quartets = summarize_h2_arm(panel, arm_data[arm], interval)
        primary_outcomes[arm] = summary

        sw_name = f"SWAP-{arm}"
        sw = verify_swap_donor(panel, arm_data[arm], arm_data[sw_name], arm_meta[sw_name], interval)
        swap_checks[arm] = sw

        pm_name = f"PERM-{arm}"
        pm_sum, pm_rates, pm_hits, pm_q = summarize_perm_h1(
            panel, hits, quartets, arm_data[pm_name], interval
        )
        perm_outcomes[arm] = pm_sum

        conditional_h1[arm] = {
            "ordinary": summarize_conditional_on_h1(panel, hits, quartets, orig_h1_ok),
            "perm_h1": summarize_conditional_on_h1(panel, pm_hits, pm_q, perm_h1_ok),
        }

        c_rates = ceilings[arm]
        diff_c = {}
        for m in ("category", "copy", "all_four"):
            d = rates[m] - c_rates[m]
            diff_c[m] = {"rate": float(d.mean()), "lb": interval(d), "ci95": interval(d, True)}
        paired_vs_ceiling[arm] = diff_c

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
            "matched_noninferiority": {
                "rate": diff_c["all_four"]["rate"],
                "lb": diff_c["all_four"]["lb"],
                "ci95": diff_c["all_four"]["ci95"],
                "minimum": PASS_LIMITS["chain_diff"],
                "passed": bool(diff_c["all_four"]["lb"] > PASS_LIMITS["chain_diff"]),
            },
            "swap_donor_old_gold": {
                "rate": sw["old_gold_all_four_rate"],
                "maximum": PASS_LIMITS["swap_old_gold_max"],
                "passed": bool(sw["old_gold_all_four_rate"] < PASS_LIMITS["swap_old_gold_max"]),
            },
            "perm_h1_all_four": {
                "rate": float(pm_rates["all_four"].mean()),
                "lb": pm_sum["all_four"]["lb"],
                "minimum": PASS_LIMITS["perm_h1_all_four"],
                "passed": bool(pm_sum["all_four"]["lb"] >= PASS_LIMITS["perm_h1_all_four"]),
            },
        }
        partial_checks = {
            "all_four": {
                "lb": summary["all_four"]["lb"],
                "minimum": PARTIAL_LIMITS["all_four"],
                "passed": bool(summary["all_four"]["lb"] >= PARTIAL_LIMITS["all_four"]),
            },
            "swap_donor_old_gold": {
                "rate": sw["old_gold_all_four_rate"],
                "maximum": PARTIAL_LIMITS["swap_old_gold_max"],
                "passed": bool(sw["old_gold_all_four_rate"] < PARTIAL_LIMITS["swap_old_gold_max"]),
            },
            "perm_h1_all_four": {
                "lb": pm_sum["all_four"]["lb"],
                "minimum": PARTIAL_LIMITS["perm_h1_all_four"],
                "passed": bool(pm_sum["all_four"]["lb"] >= PARTIAL_LIMITS["perm_h1_all_four"]),
            },
        }
        if arm == "KV-DECOY-MULTI":
            dl = score_decoy_leakage(panel, arm_data[arm], interval)
            decoy_leakage[arm] = dl
            checks["decoy_slot_leakage"] = {
                "rate": dl["decoy_q_all_four_rate"],
                "maximum": PASS_LIMITS["decoy_leak_max"],
                "passed": bool(dl["decoy_q_all_four_rate"] < PASS_LIMITS["decoy_leak_max"]),
            }
            partial_checks["decoy_slot_leakage"] = {
                "rate": dl["decoy_q_all_four_rate"],
                "maximum": PARTIAL_LIMITS["decoy_leak_max"],
                "passed": bool(dl["decoy_q_all_four_rate"] < PARTIAL_LIMITS["decoy_leak_max"]),
            }

        arm_gates[arm] = {
            "checks": checks,
            "passed": all(v["passed"] for v in checks.values()),
            "partial_checks": partial_checks,
            "partial_passed": all(v["passed"] for v in partial_checks.values()),
        }

    # Mandatory paired recomputation probes.
    recomp_probes = {
        "MULTI": evaluate_recomp_probe(
            panel,
            arm_data["KV-RECOMP-PROBE-MULTI"],
            arm_data["SWAP-RECOMP-MULTI"],
            arm_meta["SWAP-RECOMP-MULTI"],
            interval,
        ),
        "1B": evaluate_recomp_probe(
            panel,
            arm_data["KV-RECOMP-PROBE-1B"],
            arm_data["SWAP-RECOMP-1B"],
            arm_meta["SWAP-RECOMP-1B"],
            interval,
        ),
    }
    recomp_positive = bool(recomp_probes["MULTI"]["positive"] or recomp_probes["1B"]["positive"])

    # Descriptive diagnostics.
    reserved = {
        "KV-NULL-1B",
        "KV-NULL-MULTI",
        "KV-ORACLE-TOKEN",
        *PRIMARY_ARMS,
        *(f"SWAP-{a}" for a in PRIMARY_ARMS),
        *(f"PERM-{a}" for a in PRIMARY_ARMS),
        "KV-RECOMP-PROBE-MULTI",
        "SWAP-RECOMP-MULTI",
        "KV-RECOMP-PROBE-1B",
        "SWAP-RECOMP-1B",
    }
    diagnostics = {}
    for name in sorted(arm_data):
        if name in reserved:
            continue
        ds, _, _, _ = summarize_h2_arm(panel, arm_data[name], interval)
        diagnostics[name] = ds

    intact_sum, intact_rates, _, _ = summarize_h2_arm(panel, arm_data["KV-INTACT"], interval)
    paired_intact_minus_oracle = {
        m: {
            "rate": float((intact_rates[m] - oracle_rates[m]).mean()),
            "lb": interval(intact_rates[m] - oracle_rates[m]),
            "ci95": interval(intact_rates[m] - oracle_rates[m], True),
        }
        for m in ("category", "copy", "all_four")
    }
    intact_strong = bool(intact_sum["all_four"]["lb"] >= INTACT_FLOOR)
    single_readable = bool(diagnostics["KV-SINGLE-ANSWER-1B"]["all_four"]["lb"] >= SINGLE_FLOOR)

    # Shared Stage-2 integrity & isolation preconditions.
    audit = panel["audit"]
    pin_ok = bool(
        recon_meta.get("pin_verified")
        and (not strict_pin or recon_meta.get("sha256") == STEP2_RES_RECON_SHA)
    )
    prov_arms = [
        "KV-ANSWER-1B",
        "SWAP-KV-ANSWER-1B",
        "PERM-KV-ANSWER-1B",
        "KV-DECOY-MULTI",
        "SWAP-KV-DECOY-MULTI",
        "PERM-KV-DECOY-MULTI",
        "KV-NULL-1B",
        "KV-NULL-MULTI",
    ]
    prov_all_ok = all(arm_meta.get(a, {}).get("provenance_verified") is True for a in prov_arms)
    reuse_ok = all(
        arm_meta.get(a, {}).get("carrier_reuse", {}).get("verified") is True
        and arm_meta.get(a, {}).get("carrier_reuse", {}).get("unique_carriers") == 120
        for a in PRIMARY_ARMS
    )
    swap_ok = all(swap_checks[a]["reorder_verified"] for a in PRIMARY_ARMS)

    preconditions = {
        "disjoint_and_single_token": {
            "passed": bool(
                audit["all_clusters_disjoint"]
                and audit["all_reciprocal_pairs_disjoint"]
                and audit["single_token_verified"]
            )
        },
        "pinned_recon_sha": {"passed": pin_ok, "sha256": recon_meta.get("sha256")},
        "self_patch_h1": {
            "passed": bool(integrity["self_patch_h1"]["all_passed"]),
            "batches": integrity["self_patch_h1"]["batches_checked"],
        },
        "kv_replay_identities": integrity["kv_replay_identities"],
        "noncarrier_kv_provenance": {"passed": prov_all_ok, "arms_checked": prov_arms},
        "kv_null_1b": null_1b,
        "kv_null_multi": null_multi,
        "carrier_reuse_exact": {"passed": reuse_ok},
        "swap_donor_reorder_exact": {"passed": swap_ok},
        "kv_oracle_token": {
            "rate": float(oracle_rates["all_four"].mean()),
            "lb": oracle_sum["all_four"]["lb"],
            "minimum": ORACLE_FLOOR,
            "passed": bool(oracle_sum["all_four"]["lb"] >= ORACLE_FLOOR),
        },
    }

    verdict = decide(
        screen1a,
        screen1b,
        preconditions,
        arm_gates,
        intact_strong=intact_strong,
        single_readable=single_readable,
        recomp_positive=recomp_positive,
    )
    return {
        **verdict,
        "effective_n": N_CLUSTERS,
        "screen_stage1a": screen1a,
        "screen_stage1b": screen1b,
        "preconditions": preconditions,
        "kv_oracle_token": oracle_sum,
        "primary_outcomes": primary_outcomes,
        "primary_gates": arm_gates,
        "swap_donor": swap_checks,
        "perm_h1": perm_outcomes,
        "decoy_leakage": decoy_leakage,
        "paired_vs_ceiling": paired_vs_ceiling,
        "paired_intact_minus_oracle": paired_intact_minus_oracle,
        "exit2_decision_trigger": {
            "guidance": verdict.get("exit2_guidance"),
            "intact_strong": intact_strong,
            "single_readable": single_readable,
            "recomp_positive": recomp_positive,
            "paired_intact_minus_oracle": paired_intact_minus_oracle,
            "hop1_orig_accuracy": {
                "hits": hop1_readout["orig"]["hits"],
                "total": hop1_readout["orig"]["total"],
                "rate": hop1_readout["orig"]["rate"],
            },
            "hop1_perm_accuracy": {
                "hits": hop1_readout["perm"]["hits"],
                "total": hop1_readout["perm"]["total"],
                "rate": hop1_readout["perm"]["rate"],
            },
        },
        "conditional_on_h1_correct": conditional_h1,
        "recomp_probes": recomp_probes,
        "diagnostics": diagnostics,
        "hop1_readout": hop1_readout,
        "integrity": integrity,
        "recon_meta": recon_meta,
    }
