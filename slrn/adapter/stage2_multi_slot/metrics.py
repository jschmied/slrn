"""Whole-bank bootstrap, exact Clopper-Pearson collateral bound, winner rule and conditional semantics."""

import numpy as np
from scipy.stats import beta

from ..bench import require
from ..stage2_slot_patch.metrics import counts
from .protocol import (
    ALL_ARMS,
    BOOTSTRAP_SEED,
    CLUSTER_COUNTS,
    LETTERS,
    PRIMARY_ARMS,
    WRONG_ARMS,
)

TAIL = 0.05 / 2
COPY_FLOOR = 0.80
PARTIAL_SUB_FLOOR = 0.70
VS_ORACLE_MIN = -0.15
BANK_COLLATERAL_MAX = 0.05
PARTIAL_BANK_COLLATERAL_MAX = 0.15
WRONG_MAX = 0.05


def draws(n_banks=72, n_draws=200000):
    return np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, n_banks, size=(n_draws, n_banks), dtype=np.int64
    )


def clopper_pearson_upper(k_events, n_trials, alpha=TAIL):
    """Exact one-sided (1 - alpha) Clopper-Pearson upper bound for k_events / n_trials."""
    require(0 <= k_events <= n_trials and n_trials > 0, "invalid binomial counts")
    if k_events == n_trials:
        return 1.0
    return float(beta.ppf(1.0 - alpha, k_events + 1, n_trials - k_events))


def intervals(index, n_banks=72):
    weights = np.zeros((len(index), n_banks), dtype=np.float32)
    np.add.at(weights, (np.arange(len(index))[:, None], index), 1)
    cache = {}

    def _samples(x):
        key = x.tobytes()
        if key not in cache:
            cache[key] = (weights @ x.astype(np.float32)).astype(float) / n_banks
        return cache[key]

    def lower(x):
        return float(np.quantile(_samples(x), TAIL, method="linear"))

    def upper(x):
        return float(np.quantile(_samples(x), 1.0 - TAIL, method="linear"))

    def ci95(x):
        return np.quantile(_samples(x), [0.025, 0.975], method="linear").tolist()

    return lower, upper, ci95


def check_batch_scores(batch, a, candidates):
    rows = batch["rows"]
    n = len(rows)
    gold = np.asarray([r["gold"] for r in rows], dtype=np.int64)
    ids = np.asarray(candidates, dtype=np.int64)
    require(
        np.array_equal(a["gold"], gold) and all(np.isfinite(v).all() for v in a.values()),
        "target or finite",
    )
    z = a["candidate"]
    require(z.shape == (n, len(ids)) and np.isin(gold, ids).all(), "candidate matrix")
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
        "rival or tie count",
    )
    for key, v in (
        ("top", top),
        ("top_logit", high),
        ("forced", forced),
        ("forced_ties", ties.sum(1)),
        ("margin", good - other),
        ("forced_margin", good - rival),
        ("nll", lse - good),
    ):
        require(np.array_equal(v, a[key]), "logit recount " + key)


def _extract_row_table(panel, arm_batches):
    records = []
    for batch in panel["batches"]:
        bid = batch["id"]
        cand = panel["candidates"][batch["cand_key"]]
        a = arm_batches[bid]
        check_batch_scores(batch, a, cand)
        for i, row in enumerate(batch["rows"]):
            records.append(
                {
                    "block": row["block"],
                    "k": row["k"],
                    "task": row["task"],
                    "cluster": row["cluster"],
                    "stage": row["stage"],
                    "role": row["role"],
                    "slot_q": row["slot_q"],
                    "answer": row["answer"],
                    "gold": int(row["gold"]),
                    "top": int(a["top"][i]),
                    "hit": bool(a["top"][i] == row["gold"]),
                    "forced_hit": bool(a["forced"][i] == row["gold"]),
                    "nll": float(a["nll"][i]),
                }
            )
    return records


def summarize_copy_k(records, k):
    """Compute copy storage, strict target substitution, permutation and bank/slot collateral for K."""
    n_banks = CLUSTER_COUNTS[f"k{k}"]
    init_by_key = {}
    edit_by_key = {}
    perm_buckets = [[] for _ in range(n_banks)]
    init_buckets = [[] for _ in range(n_banks)]
    pos_init = {sq: [] for sq in range(k)}
    pos_perm = {sq: [] for sq in range(k)}

    for r in records:
        if r["block"] != "primary" or r["k"] != k or r["task"] != "copy":
            continue
        c = r["cluster"]
        sq = r["slot_q"]
        if r["stage"] == "init":
            init_by_key[(c, sq)] = r
            init_buckets[c].append(1.0 if r["hit"] else 0.0)
            pos_init[sq].append(r["hit"])
        elif r["stage"] == "edit":
            edit_by_key[(c, sq)] = r
        elif r["stage"] == "perm":
            perm_buckets[c].append(1.0 if r["hit"] else 0.0)
            pos_perm[sq].append(r["hit"])

    require(
        len(init_by_key) == len(edit_by_key) == n_banks * k
        and all(len(b) == k for b in init_buckets)
        and all(len(b) == k for b in perm_buckets),
        f"copy coverage drift k={k}",
    )

    sub_target = np.zeros(n_banks, dtype=np.float64)
    bank_any_flip = np.zeros(n_banks, dtype=np.float64)
    bank_c2w = np.zeros(n_banks, dtype=np.float64)
    slot_any_buckets = [[] for _ in range(n_banks)]
    slot_c2w_buckets = [[] for _ in range(n_banks)]
    pos_col_any = {sq: [] for sq in range(k)}
    total_slot_any = 0
    total_slot_c2w = 0
    total_col_slots = 0

    for (c, sq), r0 in sorted(init_by_key.items()):
        r1 = edit_by_key[(c, sq)]
        if r0["role"] == "target":
            require(r1["role"] == "target" and r0["gold"] != r1["gold"], f"target unchanged k={k}")
            sub_target[c] = 1.0 if (r0["hit"] and r1["hit"]) else 0.0
        else:
            require(r0["role"] == r1["role"] == "collateral" and r0["gold"] == r1["gold"], "collateral gold drift")
            any_flip = r1["top"] != r0["top"]
            c2w = r0["hit"] and (not r1["hit"])
            total_col_slots += 1
            if any_flip:
                bank_any_flip[c] = 1.0
                total_slot_any += 1
            if c2w:
                bank_c2w[c] = 1.0
                total_slot_c2w += 1
            slot_any_buckets[c].append(1.0 if any_flip else 0.0)
            slot_c2w_buckets[c].append(1.0 if c2w else 0.0)
            pos_col_any[sq].append(any_flip)

    rates = {
        "init_copy": np.asarray([float(np.mean(b)) for b in init_buckets], dtype=np.float64),
        "sub_target_switch": sub_target,
        "perm_copy": np.asarray([float(np.mean(b)) for b in perm_buckets], dtype=np.float64),
        "bank_any_flip": bank_any_flip,
        "slot_any_flip": np.asarray([float(np.mean(b)) for b in slot_any_buckets], dtype=np.float64),
        "slot_c2w": np.asarray([float(np.mean(b)) for b in slot_c2w_buckets], dtype=np.float64),
    }

    per_slot = {}
    for sq in range(k):
        per_slot[f"Slot_{LETTERS[sq]}"] = {
            "init_copy": counts(np.asarray(pos_init[sq], dtype=bool)),
            "perm_copy": counts(np.asarray(pos_perm[sq], dtype=bool)),
            "collateral_any_flip": counts(np.asarray(pos_col_any[sq], dtype=bool)),
        }

    bank_flip_k = int(bank_any_flip.sum())
    bank_c2w_k = int(bank_c2w.sum())
    summary = {
        "n_banks": n_banks,
        "init_copy": {
            "rate": float(rates["init_copy"].mean()),
            "hits": int(sum(sum(pos_init[sq]) for sq in range(k))),
            "total": n_banks * k,
        },
        "sub_target_switch": {
            "rate": float(sub_target.mean()),
            "hits": int(sub_target.sum()),
            "total": n_banks,
        },
        "perm_copy": {
            "rate": float(rates["perm_copy"].mean()),
            "hits": int(sum(sum(pos_perm[sq]) for sq in range(k))),
            "total": n_banks * k,
        },
        "collateral": {
            "bank_any_flip": {
                "flips": bank_flip_k,
                "total_banks": n_banks,
                "rate": bank_flip_k / n_banks,
                "exact_upper_975": clopper_pearson_upper(bank_flip_k, n_banks, TAIL),
            },
            "slot_any_flip": {
                "flips": total_slot_any,
                "total_slots": total_col_slots,
                "rate": total_slot_any / total_col_slots,
            },
            "slot_correct_to_wrong": {
                "flips": total_slot_c2w,
                "total_slots": total_col_slots,
                "rate": total_slot_c2w / total_col_slots,
                "banks_affected": bank_c2w_k,
                "total_banks": n_banks,
            },
        },
        "per_slot_position": per_slot,
    }
    return summary, rates


def _find_confusion(records, tokens):
    letter_tok = {tokens[l]: l for l in LETTERS[:4]}
    table = {g: {p: 0 for p in (*LETTERS[:4], "other")} for g in LETTERS[:4]}
    for r in records:
        if r["block"] == "primary" and r["k"] == 4 and r["task"] == "find_by_category" and r["stage"] == "init":
            g = r["answer"]
            p = letter_tok.get(r["top"], "other")
            table[g][p] += 1
    return table


def _conditional_semantics(all_records_by_arm, pred, *, paired_edit_pred=None):
    """Evaluate descriptive semantic rows overall and on the same frozen T-correct mask across all arms."""
    t_rows = [r for r in all_records_by_arm["T"] if pred(r)]
    n = len(t_rows)
    require(n > 0, "empty semantic slice")
    t_hits = [r["hit"] for r in t_rows]

    by_label = {}
    by_cluster = {}
    for r in t_rows:
        by_label.setdefault(r["answer"], []).append(r["hit"])
        by_cluster.setdefault(r["cluster"], []).append(r["hit"])

    coverage = {
        "t_hits": int(sum(t_hits)),
        "total": n,
        "rate": float(sum(t_hits) / n),
        "by_label": {
            lbl: {"hits": int(sum(v)), "total": len(v), "rate": float(sum(v) / len(v))}
            for lbl, v in sorted(by_label.items())
        },
        "clusters_with_any_t_hit": int(sum(any(v) for v in by_cluster.values())),
        "clusters_all_t_hit": int(sum(all(v) for v in by_cluster.values())),
        "total_clusters": len(by_cluster),
    }

    arms_out = {}
    for arm, recs in all_records_by_arm.items():
        rows = [r for r in recs if pred(r)]
        require(len(rows) == n, f"semantic length mismatch {arm}")
        a_hits = [r["hit"] for r in rows]
        a_forced = [r["forced_hit"] for r in rows]
        t_hit_idx = [i for i, ok in enumerate(t_hits) if ok]
        t_miss_idx = [i for i, ok in enumerate(t_hits) if not ok]
        retained = sum(a_hits[i] for i in t_hit_idx)
        losses = len(t_hit_idx) - retained
        recoveries = sum(a_hits[i] for i in t_miss_idx)
        arms_out[arm] = {
            "overall": {"hits": int(sum(a_hits)), "total": n, "rate": float(sum(a_hits) / n)},
            "forced": {"hits": int(sum(a_forced)), "total": n, "rate": float(sum(a_forced) / n)},
            "on_t_hits": (
                {"hits": int(retained), "total": len(t_hit_idx), "rate": float(retained / len(t_hit_idx))}
                if t_hit_idx
                else None
            ),
            "losses_on_t_hits": (
                {"count": int(losses), "total": len(t_hit_idx), "rate": float(losses / len(t_hit_idx))}
                if t_hit_idx
                else None
            ),
            "recoveries_on_t_misses": (
                {"count": int(recoveries), "total": len(t_miss_idx), "rate": float(recoveries / len(t_miss_idx))}
                if t_miss_idx
                else None
            ),
        }

    result = {"t_coverage": coverage, "arms": arms_out}

    if paired_edit_pred is not None:
        t_edit_rows = [r for r in all_records_by_arm["T"] if paired_edit_pred(r)]
        t_init_map = {(r["cluster"], r["slot_q"]): r for r in t_rows}
        t_edit_map = {(r["cluster"], r["slot_q"]): r for r in t_edit_rows}
        keys = sorted(set(t_init_map) & set(t_edit_map))
        require(len(keys) > 0, "empty semantic edit pairs")
        both_t_keys = [k for k in keys if t_init_map[k]["hit"] and t_edit_map[k]["hit"]]
        pair_arms = {}
        for arm, recs in all_records_by_arm.items():
            i_map = {(r["cluster"], r["slot_q"]): r for r in recs if pred(r)}
            e_map = {(r["cluster"], r["slot_q"]): r for r in recs if paired_edit_pred(r)}
            both_all = sum(1 for k in keys if i_map[k]["hit"] and e_map[k]["hit"])
            if both_t_keys:
                both_ret = sum(1 for k in both_t_keys if i_map[k]["hit"] and e_map[k]["hit"])
                cond = {"hits": int(both_ret), "total": len(both_t_keys), "rate": float(both_ret / len(both_t_keys))}
            else:
                cond = None
            pair_arms[arm] = {
                "overall_both_endpoints": {"hits": int(both_all), "total": len(keys), "rate": float(both_all / len(keys))},
                "retained_on_both_t_correct": cond,
            }
        result["edit_pairs"] = {
            "both_t_correct": len(both_t_keys),
            "total_pairs": len(keys),
            "rate": float(len(both_t_keys) / len(keys)),
            "defined": len(both_t_keys) > 0,
            "arms": pair_arms,
        }
    return result


def screen_text(panel, text_data, index72):
    """Stage 1 pre-patch T/N copy gate on K=4 (72 banks, alpha = 0.05/2)."""
    require(set(text_data) >= {"T", "N"}, "missing T or N in text screen")
    t_rec = _extract_row_table(panel, text_data["T"])
    n_rec = _extract_row_table(panel, text_data["N"])
    t_sum, t_rates = summarize_copy_k(t_rec, 4)
    _, n_rates = summarize_copy_k(n_rec, 4)
    lower, _, _ = intervals(index72, CLUSTER_COUNTS["k4"])

    checks = {}
    for metric in ("init_copy", "sub_target_switch", "perm_copy"):
        x = t_rates[metric]
        gain = x - n_rates[metric]
        lb = lower(x)
        gain_lb = lower(gain)
        checks[metric] = {
            "rate": float(x.mean()),
            "lower": lb,
            "minimum": COPY_FLOOR,
            "neutral_rate": float(n_rates[metric].mean()),
            "gain": float(gain.mean()),
            "gain_lower": gain_lb,
            "passed": (lb >= COPY_FLOOR) and (gain_lb > 0.0),
        }
    passed = all(c["passed"] for c in checks.values())
    return {
        "checks": checks,
        "passed": passed,
        "missed": [k for k, v in checks.items() if not v["passed"]],
        "t_k4_copy": t_sum,
    }


def _primary_arm_eval(arm, k4_rates, k4_summaries, lower):
    r = k4_rates[arm]
    oracle = k4_rates["ORACLE-U"]
    neutral = k4_rates["N"]

    checks = {}
    for metric in ("init_copy", "sub_target_switch", "perm_copy"):
        lb = lower(r[metric])
        vo = r[metric] - oracle[metric]
        vo_lb = lower(vo)
        gain_n = r[metric] - neutral[metric]
        gain_n_lb = lower(gain_n)
        passed = (lb >= COPY_FLOOR) and (vo_lb > VS_ORACLE_MIN) and (gain_n_lb > 0.0)
        checks[metric] = {
            "rate": float(r[metric].mean()),
            "lower": lb,
            "minimum": COPY_FLOOR,
            "gain_vs_neutral_lower": gain_n_lb,
            "vs_oracle": float(vo.mean()),
            "vs_oracle_lower": vo_lb,
            "passed": passed,
        }

    col = k4_summaries[arm]["collateral"]
    exact_ub = col["bank_any_flip"]["exact_upper_975"]
    collateral = {
        **col,
        "maximum": BANK_COLLATERAL_MAX,
        "passed": exact_ub < BANK_COLLATERAL_MAX,
    }

    passed = all(c["passed"] for c in checks.values()) and collateral["passed"]
    partial = (
        checks["init_copy"]["lower"] >= COPY_FLOOR
        and checks["sub_target_switch"]["lower"] >= PARTIAL_SUB_FLOOR
        and checks["perm_copy"]["lower"] >= PARTIAL_SUB_FLOOR
        and exact_ub < PARTIAL_BANK_COLLATERAL_MAX
    )
    return {
        "checks": checks,
        "collateral": collateral,
        "passed": passed,
        "partial": partial,
    }


def _paired_summary(a_rates, b_rates, ci95):
    keys = ("init_copy", "sub_target_switch", "perm_copy", "bank_any_flip", "slot_any_flip")
    out = {}
    for key in keys:
        delta = a_rates[key] - b_rates[key]
        out[key] = {"rate": float(delta.mean()), "ci95": ci95(delta)}
    return out


def decide(screen, preconditions, primary_gates, recon_vs_direct=None):
    if not screen["passed"]:
        return {
            "interpretation": "text_miss",
            "winner": None,
            "failed_preconditions": [],
            "passing_arms": [],
            "partial_arms": [],
            "decision": "stop_for_review",
            "scope": "frozen multi-slot copy storage, permutation and single-slot substitution at block 10",
        }
    failed_pre = [k for k, v in preconditions.items() if not v["passed"]]
    passing = [a for a in PRIMARY_ARMS if primary_gates[a]["passed"]]
    partial = [a for a in PRIMARY_ARMS if primary_gates[a]["partial"]]

    winner = None
    if failed_pre:
        verdict = "inconclusive"
    elif passing:
        verdict = "PASS"
        if len(passing) == 1:
            winner = passing[0]
        else:
            # Predeclared winner rule: prefer RES-RECON-FROZEN only if paired 95% CI lb > 0 on copy/sub/perm
            # without increasing bank_any_flip; otherwise prefer 0-param RES-DIRECT.
            recon_flips = primary_gates["RES-RECON-FROZEN"]["collateral"]["bank_any_flip"]["flips"]
            direct_flips = primary_gates["RES-DIRECT"]["collateral"]["bank_any_flip"]["flips"]
            strict_gain = any(
                recon_vs_direct[m]["ci95"][0] > 0.0 for m in ("init_copy", "sub_target_switch", "perm_copy")
            )
            winner = "RES-RECON-FROZEN" if (strict_gain and recon_flips <= direct_flips) else "RES-DIRECT"
    elif partial:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    return {
        "interpretation": verdict,
        "winner": winner,
        "failed_preconditions": failed_pre,
        "passing_arms": passing,
        "partial_arms": partial,
        "decision": "stop_for_review",
        "scope": "frozen multi-slot copy storage, permutation and single-slot substitution at block 10",
    }


def recount_full(panel, data, index72, *, screen, recon_meta, self_patch_identity):
    require(set(data) == set(ALL_ARMS), "incomplete arm coverage")
    require(screen["passed"], "patch recount after text miss")

    records_by_arm = {arm: _extract_row_table(panel, data[arm]) for arm in ALL_ARMS}
    copy_summaries = {4: {}, 2: {}, 8: {}}
    copy_rates = {4: {}, 2: {}, 8: {}}
    for arm in ALL_ARMS:
        for k in (4, 2, 8):
            copy_summaries[k][arm], copy_rates[k][arm] = summarize_copy_k(records_by_arm[arm], k)

    lower, _, ci95 = intervals(index72, CLUSTER_COUNTS["k4"])
    k4_rates = copy_rates[4]
    audit = panel["audit"]

    inputs_ok = bool(
        audit.get("n_primary_nouns") == 120
        and audit.get("n_new_nouns") == 32
        and audit.get("overlap_primary_step2_train") == 0
        and audit.get("overlap_new_step1") == 0
        and audit.get("overlap_new_step2_train") == 0
        and audit.get("overlap_new_codex_b") == 0
        and audit.get("single_token_verified") is True
    )
    oracle_checks = {
        m: {
            "rate": float(k4_rates["ORACLE-U"][m].mean()),
            "lower": lower(k4_rates["ORACLE-U"][m]),
            "passed": lower(k4_rates["ORACLE-U"][m]) >= COPY_FLOOR,
        }
        for m in ("init_copy", "sub_target_switch", "perm_copy")
    }
    wrong_checks = {}
    for w_arm in WRONG_ARMS:
        r = float(k4_rates[w_arm]["init_copy"].mean())
        wrong_checks[w_arm] = {"init_copy_rate": r, "maximum": WRONG_MAX, "passed": r < WRONG_MAX}

    preconditions = {
        "inputs_valid": {"passed": inputs_ok, "audit": audit},
        "recon_weights_pin": {
            "passed": bool(recon_meta.get("pin_verified") is True),
            "details": recon_meta,
        },
        "self_patch_identity": {
            "passed": bool(self_patch_identity.get("all_passed") is True),
            "details": self_patch_identity,
        },
        "oracle_u_gate": {
            "passed": all(v["passed"] for v in oracle_checks.values()),
            "checks": oracle_checks,
        },
        "wrong_donor_collapse": {
            "passed": all(v["passed"] for v in wrong_checks.values()),
            "arms": wrong_checks,
        },
    }

    primary_gates = {
        arm: _primary_arm_eval(arm, k4_rates, copy_summaries[4], lower) for arm in PRIMARY_ARMS
    }

    differences = {
        "RES-RECON-FROZEN_minus_RES-DIRECT": _paired_summary(
            k4_rates["RES-RECON-FROZEN"], k4_rates["RES-DIRECT"], ci95
        ),
        "RES-DIRECT_minus_ORACLE-U": _paired_summary(
            k4_rates["RES-DIRECT"], k4_rates["ORACLE-U"], ci95
        ),
        "RES-RECON-FROZEN_minus_ORACLE-U": _paired_summary(
            k4_rates["RES-RECON-FROZEN"], k4_rates["ORACLE-U"], ci95
        ),
    }

    # Strictly descriptive semantic arms (overall + frozen T-correct conditional retention).
    descriptive_semantics = {
        "k4_category": _conditional_semantics(
            records_by_arm,
            lambda r: r["block"] == "primary" and r["k"] == 4 and r["task"] == "category" and r["stage"] == "init",
            paired_edit_pred=lambda r: r["block"] == "primary" and r["k"] == 4 and r["task"] == "category" and r["stage"] == "edit",
        ),
        "k4_find_by_category": {
            **_conditional_semantics(
                records_by_arm,
                lambda r: r["block"] == "primary" and r["k"] == 4 and r["task"] == "find_by_category" and r["stage"] == "init",
            ),
            "confusion": {
                arm: _find_confusion(records_by_arm[arm], panel["tokens"]) for arm in ALL_ARMS
            },
        },
        "k4_same_category": _conditional_semantics(
            records_by_arm,
            lambda r: r["block"] == "primary" and r["k"] == 4 and r["task"] == "same_category" and r["stage"] == "init",
            paired_edit_pred=lambda r: r["block"] == "primary" and r["k"] == 4 and r["task"] == "same_category" and r["stage"] == "edit",
        ),
        "k2_category": _conditional_semantics(
            records_by_arm,
            lambda r: r["block"] == "primary" and r["k"] == 2 and r["task"] == "category" and r["stage"] == "init",
            paired_edit_pred=lambda r: r["block"] == "primary" and r["k"] == 2 and r["task"] == "category" and r["stage"] == "edit",
        ),
        "k8_category": _conditional_semantics(
            records_by_arm,
            lambda r: r["block"] == "primary" and r["k"] == 8 and r["task"] == "category" and r["stage"] == "init",
            paired_edit_pred=lambda r: r["block"] == "primary" and r["k"] == 8 and r["task"] == "category" and r["stage"] == "edit",
        ),
        "block_d_copy": _conditional_semantics(
            records_by_arm,
            lambda r: r["block"] == "new_k4" and r["task"] == "copy",
        ),
        "block_d_category": _conditional_semantics(
            records_by_arm,
            lambda r: r["block"] == "new_k4" and r["task"] == "category",
        ),
    }

    verdict = decide(
        screen,
        preconditions,
        primary_gates,
        recon_vs_direct=differences["RES-RECON-FROZEN_minus_RES-DIRECT"],
    )
    return {
        **verdict,
        "screen": screen,
        "preconditions": preconditions,
        "primary_gates": primary_gates,
        "k4_copy": copy_summaries[4],
        "k2_copy": copy_summaries[2],
        "k8_copy": copy_summaries[8],
        "descriptive_semantics": descriptive_semantics,
        "differences": differences,
    }
