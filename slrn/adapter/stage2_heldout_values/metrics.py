"""Paired background bootstrap recount, validity preconditions and V1 decision."""

import numpy as np

from ..bench import require
from .protocol import ARMS

DRAWS = 100_000
BOOTSTRAP_SEED = 154
PRIMARY_TAIL = 0.05 / 2
PASS_UNSEEN_FLOOR = 60.0
PASS_DELTA_FLOOR = -10.0
PARTIAL_UNSEEN_FLOOR = 30.0
CLOSED_COMPETENCE_FLOOR = 70.0
SHUFFLED_CEILING = 2.0


def weights(n, draws=DRAWS, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    w = np.empty((draws, n), dtype=float)
    for start in range(0, draws, 1000):
        a = w[start : start + 1000]
        ids = rng.integers(0, n, size=a.shape, dtype=np.int32)
        ids += np.arange(len(a), dtype=np.int32)[:, None] * n
        a[:] = np.bincount(ids.ravel(), minlength=a.size).reshape(a.shape)
    return w


def summarize_masked(values, mask, w, *, lower_tail=None):
    sizes = mask.sum(1).astype(float)
    totals = w @ sizes
    valid = totals > 0
    sums = np.where(mask, values, 0.0).sum(1)
    samples = (w @ sums)[valid] / totals[valid]
    out = {
        "mean": float(sums.sum() / sizes.sum()) if sizes.sum() else None,
        "ci95": np.quantile(samples, [0.025, 0.975], method="linear").tolist()
        if len(samples)
        else None,
        "undefined": int((~valid).sum()),
    }
    if lower_tail is not None:
        require(valid.all(), "empty primary bootstrap draw")
        out["lower"] = float(np.quantile(samples, lower_tail, method="linear"))
    return out


def summarize_did(open_arr, closed_arr, unseen_mask, seen_mask, w):
    def rate_samples(arr, mask):
        sizes = mask.sum(1).astype(float)
        totals = w @ sizes
        require((totals > 0).all(), "empty DiD draw")
        sums = np.where(mask, arr, 0.0).sum(1)
        return sums.sum() / sizes.sum(), (w @ sums) / totals

    o_u_m, o_u = rate_samples(open_arr, unseen_mask)
    o_s_m, o_s = rate_samples(open_arr, seen_mask)
    c_u_m, c_u = rate_samples(closed_arr, unseen_mask)
    c_s_m, c_s = rate_samples(closed_arr, seen_mask)
    did_samples = (o_u - o_s) - (c_u - c_s)
    return {
        "mean": float((o_u_m - o_s_m) - (c_u_m - c_s_m)),
        "ci95": np.quantile(did_samples, [0.025, 0.975], method="linear").tolist(),
        "open_unseen_minus_seen": float(o_u_m - o_s_m),
        "closed_unseen_minus_seen": float(c_u_m - c_s_m),
    }


def attraction(top, y, mask, seen_tokens, unseen_tokens):
    errs = (top != y) & mask
    total_err = int(errs.sum())
    if not total_err:
        return {
            "errors": 0,
            "in_seen": 0,
            "in_unseen": 0,
            "other": 0,
            "seen_fraction": None,
            "unseen_fraction": None,
            "other_fraction": None,
        }
    pred = top[errs]
    in_seen = int(np.isin(pred, seen_tokens).sum())
    in_unseen = int(np.isin(pred, unseen_tokens).sum())
    other = total_err - in_seen - in_unseen
    return {
        "errors": total_err,
        "in_seen": in_seen,
        "in_unseen": in_unseen,
        "other": other,
        "seen_fraction": float(in_seen / total_err),
        "unseen_fraction": float(in_unseen / total_err),
        "other_fraction": float(other / total_err),
    }


def recount(
    a,
    seen_tokens,
    unseen_tokens,
    *,
    train_exact,
    bypass_exact,
    bulk_parity_exact,
    draws=DRAWS,
):
    y = a["y"]
    t = a["target"]
    sel = a["selected"]
    ties = a["ties"]
    unseen = a["unseen"].astype(bool)
    seen = ~unseen
    q = t // 4
    require(
        y.shape == t.shape == sel.shape == ties.shape == unseen.shape
        and y.ndim == 2
        and y.shape[1] == 8
        and (unseen.sum(1) == 4).all()
        and (seen.sum(1) == 4).all()
        and all(((q == k).sum(1) == 2).all() for k in range(4)),
        "dev layout drift",
    )
    dev_exact = bool((sel == t).all() and not ties.any())
    dev_address = {
        "hits": int((sel == t).sum()),
        "total": int(sel.size),
        "ties": int(ties.sum()),
        "exact": dev_exact,
    }
    w = weights(len(y), draws)
    seen_arr = np.asarray(seen_tokens, dtype=y.dtype)
    unseen_arr = np.asarray(unseen_tokens, dtype=y.dtype)

    clean_hit = {}
    clean_ce = {}
    shuf_hit = {}
    shuf_ce = {}
    for arm in ARMS:
        clean_hit[arm] = (a[f"{arm}/clean/top"] == y).astype(float) * 100.0
        clean_ce[arm] = a[f"{arm}/clean/ce"].astype(float)
        shuf_hit[arm] = (a[f"{arm}/shuffled/top"] == y).astype(float) * 100.0
        shuf_ce[arm] = a[f"{arm}/shuffled/ce"].astype(float)

    subsets = {
        "all": np.ones_like(unseen),
        "seen": seen,
        "unseen": unseen,
        **{f"quarter{k + 1}_seen": (q == k) & seen for k in range(4)},
        **{f"quarter{k + 1}_unseen": (q == k) & unseen for k in range(4)},
    }

    arms_report = {}
    for arm in ARMS:
        rows = {}
        for name, mask in subsets.items():
            lower_tail = PRIMARY_TAIL if (arm == "COMMON-OPEN" and name == "unseen") else None
            rows[name] = {
                "total": int(mask.sum()),
                "hits": int(((clean_hit[arm] > 0) & mask).sum()),
                "acc": summarize_masked(clean_hit[arm], mask, w, lower_tail=lower_tail),
                "nll": summarize_masked(clean_ce[arm], mask, w),
                "shuffled_hits": int(((shuf_hit[arm] > 0) & mask).sum()),
                "shuffled_acc": summarize_masked(shuf_hit[arm], mask, w),
                "shuffled_nll": summarize_masked(shuf_ce[arm], mask, w),
            }
        arms_report[arm] = {
            "subsets": rows,
            "attraction_unseen": attraction(
                a[f"{arm}/clean/top"], y, unseen, seen_arr, unseen_arr
            ),
            "attraction_seen": attraction(a[f"{arm}/clean/top"], y, seen, seen_arr, unseen_arr),
            "mean_relative": float(a[f"{arm}/clean/relative"].mean()),
        }

    families = {}
    for fam in ("COMMON", "STOCK"):
        op, cl = f"{fam}-OPEN", f"{fam}-CLOSED"
        delta_unseen = summarize_masked(
            clean_hit[op] - clean_hit[cl],
            unseen,
            w,
            lower_tail=PRIMARY_TAIL if fam == "COMMON" else None,
        )
        delta_seen = summarize_masked(clean_hit[op] - clean_hit[cl], seen, w)
        nll_delta_unseen = summarize_masked(clean_ce[op] - clean_ce[cl], unseen, w)
        nll_delta_seen = summarize_masked(clean_ce[op] - clean_ce[cl], seen, w)
        did = summarize_did(clean_hit[op], clean_hit[cl], unseen, seen, w)
        families[fam] = {
            "delta_unseen_pp": delta_unseen,
            "delta_seen_pp": delta_seen,
            "nll_delta_unseen": nll_delta_unseen,
            "nll_delta_seen": nll_delta_seen,
            "did_pp": did,
        }

    shuf_open = arms_report["COMMON-OPEN"]["subsets"]["all"]["shuffled_acc"]["mean"]
    shuf_closed = arms_report["COMMON-CLOSED"]["subsets"]["all"]["shuffled_acc"]["mean"]
    closed_unseen_mean = arms_report["COMMON-CLOSED"]["subsets"]["unseen"]["acc"]["mean"]

    preconditions = {
        "train_exact": bool(train_exact),
        "dev_exact": dev_exact,
        "bypass_exact": bool(bypass_exact),
        "bulk_parity_exact": bool(bulk_parity_exact),
        "shuffled_collapsed": bool(
            shuf_open < SHUFFLED_CEILING and shuf_closed < SHUFFLED_CEILING
        ),
        "closed_competent": bool(closed_unseen_mean >= CLOSED_COMPETENCE_FLOOR),
    }
    failed_preconditions = [k for k, ok in preconditions.items() if not ok]

    open_unseen = arms_report["COMMON-OPEN"]["subsets"]["unseen"]["acc"]
    delta_unseen = families["COMMON"]["delta_unseen_pp"]
    stock_open_unseen = arms_report["STOCK-OPEN"]["subsets"]["unseen"]["acc"]["mean"]

    if failed_preconditions:
        verdict = "inconclusive"
        next_action = "diagnose failed validity precondition"
    elif (
        open_unseen["lower"] >= PASS_UNSEEN_FLOOR
        and delta_unseen["lower"] > PASS_DELTA_FLOOR
    ):
        verdict = "PASS"
        next_action = "general latent decoder supported; proceed to V2 after review"
    elif open_unseen["lower"] >= PARTIAL_UNSEEN_FLOOR:
        verdict = "PARTIAL"
        next_action = "closed-set bias present; review before scaling L"
    else:
        verdict = "FAIL"
        next_action = "stop scaling the L linear readout and report"

    decision = {
        "verdict": verdict,
        "next_action": next_action,
        "preconditions": preconditions,
        "failed_preconditions": failed_preconditions,
        "primary": {
            "open_unseen_acc": open_unseen,
            "closed_unseen_acc": arms_report["COMMON-CLOSED"]["subsets"]["unseen"]["acc"],
            "delta_unseen_pp": delta_unseen,
            "thresholds": {
                "pass_unseen_lower": PASS_UNSEEN_FLOOR,
                "pass_delta_lower": PASS_DELTA_FLOOR,
                "partial_unseen_lower": PARTIAL_UNSEEN_FLOOR,
                "closed_competence": CLOSED_COMPETENCE_FLOOR,
                "shuffled_ceiling": SHUFFLED_CEILING,
                "tail": PRIMARY_TAIL,
            },
        },
        "descriptive_stock_leakage_flag": bool(
            verdict == "PASS" and stock_open_unseen < PARTIAL_UNSEEN_FLOOR
        ),
    }

    return {
        "decision": decision,
        "address": dev_address,
        "arms": arms_report,
        "families": families,
        "draws": draws,
        "tail": PRIMARY_TAIL,
        "predictions": len(ARMS) * 2 * int(y.size),
    }
