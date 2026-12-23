"""Whole-pair bootstrap recount, validity preconditions and exhaustive Step 2 decision."""

import numpy as np

from ..bench import require
from ..stage2_semantic_slot.metrics import summarize
from .protocol import (
    ALL_ARMS,
    BOOTSTRAP_SEED,
    DEPTH10_ARMS,
    DEPTH14_ARMS,
    PRIMARY_ARMS,
    WRONG_ARMS,
)

TAIL = 0.05 / 4
METRIC_ORDER = ("category", "copy", "all_four")
TEXT_LIMITS = {
    "category": 0.80,
    "copy": 0.80,
    "all_four": 0.50,
    "category_gain": 0.0,
    "copy_gain": 0.0,
}
ORACLE_MIN = 0.70
WRONG_MAX = 0.05
PASS_CATEGORY_MIN = 0.80
PASS_COPY_MIN = 0.80
PASS_ALL_FOUR_MIN = 0.70
PASS_VS_ORACLE_MIN = -0.15
PASS_VS_CE_MIN = 0.20
PARTIAL_ALL_FOUR_MIN = 0.40
PARTIAL_VS_CE_MIN = 0.0


def draws(n_draws=200000):
    return np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, 60, size=(n_draws, 60), dtype=np.int64
    )


def intervals(index):
    weights = np.zeros((len(index), 60), dtype=np.float32)
    np.add.at(weights, (np.arange(len(index))[:, None], index), 1)
    cache = {}

    def interval(x, contrast=False):
        key = (contrast, x.tobytes())
        if key not in cache:
            samples = (weights @ x.astype(np.float32)).astype(float) / 60
            q = [0.025, 0.975] if contrast else TAIL
            cache[key] = np.quantile(samples, q, method="linear").tolist()
        return cache[key]

    return interval


def _ordered_rates(rate_dict):
    return {k: float(rate_dict[k].mean()) for k in METRIC_ORDER}


def _text_gate(t_rates, n_rates, interval):
    values = {
        "category": t_rates["category"],
        "copy": t_rates["copy"],
        "all_four": t_rates["all_four"],
        "category_gain": t_rates["category"] - n_rates["category"],
        "copy_gain": t_rates["copy"] - n_rates["copy"],
    }
    checks = {}
    for key, floor in TEXT_LIMITS.items():
        x = values[key]
        low = interval(x)
        passed = low > floor if key.endswith("_gain") else low >= floor
        checks[key] = {"rate": float(x.mean()), "lower": low, "minimum": floor, "passed": passed}
    failed = [k for k, v in checks.items() if not v["passed"]]
    return {"checks": checks, "failed": failed, "passed": not failed}


def _primary_eval(arm, rates, interval):
    r = rates[arm]
    oracle = rates["ORACLE-U"]["all_four"]
    ce = rates["CE-BASELINE"]["all_four"]
    vs_oracle = r["all_four"] - oracle
    vs_ce = r["all_four"] - ce

    cat_lb = interval(r["category"])
    copy_lb = interval(r["copy"])
    af_lb = interval(r["all_four"])
    vo_lb = interval(vs_oracle)
    vce_lb = interval(vs_ce)

    checks = {
        "category": {
            "rate": float(r["category"].mean()),
            "lower": cat_lb,
            "minimum": PASS_CATEGORY_MIN,
            "passed": cat_lb >= PASS_CATEGORY_MIN,
        },
        "copy": {
            "rate": float(r["copy"].mean()),
            "lower": copy_lb,
            "minimum": PASS_COPY_MIN,
            "passed": copy_lb >= PASS_COPY_MIN,
        },
        "all_four": {
            "rate": float(r["all_four"].mean()),
            "lower": af_lb,
            "minimum": PASS_ALL_FOUR_MIN,
            "passed": af_lb >= PASS_ALL_FOUR_MIN,
        },
        "all_four_minus_oracle_u": {
            "rate": float(vs_oracle.mean()),
            "lower": vo_lb,
            "minimum": PASS_VS_ORACLE_MIN,
            "strict": True,
            "passed": vo_lb > PASS_VS_ORACLE_MIN,
        },
        "all_four_minus_ce_baseline": {
            "rate": float(vs_ce.mean()),
            "lower": vce_lb,
            "minimum": PASS_VS_CE_MIN,
            "strict": True,
            "passed": vce_lb > PASS_VS_CE_MIN,
        },
    }
    passed = all(c["passed"] for c in checks.values())
    above_floor = af_lb >= PARTIAL_ALL_FOUR_MIN
    beats_ce = vce_lb > PARTIAL_VS_CE_MIN
    partial = above_floor and beats_ce
    return {
        "checks": checks,
        "failed_pass": [k for k, v in checks.items() if not v["passed"]],
        "passed": passed,
        "above_floor": above_floor,
        "beats_ce": beats_ce,
        "partial": partial,
    }


def _paired_ci(a_rates, b_rates, interval):
    out = {}
    for k in METRIC_ORDER:
        delta = a_rates[k] - b_rates[k]
        out[k] = {"rate": float(delta.mean()), "ci95": interval(delta, True)}
    return out


def decide(preconditions, primary_gates):
    """Exhaustive partition over {inconclusive, PASS, PARTIAL, NO_CE_ADVANTAGE, FAIL}."""
    failed_pre = [k for k, v in preconditions.items() if not v["passed"]]
    passing = [a for a in PRIMARY_ARMS if primary_gates[a]["passed"]]
    partial = [a for a in PRIMARY_ARMS if primary_gates[a]["partial"]]
    above_floor = [a for a in PRIMARY_ARMS if primary_gates[a]["above_floor"]]

    if failed_pre:
        verdict = "inconclusive"
    elif passing:
        verdict = "PASS"
    elif partial:
        verdict = "PARTIAL"
    elif above_floor:
        verdict = "NO_CE_ADVANTAGE"
    else:
        verdict = "FAIL"

    return {
        "interpretation": verdict,
        "failed_preconditions": failed_pre,
        "passing_arms": passing,
        "partial_arms": partial,
        "above_floor_arms": above_floor,
        "decision": "stop_for_review",
        "scope": "frozen single-slot native activation reconstruction",
    }


def recount(eval_panel, data, index, *, audit, self_patch_identity, fidelity=None):
    require(set(data) == set(ALL_ARMS), "incomplete arm coverage")
    neutral = data["N"]
    for k in ("top", "ties", "top_logit", "lse", "copy_logits", "category_logits"):
        v = neutral[k]
        other = np.arange(len(v)) ^ (1 if v.ndim == 2 else 2)
        require(np.array_equal(v, v[other]), "neutral duplicate")

    interval = intervals(index)
    outcomes = {}
    rates = {}
    for arm in ALL_ARMS:
        outcomes[arm], rates[arm] = summarize(eval_panel, data[arm], data["T"])

    # 1. Validity preconditions
    inputs_ok = bool(
        audit.get("overlap") == 0
        and audit.get("token_overlap") == 0
        and audit.get("n_train") == 256
        and audit.get("n_eval") == 120
        and audit.get("all_short_verified") is True
    )
    t_gate = _text_gate(rates["T"], rates["N"], interval)
    oracle_lb = interval(rates["ORACLE-U"]["all_four"])
    oracle_gate = {
        "rate": float(rates["ORACLE-U"]["all_four"].mean()),
        "lower": oracle_lb,
        "minimum": ORACLE_MIN,
        "passed": oracle_lb >= ORACLE_MIN,
    }
    wrong_checks = {}
    for a in PRIMARY_ARMS:
        w_arm = "WRONG-" + a
        rate = float(rates[w_arm]["all_four"].mean())
        wrong_checks[w_arm] = {
            "all_four_rate": rate,
            "maximum": WRONG_MAX,
            "passed": rate < WRONG_MAX,
        }
    preconditions = {
        "inputs_valid": {"passed": inputs_ok, "audit": audit},
        "text_gate": t_gate,
        "oracle_u_gate": oracle_gate,
        "self_patch_identity": {
            "passed": bool(self_patch_identity.get("all_passed") is True),
            "details": self_patch_identity,
        },
        "wrong_donor_collapse": {
            "passed": all(v["passed"] for v in wrong_checks.values()),
            "arms": wrong_checks,
        },
    }

    # 2. Primary 4-arm evaluation at L*=10
    primary_gates = {a: _primary_eval(a, rates, interval) for a in PRIMARY_ARMS}

    # 3. Descriptive summaries (category first, then copy, all_four)
    depth_10 = {
        arm: _ordered_rates(rates[arm]) for arm in ("T", "N", *DEPTH10_ARMS)
    }
    depth_14 = {
        arm: _ordered_rates(rates[arm]) for arm in DEPTH14_ARMS
    }
    wrong_controls = {
        arm: _ordered_rates(rates[arm]) for arm in WRONG_ARMS
    }

    # 4. Paired descriptive 95% CIs
    differences = {
        "KV-RECON_minus_RES-RECON": _paired_ci(rates["KV-RECON"], rates["RES-RECON"], interval),
        "RES-DIRECT_minus_RES-DIRECT-44": _paired_ci(
            rates["RES-DIRECT"], rates["RES-DIRECT-44"], interval
        ),
        "KV-RECON-14_minus_RES-RECON-14": _paired_ci(
            rates["KV-RECON-14"], rates["RES-RECON-14"], interval
        ),
        "RES-DIRECT-14_minus_RES-DIRECT-44-14": _paired_ci(
            rates["RES-DIRECT-14"], rates["RES-DIRECT-44-14"], interval
        ),
    }
    for a in PRIMARY_ARMS:
        differences[f"{a}_minus_ORACLE-U"] = _paired_ci(rates[a], rates["ORACLE-U"], interval)
        differences[f"{a}_minus_KV-ORACLE-U"] = _paired_ci(rates[a], rates["KV-ORACLE-U"], interval)
        differences[f"{a}_minus_CE-BASELINE"] = _paired_ci(rates[a], rates["CE-BASELINE"], interval)

    verdict = decide(preconditions, primary_gates)
    return {
        **verdict,
        "preconditions": preconditions,
        "primary_gates": primary_gates,
        "depth_10": depth_10,
        "depth_14": depth_14,
        "wrong_controls": wrong_controls,
        "differences": differences,
        "fidelity": fidelity or {},
        "outcomes": outcomes,
    }
