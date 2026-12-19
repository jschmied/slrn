"""Shared retrieval A1 endpoints. Pair histories before aggregating any query changes."""

from collections import Counter, defaultdict

import numpy as np

from data.synthetic import LOADS
from eval import cg_k_controls as controls
from eval import cg_k_v2_exchange as exchange
from eval import decision

ARMS = ("S32", "M0")


def ranks(values):
    counts = Counter(values)
    if not values or any(type(x) is not int or not 1 <= x <= 256 for x in counts):
        raise ValueError("invalid read-only ranks")
    return {
        "histories": len(values),
        "rank_sum": sum(values),
        "mean_rank": sum(values) / len(values),
        "strict_hits": counts[1],
        "strict_accuracy": counts[1] / len(values),
        "histogram": {str(k): counts[k] for k in sorted(counts)},
    }


def bootstrap(paired, check):
    """Resample histories within load in manifest order, keeping the pair together."""
    rng = np.random.default_rng(81)
    values = np.stack([paired[n] for n in exchange.LOADS])
    # The two strata have equal size. Fractions are multiples of 1/8.
    # Combine the exact differences before dividing at the 3 pp boundary.
    diff = 100 * (values[:, :, 0] - values[:, :, 1])
    draws = np.zeros(10_000)
    cells = []
    for n, scores, delta in zip(exchange.LOADS, values, diff, strict=True):
        sample = np.empty_like(draws)
        for start in range(0, len(draws), 100):
            check()
            ids = rng.integers(len(delta), size=(100, len(delta)))
            sample[start : start + 100] = delta[ids].sum(1)
        draws += sample
        cells.append(
            {
                "n": n,
                "histories": len(delta),
                "accuracy": dict(zip(ARMS, scores.mean(0).tolist(), strict=True)),
                "difference_pp": float(delta.mean()),
                "ci95_pp": np.percentile(
                    sample / len(delta), [2.5, 97.5], method="linear"
                ).tolist(),
            }
        )
    return {
        "name": "A1",
        "split": "far",
        "left": "S32",
        "right": "M0",
        "bootstrap_seed": 81,
        "draws": len(draws),
        "cells": cells,
        "difference_pp": float(diff.mean()),
        "ci95_pp": np.percentile(draws / diff.size, [2.5, 97.5], method="linear").tolist(),
    }


def decide(primary, isolated, near, swaps, leakage):
    s, m = (isolated[a] for a in ARMS)
    count = s["histories"]
    if m["histories"] != count or count <= 0 or [x["n"] for x in near] != list(LOADS):
        raise ValueError("incomplete endpoint cells")
    checks = {
        "full_accuracy": all(10 * x["full_hits"] >= 9 * count for x in (s, m)),
        "mean_rank": s["rank_sum"] <= m["rank_sum"] + count,
        "strict_accuracy": 100 * (s["strict_hits"] - m["strict_hits"]) >= -2 * count,
    }
    joint = []
    for n in exchange.LOADS:
        left, right = (swaps[a][str(n)] for a in ARMS)
        eligible = left["eligible"]
        if eligible != right["eligible"]:
            raise ValueError("unmatched exchange denominator")
        excess = left["both"] - right["both"]
        joint.append(
            {
                "n": n,
                "eligible": eligible,
                "excess_both": excess,
                "difference_pp": 100 * excess / eligible if eligible else None,
            }
        )
    gates = {
        "leakage": not leakage,
        "isolated": all(checks.values()),
        "primary": primary["difference_pp"] >= 3
        and primary["ci95_pp"][0] > 0
        and all(c["difference_pp"] >= 0 for c in primary["cells"]),
        "exchange": all(x["eligible"] > 0 and x["excess_both"] > 0 for x in joint),
        "near": all(x["difference_pp"] >= -2 for x in near),
    }
    if leakage:
        outcome = "invalid"
    elif not gates["isolated"]:
        outcome = "close_isolated"
    elif not all(gates.values()):
        outcome = "close_competition_or_near"
    else:
        outcome = "review_followup"
    return {
        "decision": outcome,
        "gates": gates,
        "flag_followup": all(gates.values()),
        "isolated": isolated,
        "isolated_checks": checks,
        "primary": primary,
        "joint_exchange": joint,
        "near_changes": near,
        "leakage_failures": leakage,
    }


def read(inputs, count, check):
    """Re-tabulate the retained checksummed rows using the v2 paired-file checks."""
    reference = {}
    changes = defaultdict(Counter)
    paired = defaultdict(list)
    isolated = {}
    swaps = {}
    for a in ARMS:
        _, ev, _ = inputs[a]
        for field in ("memory_off", "leakage_checks"):
            if {decision._key(c): c["sequences"] for c in ev[field]} != dict.fromkeys(
                controls._EDITS, count
            ):
                raise ValueError("incomplete memory-off coverage")

    def collector(arm):
        direct = []
        edits = defaultdict(list)
        isolated[arm] = direct
        swaps[arm] = edits

        def observe(row):
            check()
            key = name, _, n = decision._key(row)
            if (key in controls._EDITS) != ("leakage_max_abs" in row):
                raise ValueError("invalid leakage coverage")
            hits = tuple(q["correct"] for q in row["query_metadata"])
            if len(hits) != row["queries"] or sum(hits) != row["correct"]:
                raise ValueError("inconsistent query scores")
            case = row["case_id"]
            binding = None
            if name == "A1" and n == 1:
                direct.append(row["read_only"]["rank"])
            if name == "A1" and n in exchange.LOADS:
                edit = row["first_query"]
                binding = tuple(
                    edit[k]
                    for k in ("target_write", "other_write", "target", "edited_target", "no_op")
                )
                competition = row["competition"]
                undefined = {"sum": competition["sum"]["other_over_target"] is None}
                for i, matrix in enumerate(competition["matrices"], 1):
                    for stage in ("matched", "projected"):
                        undefined[f"matrix{i}_{stage}"] = matrix[stage]["other_over_target"] is None
                edits[str(n)].append(dict(edit, rank=row["read_only"]["rank"], undefined=undefined))
            if arm == "S32":
                reference[case] = hits, binding
            else:
                left, expected = reference.pop(case)
                if expected != binding:
                    raise ValueError("unmatched first-query exchange")
                for x, y in zip(left, hits, strict=True):
                    changes[key]["gained"] += x > y
                    changes[key]["lost"] += x < y
                if binding is not None:
                    paired[n].append((sum(left) / len(left), sum(hits) / len(hits)))

        return observe

    _, _, leakage = decision._read_pairs("A-K", {a: inputs[a] for a in ARMS}, count, collector)
    if reference:
        raise ValueError("unmatched histories")
    cells = {a: {decision._key(c): c for c in inputs[a][1]["cells"]} for a in ARMS}
    for a in ARMS:
        direct = ranks(isolated[a])
        full = cells[a]["A1", "far", 1]
        isolated[a] = dict(direct, full_hits=full["correct"], full_accuracy=full["accuracy"])
        for n, rows in swaps[a].items():
            swaps[a][n] = {
                **exchange.summarize(rows),
                "read_only": ranks([r["rank"] for r in rows]),
                "undefined_other_over_target": {
                    k: sum(r["undefined"][k] for r in rows) for k in rows[0]["undefined"]
                },
            }
    comparisons = []
    for key in sorted(changes):
        s, m = (cells[a][key] for a in ARMS)
        delta = changes[key]["gained"] - changes[key]["lost"]
        comparisons.append(
            {
                "name": key[0],
                "split": key[1],
                "n": key[2],
                "queries": s["queries"],
                **changes[key],
                "difference_pp": 100 * delta / s["queries"],
                "nll_change": s["nll"] - m["nll"],
            }
        )
    near = [x for x in comparisons if x["name"] == "A-Near"]
    result = decide(bootstrap(paired, check), isolated, near, swaps, leakage)
    result["paired_changes"] = comparisons
    return result, swaps
