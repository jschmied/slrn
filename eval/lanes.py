"""Per-cell absolute gates and one prespecified width-matched retention contrast."""

import numpy as np

from data.c3 import LENGTHS, LONG
from slrn.lanes import ARMS

from . import c3, dihedral

PRIMARY = ("SO3x4", "SO4x3")
CONTRASTS = (PRIMARY, *((arm, ref) for arm in ("SO4x2", "SO4x1") for ref in PRIMARY))


def summarize(raw, panels, book, plan):
    scores, joint = {}, {}
    for name, logits in raw.items():
        law = name.split("-")[1]
        scores[name] = {}
        if set(logits) != set(map(str, panels)):
            raise ValueError("length set")
        for n, panel in panels.items():
            z = logits[str(n)]
            fn = c3.score if plan["task"] == "Q8" else dihedral.score
            row, both = fn(z, panel, law, book)
            if law == "Q8":
                # Both-correct implies central negation. Ties already fail relation.
                failed = len(both) - int(both.sum())
                hits = row["relation"]["hits"] - int(both.sum())
                row["sign_among_errors"] = {
                    "n": failed,
                    "hits": hits,
                    "rate": hits / failed if failed else None,
                }
            scores[name][str(n)] = row
            joint[name, n] = both
    return scores, joint


def diagnostic(raw, panels, book, plan):
    scores, joint = summarize(raw, panels, book, plan)
    group, cyclic = plan["laws"]
    if any(joint[f"C-{group}", n].any() for n in LENGTHS):
        gate = "review_commuting_pair"
    elif not dihedral.reaches(scores[f"C-{cyclic}"], 95):
        gate = "diagnose_positive_control"
    else:
        gate = "expand"
    return {"gate": gate, "diagnostic": scores}


def intervals(hits, rng, draws):
    # Chunk rows of the registered (draws, count) array without changing the stream.
    count = len(hits[PRIMARY[0]])
    delta = np.stack([hits[a].astype(np.int8) - hits[b] for a, b in CONTRASTS])
    sums = []
    for i in range(0, draws, 100):
        index = rng.integers(count, size=(min(100, draws - i), count))
        sums.append(delta[:, index].sum(-1))
    bounds = np.percentile(np.concatenate(sums, axis=1), [2.5, 97.5], axis=1, method="linear")
    result = {}
    for i, (a, b) in enumerate(CONTRASTS):
        cells = {
            f"{x}{y}": int(((hits[a] == x) & (hits[b] == y)).sum())
            for x in range(2)
            for y in range(2)
        }
        gap = cells["10"] - cells["01"]
        result[f"{a}-{b}"] = {
            "counts": cells,
            "n": count,
            "gap_pp": 100 * gap / count,
            "lo_pp": float(100 * bounds[0, i] / count),
            "hi_pp": float(100 * bounds[1, i] / count),
            "joint_ceiling": cells["11"] == count,
            "reference_only_fraction": cells["01"] / count,
            "extra_losses_to_margin": max(0, gap + (count + 99) // 100),
        }
    return result


def decide(task, group, cyclic, lo_pp, violation):
    if violation:
        return "review_commuting_pair"
    if not cyclic["C"]:
        return "diagnose_positive_control"
    if task == "Q8":
        return "diagnostic_only"
    a, b = PRIMARY
    if not cyclic[a] or not cyclic[b]:
        return "inconclusive_control"
    if not group[b]:
        return "inconclusive_reference"
    if not group[a] or lo_pp <= -1:
        return "retention_miss"
    return "retained"


def final(raw, panels, book, plan):
    scores, joint = summarize(raw, panels, book, plan)
    group_law, cyclic_law = plan["laws"]

    def passed(law):
        return {
            arm: dihedral.reaches(
                {n: scores[f"{arm}-{law}"][str(n)] for n in LENGTHS + LONG[:-1]},
                99,
                group=law == group_law,
            )
            for arm in ARMS
        }

    group = passed(group_law)
    cyclic = passed(cyclic_law)
    rng = np.random.default_rng(plan["seed"] + 5)
    contrasts = {}
    for n in LENGTHS + LONG:
        hits = {arm: joint[f"{arm}-{group_law}", n] for arm in ARMS}
        table = intervals(hits, rng, plan["draws"])
        for (a, b), row in zip(CONTRASTS, table.values(), strict=True):
            row["controls_pass"] = cyclic["C"] and cyclic[a] and cyclic[b]
        contrasts[str(n)] = table
    lo = contrasts["256"]["SO3x4-SO4x3"]["lo_pp"]
    violation = any(joint[f"C-{group_law}", n].any() for n in panels)
    verdict = decide(plan["task"], group, cyclic, lo, violation)
    return {
        "final": scores,
        "contrasts": contrasts,
        "group_pass": group,
        "cyclic_pass": cyclic,
        "verdict": verdict,
    }


def across(cells):
    if set(cells) != {(task, rep) for task in ("D4", "S3") for rep in (1, 2)}:
        raise ValueError("four primary cells required")
    result = {}
    for task in ("D4", "S3"):
        rows = [cells[task, rep] for rep in (1, 2)]
        result[task] = {"verdicts": rows, "retained": rows.count("retained") == 2}
    result["cross_task_retained"] = all(r["retained"] for r in result.values())
    return result
