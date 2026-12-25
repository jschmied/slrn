"""Paired DP2 versus SO4x3, with separate descriptive contrasts."""

import numpy as np

from data.c3 import LENGTHS, LONG
from slrn.deltaproduct import ARMS

from . import dihedral

PRIMARY = ("DP2", "SO4x3")
CONTRASTS = (PRIMARY, ("DP2", "DP1"), ("DP2-small", "SO4x3"), ("DP2", "DP2-small"))


def summarize(raw, panels, book, plan):
    scores, joint = {}, {}
    for name, logits in raw.items():
        law = name.rsplit("-", 1)[1]
        if set(logits) != set(map(str, panels)):
            raise ValueError("length set")
        scores[name] = {}
        for n, panel in panels.items():
            z = logits[str(n)]
            row, joint[name, n] = dihedral.score(z, panel, law, book)
            ordered = np.sort(z.astype(np.float64), axis=1)
            row["min_margin"] = float((ordered[:, -1] - ordered[:, -2]).min())
            scores[name][str(n)] = row
    return scores, joint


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
            "degenerate": bool(bounds[0, i] == bounds[1, i]),
            "joint_ceiling": cells["11"] == count,
            "reference_only_fraction": cells["01"] / count,
            "extra_losses_to_margin": max(0, gap + (count + 99) // 100),
        }
    return result


def decide(group, cyclic, lo_pp, violation):
    if violation:
        return "review_commuting_pair"
    if not cyclic["C"]:
        return "diagnose_positive_control"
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
            row["controls"] = {key: cyclic[key] for key in ("C", a, b)}
            row["controls_pass"] = all(row["controls"].values())
        contrasts[str(n)] = table
    lo = contrasts["256"]["DP2-SO4x3"]["lo_pp"]
    violation = any(joint[f"C-{group_law}", n].any() for n in panels)
    verdict = decide(group, cyclic, lo, violation)
    return {
        "final": scores,
        "contrasts": contrasts,
        "group_pass": group,
        "cyclic_pass": cyclic,
        "verdict": verdict,
    }
