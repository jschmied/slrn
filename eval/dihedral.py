"""Recount raw panel logits and apply the D4/S3 decision rules."""

import numpy as np

from data.c3 import LENGTHS
from data.dihedral import inverse, multiply
from eval.c3 import fraction
from slrn.dihedral import ARMS, MATCHED

REAL = (MATCHED, "SO4x3", "SO4x4")


def score(logits, panel, law, book):
    count = len(panel["site"])
    k = len(book[law])
    if logits.shape != (3 * count, k) or not np.isfinite(logits).all():
        raise ValueError("invalid logits")
    pred = logits.argmax(1)
    ordered = np.sort(logits.astype(np.float64), axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    unique = margin > 0
    target = panel[law]
    correct = (pred == target) & unique
    a, b, u = np.split(correct, 3)
    both = a & b

    def difference(ids):
        x, y, _ = np.split(book[law].argsort()[ids], 3)
        if law == "cyclic":
            return (y - x) % k
        return multiply(y, inverse(x, k // 2), k // 2)

    relation = (difference(pred) == difference(target)) & unique[:count] & unique[count : 2 * count]
    early = panel["site"] + 1 < panel["x"].shape[1] // 4
    nll = (
        np.logaddexp.reduce(logits.astype(np.float64), axis=1)
        - logits[np.arange(len(target)), target]
    )
    stats = {
        "paired": fraction(np.concatenate((a, b))),
        "unpaired": fraction(u),
        "both": fraction(both),
        "relation": fraction(relation),
        "early_both": fraction(both[early]),
        "other_both": fraction(both[~early]),
        "paired_nll": float(nll[: 2 * count].mean()),
        "unpaired_nll": float(nll[2 * count :].mean()),
        "mean_margin": float(margin.mean()),
        "ties": int((~unique).sum()),
    }
    return stats, both


def summarize(raw, panels, book):
    scores, joint = {}, {}
    for name, logits in raw.items():
        law = name.split("-")[1]
        scores[name] = {}
        if set(logits) != set(map(str, panels)):
            raise ValueError("length set")
        for n, panel in panels.items():
            scores[name][str(n)], joint[name, n] = score(logits[str(n)], panel, law, book)
    return scores, joint


def reaches(rows, percent, group=False):
    keys = ("paired", "unpaired", "both") if group else ("paired", "unpaired")
    return all(r[k]["hits"] * 100 >= percent * r[k]["n"] for r in rows.values() for k in keys)


def gate(diagnostic):
    scores, joint = diagnostic
    if any(joint["C-group", n].any() for n in LENGTHS):
        return "review_commuting_pair"
    if not reaches(scores["C-cyclic"], 95):
        return "diagnose_positive_control"
    return "expand"


def intervals(joint, n, rng, draws):
    q = joint["Q-group", n].astype(np.int8)
    deltas = np.stack([joint[a + "-group", n].astype(np.int8) - q for a in REAL])
    chunks = []
    for i in range(0, draws, 100):
        indices = rng.integers(len(q), size=(min(100, draws - i), len(q)), dtype=np.int32)
        chunks.append(deltas[:, indices].mean(-1))
    bounds = np.quantile(np.concatenate(chunks, axis=1), [0.025, 0.975], axis=1)
    return {
        a: {"gain": float(deltas[i].mean()), "lo": float(bounds[0, i]), "hi": float(bounds[1, i])}
        for i, a in enumerate(REAL)
    }


def decisions(group, cyclic, contrasts, violation):
    if violation:
        return {"verdict": "review_commuting_pair"}
    if not cyclic["C"]:
        return {"verdict": "diagnose_positive_control"}
    directions = {}
    for arm in REAL:
        d = contrasts[arm]
        if not (cyclic["Q"] and cyclic[arm]):
            result = "inconclusive_control"
        elif group[arm] and group["Q"]:
            result = "shared_pass"
        elif group[arm] and not group["Q"] and d["gain"] >= 0.02 and d["lo"] > 0:
            result = "SO4"
        elif group["Q"] and not group[arm] and d["gain"] <= -0.02 and d["hi"] < 0:
            result = "Q"
        else:
            result = "no_separation"
        directions[arm] = result
    primary = directions[MATCHED]
    family = primary if primary in ("SO4", "Q") and len(set(directions.values())) == 1 else None
    passed = [a for a in ("Q", *REAL) if group[a]]
    verdict = "screen_miss" if not passed else "candidate_only"
    if primary in ("SO4", "Q"):
        verdict = "family_candidate" if family else "directional_candidate"
    return {
        "verdict": verdict,
        "candidates": passed,
        "contrasts": directions,
        "primary": primary,
        "family": family,
    }


def screen_scores(raw, panels, book, plan, memorized):
    scores, joint = summarize(raw, panels, book)
    rng = np.random.default_rng(plan["seed"] + 5)
    diffs = {str(n): intervals(joint, n, rng, plan["draws"]) for n in sorted(panels)}

    def passes(law):
        endpoints = {a: a + "-" + law for a in ARMS}
        endpoints["Tiny-budget"] = "Tiny-" + law + "-budget"
        return {
            arm: reaches(
                {n: v for n, v in scores[key].items() if int(n) <= 256}, 99, law == "group"
            )
            for arm, key in endpoints.items()
        }

    group = passes("group")
    cyclic = passes("cyclic")
    attention = reaches({str(n): scores["Tiny-cyclic"][str(n)] for n in LENGTHS}, 95)
    return dict(
        metrics=scores,
        real_minus_q=diffs,
        group_pass=group,
        cyclic_pass=cyclic,
        attention_cyclic=attention,
        attention_interpretable=attention and memorized,
        **decisions(group, cyclic, diffs["256"], any(joint["C-group", n].any() for n in panels)),
    )


def across(d4, s3):
    left, right = d4.get("family"), s3.get("family")
    return {"D4": left, "S3": right, "replication_direction": left if left == right else None}
