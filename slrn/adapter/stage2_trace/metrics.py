"""Descriptive transitions on fixed original outcomes, including the mixed remainder."""

import numpy as np

from ..stage2.metrics import ARMS
from .protocol import SPACE, groups


def point(d, key):
    return d[key + "/vs_space"], d[key + "/vs_rival"]


def lead(pair):
    return (pair[0] > 0) & (pair[1] > 0)


def margins(pair, mask):
    return {
        label: {
            "mean": float(x[mask].mean()),
            "median": float(np.median(x[mask])),
            "wins": int((mask & (x > 0)).sum()),
            "ties": int((mask & (x == 0)).sum()),
        }
        for label, x in zip(("space", "rival"), pair, strict=True)
    }


def transition(left, right, mask):
    def counts(x, y):
        return {"lost": int((mask & x & ~y).sum()), "gained": int((mask & ~x & y).sum())}

    return {
        "space": counts(left[0] > 0, right[0] > 0),
        "rival": counts(left[1] > 0, right[1] > 0),
        "joint": counts(lead(left), lead(right)),
    }


def diagnose(d, arm, mask):
    key = "stored/" + arm
    path = key if arm in ("B", "C") else "clean"
    p = [point(d, path + f"/{n}/lens") for n in (26, 27, 28)]
    raw = point(d, path + "/28/raw")
    final = point(d, key + "/output")
    top = d[key + "/output/top"]
    other = d["source/" + arm + "/output/top"]
    miss = mask & (top != d["gold"])
    n = int(miss.sum())
    start, mid, end = map(lead, p)
    rival = final[1] <= 0
    space = (top == SPACE) & ~rival
    patterns = {
        "unrounded_rescue": other == d["gold"],
        "lost_at_norm": lead(raw) & ~end,
        "space_winner_over_list_lead": space,
        "listed_tie_or_loss": rival,
        "other_output": ~(rival | space),
    }
    if path != "clean":
        patterns.update(
            absent_at_injection=~start,
            first_loss_27=start & ~mid,
            first_loss_28=start & mid & ~end,
            regained_by_28=start & ~mid & end,
        )
    counts = {name: int((miss & x).sum()) for name, x in patterns.items()}
    dominant = [k for k, v in counts.items() if 2 * v > n]
    return {
        "misses": n,
        "on_misses": counts,
        "majority": dominant or (["mixed"] if n else ["empty"]),
        "flips": int((mask & (top != other)).sum()),
        "losses": int((mask & ~miss & (other != d["gold"])).sum()),
        "space_winners": int((mask & (top == SPACE)).sum()),
        "outside_list": int((mask & ~np.isin(top, d["values"])).sum()),
        "transitions": {
            "26_to_27": transition(p[0], p[1], mask),
            "27_to_28": transition(p[1], p[2], mask),
            "final_norm": transition(raw, p[2], mask),
            "injection": transition(point(d, "clean/26/lens"), p[0], mask)
            if path != "clean"
            else transition(p[2], final, mask),
        },
    }


def recount(d):
    strata = groups(d)
    strata["all"] = np.ones_like(d["gold"], dtype=bool)
    keys = sorted(k.removesuffix("/vs_space") for k in d if k.endswith("/vs_space"))
    result = {}
    for name, mask in strata.items():
        if not mask.any():
            result[name] = {"n": 0}
            continue
        result[name] = {
            "n": int(mask.sum()),
            "fp32_key_changes": int(((d["slot"] != d["fp32_slot"]) & mask).sum()),
            "fidelity": {
                k: {
                    "mean": float(d[k][mask].mean()),
                    "min": float(d[k][mask].min()),
                    "max": float(d[k][mask].max()),
                }
                for k in ("relative_l2", "cosine", "max_abs")
            },
            "readers": {a: diagnose(d, a, mask) for a in ARMS},
            "margins": {k: margins(point(d, k), mask) for k in keys},
        }
    return result
