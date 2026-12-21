"""Paired effects of changing W training at fixed evaluation input."""

import numpy as np

from ..bench import require
from ..lm_ranks.metrics import Paired, score, switches
from ..lm_read.metrics import FINAL, SPACES


def effects(old, new):
    # All effects are positive in the favorable direction. Original targets only.
    return {
        "accuracy": new["hit"].astype(float) - old["hit"],
        "rank_improvement": old["rank"].astype(float) - new["rank"],
        "nll_reduction": old["loss_y"] - new["loss_y"],
    }


def crossed(baseline, final, ci):
    direct = effects(baseline["direct"], final["direct"])
    ridge = effects(baseline["ridge"], final["ridge"])
    interaction = {k: direct[k] - ridge[k] for k in direct}
    return {
        name: {k: ci(v) for k, v in delta.items()}
        for name, delta in (
            ("direct", direct),
            ("ridge", ridge),
            ("direct_minus_ridge", interaction),
        )
    }


def summarize(data, arm, prior):
    """Use the archived original cells and raw scores throughout. No gate."""
    y, z, edited = (data[k] for k in ("y", "z", "edited"))
    valid = y != z
    changed = y != edited
    require(
        (changed.sum(1) == 1).all() and np.array_equal(changed.argmax(1), data["change"]),
        "invalid edit mask",
    )
    ci = Paired(len(y))
    result = {}
    for space in SPACES:

        def measure(source, key, side="original", space=space):
            target = {"wrong": z, "edited": edited}.get(side, y)
            return score(source, key, space, target, y, None, None)

        off, bypass = measure(data, "off")
        base = {}
        old = {}
        for mode, side in (("direct", "privileged"), ("ridge", "original")):
            base[mode], old[mode] = measure(prior, arm + "/" + side)
        initial, _ = measure(data, "initial")
        stats = {"off": off, "ridge_fit": base, "initial": initial}
        final = {}
        for path in ("midpoint", "direct", "ridge"):
            conditions, rows = {}, {}
            for side in FINAL[:3] if path == "midpoint" else FINAL:
                conditions[side], rows[side] = measure(data, path + "/" + side, side)
            a = rows["original"]
            panel = {
                "conditions": conditions,
                "wrong_original": ci(rows["wrong"]["loss_y"] - a["loss_y"], valid),
                "gain_over_off": ci(a["hit"].astype(float) - bypass["hit"]),
                "gain_over_shuffle": ci(a["hit"].astype(float) - rows["shuffle"]["hit"]),
                "shuffle_minus_original": ci(rows["shuffle"]["loss_y"] - a["loss_y"]),
            }
            if space == "restricted":
                # Both answer logits are identical in the two raw score spaces.
                panel["switch"] = switches(
                    data[path + "/original/logits"],
                    data[path + "/wrong/logits"],
                    y,
                    z,
                    np.zeros(512),
                    ci,
                )
            if path != "midpoint":
                final[path] = a
                b = rows["edited"]
                panel["strict"] = ci(a["hit"] & b["hit"], changed)
                panel["collateral"] = ci(a["top"] != b["top"], ~changed)
            stats[path] = panel
        stats["paired"] = crossed(old, final, ci)
        result[space] = stats
    return result
