"""Exp 6 decision from raw block counts and paired timing rounds."""

import numpy as np

from .exp6 import ARMS, BATCH, CONDITIONS, DEV, TEST

CANDIDATE = "scalar-m8b"
ALIAS = "scalar-compiled"
WARM = 3
REPEATS = 20


def quality(blocks):
    """Apply each threshold within seed first. Never pool across conditions."""
    passing = {arm: [] for arm in ARMS}
    totals = {}
    for seed in TEST:
        group = [b for b in blocks if b["seed"] == seed]
        if sorted(b["index"] for b in group) != list(range(8)):
            raise ValueError(f"missing or duplicate block for {seed}")
        totals[str(seed)] = {}
        for arm in ARMS:
            results = {}
            for condition in CONDITIONS:
                rows = [b["scores"][arm][condition] for b in group]
                summed = {k: np.sum([r[k] for r in rows], axis=0).tolist() for k in rows[0]}
                if len(summed["joint"]) != 8:
                    raise ValueError("depth coverage")
                summed["pass"] = min(summed["joint"]) >= 92 and summed["pair_joint"] >= 122
                results[condition] = summed
            totals[str(seed)][arm] = results
            if all(row["pass"] for row in results.values()):
                passing[arm].append(seed)
    return totals, passing


def decision(blocks):
    if len(blocks) != 32:
        raise ValueError("need the complete grid")
    blocks = sorted(blocks, key=lambda b: (b["seed"], b["index"]))
    totals, passing = quality(blocks)
    # Each timing round stores a shuffled list of [arm, elapsed_ns].
    costs = []
    for b in blocks:
        if len(b["timings"]) != REPEATS:
            raise ValueError("repeat count")
        samples = []
        for row in b["timings"]:
            times = dict(row)
            if len(row) != len(ARMS) or times.keys() != set(ARMS):
                raise ValueError("incomplete timing round")
            if any(type(t) is not int or t <= 0 for t in times.values()):
                raise ValueError("invalid elapsed time")
            samples.append([times[a] for a in ARMS])
        costs.append(np.mean(samples, axis=0) / BATCH)
    costs = np.asarray(costs)
    means = costs.mean(0)
    rng = np.random.default_rng([DEV, 608])
    # Resample entire blocks, never individual repeats, arms or twin halves.
    draws = rng.integers(8, size=(10000, 4, 8)) + 8 * np.arange(4)[None, :, None]
    boot = costs[draws].mean((1, 2))
    target = ARMS.index(CANDIDATE)

    def comparison(controls):
        ids = [j for j, a in enumerate(ARMS) if a in controls and len(passing[a]) >= 3]
        if not ids:
            return None
        best = min(ids, key=means.__getitem__)
        ratio = float(means[target] / means[best])
        upper = float(np.quantile(boot[:, target] / boot[:, ids].min(1), 0.95, method="higher"))
        return {
            "eligible": [ARMS[i] for i in ids],
            "fastest": ARMS[best],
            "ratio": ratio,
            "upper95": upper,
            "pass": ratio <= 0.80 and upper <= 0.80,
        }

    explicit = comparison([a for a in ARMS if a.startswith("explicit-")])
    slots = [a for a in ARMS if a.startswith("scalar-") and a != CANDIDATE]
    slot = comparison(slots)
    distinct = comparison([a for a in slots if a != ALIAS])
    eligible = len(passing[CANDIDATE]) >= 3
    passed = eligible and all(c is not None and c["pass"] for c in (explicit, slot))
    return {
        "by_seed": totals,
        "passed_seeds": passing,
        "mean_ns_per_request": dict(zip(ARMS, means.tolist(), strict=True)),
        "explicit": explicit,
        "slot": slot,
        "distinct_slot_diagnostic": distinct,
        "compiled_alias": ALIAS,
        "quality_pass": eligible,
        "timing_and_quality_pass": passed,
        "qualification": "Identical static compiled scalar-B kernel. Timing variation alone cannot establish uniqueness.",
    }
