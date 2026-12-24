"""Disk-only C3 scoring. No labels enter a transition."""

import numpy as np

from data.c3 import LENGTHS
from slrn.c3 import LANES, PARAMETERS


def resources(arm, length):
    """Useful forward MACs and algorithmic costs per example, excluding table setup."""
    if arm == "Tiny":
        return {
            "parameters": PARAMETERS[arm],
            "kv_bytes": 48 * length,
            "useful_mac": 160 * length + 6 * length * (length + 1) + 32,
            "dense_mac": 160 * length + 12 * length**2 + 32,
        }
    lanes = LANES[arm]
    compact = arm in ("C", "Q")
    # Dense serial uses one 4x4 matvec per event. The tree has L-1 internal
    # nodes, followed by application to the initial state and a shared head.
    mult, adds = {"C": (8, 4), "Q": (16, 12)}.get(arm, (64, 48))
    return {
        "parameters": PARAMETERS[arm],
        "state_bytes": 16 * lanes,
        "serial_mac": lanes * (16 * length + 32),
        "serial_step_mult": 16 * lanes,
        "serial_step_add": 12 * lanes,
        "tree_node_bytes": (16 if compact else 64) * lanes,
        "tree_node_mult": mult * lanes,
        "tree_node_add": adds * lanes,
        "tree_levels": (length - 1).bit_length(),
        "tree_nodes": length - 1,
        "prefix_nodes": sum(length - (1 << i) for i in range((length - 1).bit_length())),
        "tree_final_mult": (8 if arm == "C" else 16) * lanes,
        "head_mac": 32 * lanes,
    }


def fraction(mask):
    return {
        "hits": int(mask.sum()),
        "n": mask.size,
        "rate": float(mask.mean()) if mask.size else None,
    }


def score(logits, panel, law, book):
    target = panel[law]
    n = len(panel["site"])
    if logits.shape != (3 * n, 8) or not np.isfinite(logits).all():
        raise ValueError("invalid logits")
    pred = logits.argmax(1)
    ordered = np.sort(logits.astype(np.float64), axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    unique = margin > 0
    hits = (pred == target) & unique
    both = hits[:n] & hits[n : 2 * n]
    decoded = book[law].argsort()[pred]
    relation = (decoded[:n] ^ (law == "Q8")) == decoded[n : 2 * n]
    relation &= unique[:n] & unique[n : 2 * n]
    nll = np.logaddexp.reduce(logits.astype(np.float64), axis=1) - logits[np.arange(3 * n), target]
    length = panel["x"].shape[1]
    early = panel["site"] + 1 < length // 4
    stats = {
        "paired": fraction(hits[: 2 * n]),
        "unpaired": fraction(hits[2 * n :]),
        "both": fraction(both),
        "relation": fraction(relation),
        "early_both": fraction(both[early]),
        "other_both": fraction(both[~early]),
        "paired_nll": float(nll[: 2 * n].mean()),
        "unpaired_nll": float(nll[2 * n :].mean()),
        "mean_margin": float(margin.mean()),
        "ties": int((~unique).sum()),
    }
    return stats, both


def interval(a, b, seed, draws):
    rng = np.random.default_rng(seed)
    delta = a.astype(np.int8) - b.astype(np.int8)
    means = []
    for i in range(0, draws, 100):
        idx = rng.integers(len(delta), size=(min(100, draws - i), len(delta)), dtype=np.int32)
        means.extend(delta[idx].mean(1))
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"gain": float(delta.mean()), "lo": float(lo), "hi": float(hi)}


def summarize(raw, panels, book):
    out = {}
    joint = {}
    for name, logits in raw.items():
        law = name.split("-")[1]
        scores = {}
        for length, panel in panels.items():
            scores[str(length)], joint[name, length] = score(logits[str(length)], panel, law, book)
        out[name] = scores
    return out, joint


def reaches(scores, threshold, paired_only=False):
    keys = ("paired", "unpaired") if paired_only else ("paired", "unpaired", "both")
    return all(
        v[key]["rate"] >= threshold
        for length, v in scores.items()
        if int(length) <= 256
        for key in keys
    )


def gate(diagnostic):
    stats, joint = diagnostic
    if any(joint["C-Q8", n].any() for n in LENGTHS):
        return "review_commuting_pair"
    if not reaches(stats["C-Z8"], 0.95, True):
        return "diagnose_positive_control"
    return "expand"


def screen_scores(raw, panels, book, plan):
    scores, joint = summarize(raw, panels, book)
    diffs = {}
    for length in panels:
        diffs[str(length)] = {
            rival: interval(
                joint["Q-Q8", length], joint[rival + "-Q8", length], plan["seed"] + 5, plan["draws"]
            )
            for rival in ("C", "SO4x3", "SO4x4", "Tiny")
        }
    positive = reaches(scores["C-Z8"], 0.99, True)
    candidates = [a for a in ("Q", "SO4x3", "SO4x4") if reaches(scores[a + "-Q8"], 0.99)]
    if any(joint["C-Q8", n].any() for n in panels):
        verdict = "review_commuting_pair"
    elif not positive:
        verdict = "diagnose_positive_control"
    elif candidates:
        verdict = "candidate_only"
    else:
        verdict = "screen_miss"
    return {
        "metrics": scores,
        "q8_paired_differences": diffs,
        "positive": positive,
        "candidates": candidates,
        "attention_z8": reaches({str(n): scores["Tiny-Z8"][str(n)] for n in LENGTHS}, 0.95, True),
        "verdict": verdict,
    }
