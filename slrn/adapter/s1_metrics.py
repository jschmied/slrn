"""Per-question receipts and paired, whole-donor-pair inference for the dev screen."""

from collections import Counter, defaultdict

import numpy as np
import torch

from .bench import require
from .s1_data import CAP, EXTENDED_CAP, SEEDS
from .s1_model import CANDIDATES


def records(logits, cases, values, variant):
    require(
        logits.shape[0] == 8 * len(cases) and torch.isfinite(logits).all().item(),
        "invalid score batch",
    )
    targets = torch.tensor([c.targets(variant) for c in cases], device=logits.device)
    original = torch.tensor([c.row.targets for c in cases], device=logits.device)
    rows = [{"index": c.index} for c in cases]
    for space, x, y, a in (
        ("restricted", logits.index_select(-1, values), targets, original),
        ("full", logits, values[targets], values[original]),
    ):
        z = x.logsumexp(-1)

        def nll(ids, x=x, z=z):
            return (z - x.gather(1, ids.reshape(-1, 1)).squeeze(1)).reshape(-1, 8).tolist()

        top = x.argmax(-1).reshape(-1, 8).tolist()
        losses = nll(y)
        baseline = nll(a) if variant == "wrong" else losses
        for i, row in enumerate(rows):
            row[space] = {"top": top[i], "nll": losses[i]}
            if variant == "wrong":
                row[space]["original_nll"] = baseline[i]
    return rows


def arrays(cases, rows, space, loss_field="nll"):
    require([r["index"] for r in rows] == [c.index for c in cases], "incomplete or mispaired")
    top = np.asarray([r[space]["top"] for r in rows])
    loss = np.asarray([r[space][loss_field] for r in rows])
    require(
        top.shape == loss.shape == (len(cases), 8) and np.isfinite(loss).all(), "invalid receipts"
    )
    return top, loss


def foil_counts(cases, predictions, edited, ids):
    groups = defaultdict(Counter)
    for c, a, b in zip(cases, predictions, edited, strict=True):
        h = c.history
        facts = [ids[x] for x in h.labels]
        for j, q in enumerate(h.queries):
            hit = a[j] == facts[q]
            for field, name in enumerate(("same_name", "same_relation")):
                (foil,) = [
                    i for i, k in enumerate(h.keys) if i != q and k[field] == h.keys[q][field]
                ]
                order = "earlier" if foil < q else "later"
                g = groups[f"{name}/Q{1 + q // 4}/{order}"]
                g["queries"] += 1
                g["hits"] += int(hit)
                g["unique_foil_errors"] += int(
                    not hit and a[j] == facts[foil] and facts.count(a[j]) == 1
                )
                if j == h.change:
                    g["edits"] += 1
                    g["strict"] += int(hit and b[j] == ids[h.new])
                else:
                    g["unedited"] += 1
                    g["flips"] += int(a[j] != b[j])
    return dict(groups)


def summary(cases, results, values, space):
    ids = np.arange(len(values)) if space == "restricted" else np.asarray(values)
    report = {}
    for variant, rows in results.items():
        top, loss = arrays(cases, rows, space)
        gold = ids[[c.targets(variant) for c in cases]]
        report[variant] = {
            "hits": int((top == gold).sum()),
            "questions": top.size,
            "accuracy": float((top == gold).mean()),
            "nll": float(loss.mean()),
        }
        if variant == "wrong":
            orig = ids[[c.row.targets for c in cases]]
            valid = orig != gold
            baseline = np.array([r[space]["original_nll"] for r in rows])
            mem, _ = arrays(cases, results["original"], space)
            report[variant].update(
                original_hits=int((top == orig).sum()),
                original_accuracy=float((top == orig).mean()),
                original_nll=float(baseline.mean()),
                collisions=int((~valid).sum()),
                eligible=int(valid.sum()),
                eligible_original_hits=int(((top == orig) & valid).sum()),
                eligible_memory_hits=int(((mem == orig) & valid).sum()),
            )
    a, _ = arrays(cases, results["original"], space)
    b, _ = arrays(cases, results["edited"], space)
    mask = np.arange(8) == np.array([c.row.change for c in cases])[:, None]
    strict = (a == ids[[c.row.targets for c in cases]]) & (
        b == ids[[c.targets("edited") for c in cases]]
    )
    report.update(
        strict=int(strict[mask].sum()),
        edits=len(cases),
        flips=int((a != b)[~mask].sum()),
        unedited=7 * len(cases),
        foils=foil_counts(cases, a, b, ids),
    )
    return report


def paired_limits(n, terms, denom, tail):
    """Fixed whole-pair resamples. Recompute denominators after exclusions."""
    require(n > 0 and n % 2 == 0, "invalid donor count")

    def totals(x):
        return x.reshape(n // 2, -1).sum(axis=1)

    rng = np.random.default_rng(SEEDS["bootstrap"])
    draws = rng.integers(0, n // 2, size=(10000, n // 2))
    limits = {}
    for k, x in terms.items():
        num = totals(x)
        den = totals(denom.get(k, np.ones(x.shape, dtype=int)))
        d = den[draws].sum(1)
        require(np.all(d > 0), "undefined paired contrast")
        samples = num[draws].sum(1) / d
        lo, hi = np.quantile(samples, [tail, 1 - tail])
        limits[k] = {
            "estimate": float(num.sum() / den.sum()),
            "denominator": int(den.sum()),
            "lower": float(lo),
            "upper": float(hi),
            "degenerate": bool(lo == hi),
        }
    return limits


def binding_nll(cases, results):
    """Positive control-minus-memory differences favor the correct bindings."""
    require(len({c.index for c in cases}) == len(cases), "duplicate history")
    valid = np.array([c.row.targets for c in cases]) != np.array(
        [c.targets("wrong") for c in cases]
    )
    report = {}
    for space in ("restricted", "full"):
        _, original = arrays(cases, results["original"], space)
        _, shuffled = arrays(cases, results["shuffle"], space)
        # Compare against the same target on both sides, never the reassigned label.
        _, wrong = arrays(cases, results["wrong"], space, "original_nll")
        terms = {"shuffle": shuffled - original, "wrong_original": (wrong - original) * valid}
        limits = paired_limits(len(cases), terms, {"wrong_original": valid}, 0.025)
        for key, control in (("shuffle", shuffled), ("wrong_original", wrong)):
            mask = valid if key == "wrong_original" else np.ones_like(valid)
            limits[key].update(
                memory_nll=float(original[mask].mean()), control_nll=float(control[mask].mean())
            )
        report[space] = limits
    return report


def bounds(cases, results):
    """The shuffled control swaps adjacent rows. Ratios resample both rows together."""
    n = len(cases)
    require(n > 0 and n % 2 == 0 and len({c.index for c in cases}) == n, "invalid donors")
    gold = np.array([c.row.targets for c in cases])
    valid = gold != np.array([c.targets("wrong") for c in cases])
    mask = np.arange(8) == np.array([c.row.change for c in cases])[:, None]
    scores = {
        k: arrays(cases, results[k], "restricted")
        for k in ("original", "off", "shuffle", "wrong", "edited")
    }
    a, loss = scores["original"]
    b = scores["edited"][0]
    hits = {k: (x == gold).astype(float) for k, (x, _) in scores.items()}
    terms = {
        "off": hits["off"],
        "shuffle": hits["shuffle"],
        "gain_off": hits["original"] - hits["off"],
        "gain_shuffle": hits["original"] - hits["shuffle"],
        "gain_wrong": (hits["original"] - hits["wrong"]) * valid,
        "nll": loss - scores["off"][1],
        "strict": (a == gold) & (b == np.array([c.targets("edited") for c in cases])) & mask,
        "flips": (a != b) & ~mask,
    }
    denom = {"strict": mask, "flips": ~mask, "gain_wrong": valid}

    limits = paired_limits(n, terms, denom, 0.05)
    clean = all(limits[k]["upper"] <= 0.01 for k in ("off", "shuffle"))
    passed = (
        clean
        and all(limits["gain_" + k]["lower"] >= 0.20 for k in ("off", "shuffle", "wrong"))
        and limits["nll"]["upper"] < 0
        and limits["strict"]["lower"] >= 0.30
        and limits["flips"]["upper"] <= 0.05
    )
    return {"clean": clean, "passed": passed, "limits": limits}


def select(reports, cap=CAP):
    require(cap in (CAP, EXTENDED_CAP), "unregistered budget")
    require(set(reports) == set(CANDIDATES), "missing candidate")
    eligible = [k for k in CANDIDATES if reports[k]["gate"]["passed"]]
    if eligible:

        def rank(k):
            r = reports[k]
            return (-r["gate"]["limits"]["strict"]["lower"], r["restricted"]["original"]["nll"])

        return min(eligible, key=rank)
    clean = [r for r in reports.values() if r["gate"]["clean"]]
    if not clean:
        return "stop_leakage"
    if cap == EXTENDED_CAP:
        # A lower NLL can be pure prior adaptation. No further budget escalation.
        return "diagnose_addressing"
    if any(r["restricted"]["original"]["nll"] < r["midpoint_nll"] for r in clean):
        return "consider_2M"
    return "consider_layers_8_16"
