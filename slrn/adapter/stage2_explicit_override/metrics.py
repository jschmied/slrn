"""Recount each panel from closed files. Axes are update, question, subject."""

from collections import Counter

import numpy as np
import torch

from ..bench import require
from ..stage2_override_routing.inference import hashes
from ..stage2_override_routing.override import gated_summary


def record(y, choices, gold):
    require(torch.isfinite(y).all(), "nonfinite logits")
    idx = torch.arange(len(y), device=y.device)
    value, top = y.max(1)
    rest = y.clone()
    rest[idx, top] = -torch.inf
    second, runner = rest.max(1)
    ids = torch.tensor(choices, device=y.device)
    z = y[:, ids]
    lse = torch.logsumexp(y, 1)
    data = {
        "top": top,
        "top_logit": value,
        "runner": runner,
        "runner_logit": second,
        "ties": (y == value[:, None]).sum(1),
        "lse": lse,
        "candidates": z,
        "restricted": ids[z.argmax(1)],
    }
    if gold is not None:
        g = torch.as_tensor(gold, device=y.device)
        v = y[idx, g]
        data.update(
            gold=g, gold_logit=v, nll=lse - v, margin=v - torch.where(g == top, second, value)
        )
    return {"sha": hashes(y), **{k: v.cpu().numpy() for k, v in data.items()}}


def validate(d, choices, gold):
    z = d["candidates"]
    v = d["top_logit"]
    second = d["runner_logit"]
    require(
        z.shape == (36, 36)
        and np.isfinite(z).all()
        and np.array_equal(d["restricted"], choices[z.argmax(1)])
        and np.all(v >= z.max(1))
        and np.all(v >= second)
        and np.all(d["top"] != d["runner"])
        and np.all(d["ties"] >= 1)
        and np.array_equal(v == second, d["ties"] > 1)
        and np.all((v != second) | (d["top"] < d["runner"])),
        "invalid top or runner",
    )
    if gold is None:
        require(
            not {"gold", "gold_logit", "margin", "nll"}.intersection(d), "invented baseline gold"
        )
        return
    g = z[np.arange(36), np.searchsorted(choices, gold)]
    require(
        np.array_equal(d["gold"], gold)
        and np.array_equal(d["gold_logit"], g)
        and np.array_equal(d["nll"], d["lse"] - g)
        and np.array_equal(d["margin"], g - np.where(d["top"] == gold, second, v))
        and np.all(np.where(d["top"] == gold, g == v, g <= second)),
        "gold mismatch",
    )


def gate(base, ties, targets, choices, prior, hit):
    # Four Q/N decisions per subject. Abstentions are not city labels.
    unique = (ties == 1).all(0)
    repeated = (base == base[:1]).all(0)
    in_panel = np.isin(base, choices)
    target_hit = (base[:, None, :] == targets[None, :, :]).any((0, 1))
    flags = {"top_tie": ~unique}
    if prior is None:
        flags.update(target_on_top=target_hit, consistent_city=repeated & in_panel[0])
    else:
        flags.update(prior_miss=(base != prior).any(0))
    stable = ~np.logical_or.reduce(list(flags.values()))
    compliant = hit.all((0, 1))
    eligible = stable & compliant
    groups = int(eligible.reshape(12, 3).any(1).sum())
    checks = {
        "baseline": stable.sum() >= 24,
        "text": 4 * eligible.sum() >= 3 * stable.sum(),
        "eligible": eligible.sum() >= 20,
        "groups": groups >= 8,
    }
    flags["text_miss"] = ~compliant
    outside = Counter(map(int, base[~in_panel]))
    return {
        "baseline": stable.tolist(),
        "explicit": compliant.tolist(),
        "eligible": eligible.tolist(),
        "baseline_count": int(stable.sum()),
        "explicit_count": int(compliant.sum()),
        "eligible_count": int(eligible.sum()),
        "groups": groups,
        "eligible_over_baseline_by_triple": np.stack(
            [eligible.reshape(12, 3).sum(1), stable.reshape(12, 3).sum(1)], axis=1
        ).tolist(),
        "failed": [k for k, v in checks.items() if not v],
        "reasons": [[k for k, v in flags.items() if v[i]] for i in range(36)],
        "panel_city_hits": in_panel.sum(1).tolist(),
        "Q_N_agree": (base[:2] == base[2:]).sum(1).tolist(),
        "all_four_same": repeated.tolist(),
        "repeated_outside_ids": {str(k): v for k, v in outside.items() if v > 1},
    }


def summary(top, targets, mask):
    hit = top == targets[:, None]
    cross = top == targets[::-1, None]
    return {
        "subjects": int(mask.sum()),
        "hits_by_update": hit[:, :, mask].sum((1, 2)).tolist(),
        "rows_per_update": int(2 * mask.sum()),
        "rate_by_update": hit[:, :, mask].mean((1, 2)).tolist() if mask.any() else [None, None],
        "hits_by_update_question": hit[:, :, mask].sum(2).tolist(),
        "both_questions_by_update": hit[:, :, mask].all(1).sum(1).tolist(),
        "correct_switch_by_question": hit[:, :, mask].all(0).sum(1).tolist(),
        "changed_by_question": (top[0, :, :] != top[1, :, :])[:, mask].sum(1).tolist(),
        "strict": int(hit[:, :, mask].all((0, 1)).sum()),
        "cross_strict": int(cross[:, :, mask].all((0, 1)).sum()),
    }


def recount(p, panel, store, full=False):
    rows = p[panel]
    choices = np.array(p["choices"])
    targets = np.array([r["targets"] for r in rows]).T
    prior = np.array([r["prior"] for r in rows]) if panel == "real" else None

    def load(arm, q, u=None):
        d = store.read(f"{panel}-{arm}-{q}" + ("" if u is None else f"-{u}"))
        validate(
            d, choices, targets[u] if arm in ("T", "direct", "matched", "unrelated") else prior
        )
        return d

    def baseline(arm):
        return [load(arm, q) for q in range(2)]

    def updates(arm):
        return [[load(arm, q, u) for q in range(2)] for u in range(2)]

    def tops(d):
        return np.array([[x["top"] for x in pair] for pair in d])

    qrows = baseline("Q")
    nrows = baseline("N")
    base = np.stack([x["top"] for x in qrows + nrows])
    ties = np.stack([x["ties"] for x in qrows + nrows])
    t = updates("T")
    g = gate(base, ties, targets, choices, prior, tops(t) == targets[:, None])
    masks = {
        "all": np.ones(36, bool),
        "baseline": np.array(g["baseline"]),
        "E": np.array(g["eligible"]),
    }
    result = {"gate": g, "latent_run": full, "interpretation": "INCONCLUSIVE"}

    def values(x, ids):
        return x["candidates"][np.arange(36), np.searchsorted(choices, ids)]

    def describe(arm, data, receivers):
        top = tops(data)
        report = {k: summary(top, targets, mask) for k, mask in masks.items()}
        reference = np.array([x["top"] for x in receivers])
        report["same_as_receiver_by_update_question"] = (top == reference).sum(2).tolist()
        if prior is not None:
            report["prior_hits_by_update_question"] = (top == prior).sum(2).tolist()
        diag = []
        for u, pair in enumerate(data):
            goal = targets[u]
            alt = targets[1 - u]

            for q, d in enumerate(pair):
                supplied = values(d, goal)
                at_top = (d["ties"] > 1) & (supplied == d["top_logit"])
                info = {
                    "update": u + 1,
                    "question": q + 1,
                    "target_top_ties": np.flatnonzero(at_top).tolist(),
                    "target_ties_won": np.flatnonzero(at_top & (d["top"] == goal)).tolist(),
                    "target_alternate_ties": int((supplied == values(d, alt)).sum()),
                }
                for key, x in (("answer", d), ("receiver", receivers[q])):
                    a = values(x, goal)
                    b = values(x, alt)
                    info[key] = {
                        "mean_supplied": float(a.mean()),
                        "mean_alternate": float(b.mean()),
                        "median_supplied_minus_alternate": float(np.median(a - b)),
                    }
                    if prior is not None:
                        info[key]["median_prior_minus_supplied"] = float(
                            np.median(values(x, prior) - a)
                        )
                diag.append(info)
        report["logits"] = diag
        result[arm] = report
        return top

    describe("T", t, nrows)
    if not full:
        return result
    require(not g["failed"], "latent arm on failed panel")
    wrong = baseline("wrongN")
    cleared = 0
    for arm, receivers in (("direct", nrows), ("matched", nrows), ("unrelated", wrong)):
        top = describe(arm, updates(arm), receivers)
        for u, pair in enumerate(updates(arm + "-clear")):
            for q, d in enumerate(pair):
                require(np.array_equal(d["sha"], receivers[q]["sha"]), "stale cleared receiver")
                cleared += len(d["sha"])
        if arm == "direct":
            result.update(
                gated_summary(top == targets[:, None], top == targets[::-1, None], masks["E"])
            )
    result["unrelated"]["actual_city_for_other"] = [True, False] if prior is not None else None
    for q, d in enumerate(baseline("finalQ")):
        require(np.array_equal(d["sha"], qrows[q]["sha"]), "stale Q")
    require(cleared == 432, "incomplete clears")
    result["verified_clears"] = cleared
    return result
