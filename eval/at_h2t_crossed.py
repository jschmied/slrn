"""Quartets in (original a, original b, swapped a, swapped b) order."""

import json
from collections import Counter
from dataclasses import replace
from itertools import batched
from statistics import mean

import torch

from data.manifests import check_sample
from data.synthetic import change_offset

# primary distinct, primary equal, replay distinct, replay equal
GRID = {
    (128, 160): (173, 0, 17, 0),
    (128, 192): (137, 1, 19, 0),
    (128, 224): (133, 1, 21, 0),
    (160, 192): (147, 0, 25, 0),
    (160, 224): (133, 0, 22, 0),
    (192, 224): (147, 0, 23, 1),
}
SETTINGS = ("unity", "amplified")


def quartet(source):
    check_sample(source)
    (q,) = source.queries
    a, b = source.candidate_lags
    if source.split != "seen" or source.n_writes != 2 or (a, b) not in GRID:
        raise ValueError("invalid crossed history")
    t = q.position
    i, j = t - a, t - b
    swapped = source.value.clone()
    swapped[i], swapped[j] = source.value[j], source.value[i]
    out = []
    for value in (source.value, swapped):
        for lag in (a, b):
            s = source if q.lag == lag else change_offset(source, lag)
            target = s.targets.clone()
            target[t] = value[t - lag]
            s = replace(s, value=value, targets=target)
            check_sample(s)
            expected = source.lag.clone()
            expected[t] = lag
            if (
                not torch.equal(s.kind, source.kind)
                or not torch.equal(s.key, source.key)
                or not torch.equal(s.lag, expected)
                or s.queries[0].position != t
                or s.candidate_lags != source.candidate_lags
            ):
                raise ValueError("intervention changed context")
            out.append(s)
    return out


def margins(scores, labels):
    """FP64 differences from saved FP32 logits. Keep both sides of the tie band."""
    if scores.shape != (4, 256) or scores.dtype != torch.float32 or not scores.isfinite().all():
        raise ValueError("expected finite quartet logits")
    x = scores.double()
    err = 1e-4 + 1e-5 * x.abs()
    y = torch.tensor(labels)[:, None]
    other = y[[1, 0, 3, 2]]
    diff = x.gather(1, y) - x
    tol = err.gather(1, y) + err
    diff.scatter_(1, y, torch.inf)
    pair = diff.gather(1, other).flatten()
    band = tol.gather(1, other).flatten()
    full = diff.amin(1)
    robust = (diff - tol).amin(1)
    return {
        "pair": pair.tolist(),
        "band": band.tolist(),
        "full": full.tolist(),
        "robust_full": robust.tolist(),
        "minimum_pair": pair.min().item(),
        "minimum_full": full.min().item(),
    }


def observation(name, scores, labels):
    x, y, z, w = labels
    if x != w or y != z:
        raise ValueError("wrong crossed targets")
    if x == y:
        if not torch.equal(scores[:2], scores[2:]) or not scores.isfinite().all():
            raise ValueError("equal-byte swap changed logits")
        return None
    if name == "M0" and not torch.allclose(
        scores[2:].double(), scores[:2].double(), atol=1e-4, rtol=1e-5
    ):
        raise ValueError("M0 swap envelope exceeded")
    m = margins(scores, labels)
    if name == "T0" and min(m["robust_full"]) <= 0:
        raise ValueError("T0 missed a distinct quartet")
    return m


def classify(m, robust):
    sig = tuple(
        int(d > t) - int(d < -t)
        for d, t in zip(m["pair"], m["band"] if robust else [0] * 4, strict=True)
    )
    pattern = {
        (1, 1, 1, 1): "correct",
        (-1, -1, -1, -1): "reversed",
        (1, -1, 1, -1): "same_lag",
        (-1, 1, -1, 1): "same_lag",
        (1, -1, -1, 1): "same_byte",
        (-1, 1, 1, -1): "same_byte",
    }.get(sig, "other")
    full = sum(d > 0 for d in m["robust_full" if robust else "full"])
    return pattern, sig.count(1), full


def cell(rows, settings, robust):
    result = {"count": len(rows)}
    wins = {}
    for setting in settings:
        result[setting] = {}
        data = [classify(row[setting], robust) for row in rows]
        patterns, pairs, full = zip(*data, strict=True)
        wins[setting] = [n == 4 for n in full]
        result[setting] = {
            **{
                p: patterns.count(p)
                for p in ("correct", "reversed", "same_lag", "same_byte", "other")
            },
            "pair_hist": [pairs.count(i) for i in range(5)],
            "full_hist": [full.count(i) for i in range(5)],
            "full": full.count(4),
        }
    if "amplified" in settings:
        changes = Counter(zip(wins["unity"], wins["amplified"], strict=True))
        result.update(gained=changes[False, True], lost=changes[True, False])
    return result


def summarize(rows, settings):
    counts = Counter()
    groups = {split: {f"{a}-{b}": [] for a, b in GRID} for split in ("primary", "replay")}
    for row in rows:
        a, b = row["lags"]
        idx = 2 * int(row["split"] == "replay") + int(row["equal"])
        counts[(a, b), idx] += 1
        if not row["equal"]:
            groups[row["split"]][f"{a}-{b}"].append(row)
    if (
        any(counts[p, i] != n for p, ns in GRID.items() for i, n in enumerate(ns))
        or counts.total() != 1000
    ):
        raise ValueError("incorrect crossed grid")
    report = {}
    for split, group in groups.items():
        report[split] = {}
        for level in ("raw", "robust"):
            robust = level == "robust"
            cells = {p: cell(rs, settings, robust) for p, rs in group.items()}
            rates = {
                s: {
                    metric: mean(c[s][metric] / c["count"] for c in cells.values())
                    for metric in ("correct", "full", "reversed")
                }
                for s in settings
            }
            report[split][level] = {
                "by_pair": cells,
                "equal_weight": rates,
                "total": cell([r for rs in group.values() for r in rs], settings, robust),
            }
    return report


def crossed(model, name, cases, path, predict, check):
    rows = []
    rank = Counter()
    settings = ("native",) if name == "T0" else SETTINGS
    with path.open("x") as f:
        for chunk in batched(cases, 8):
            variants = [quartet(c.sample) for c in chunk]
            scores = []
            for samples in zip(*variants, strict=True):
                check()
                scores.append(predict(model, samples, None, check, parity=True)[: len(settings)])
            grouped = [torch.stack(group, 1) for group in zip(*scores, strict=True)]
            for i, c in enumerate(chunk):
                q = c.sample.queries[0]
                rank[q.lag] += 1
                labels = [int(s.value[q.position - s.queries[0].lag]) for s in variants[i]]
                row = {
                    "case_id": c.case_id,
                    "lag": q.lag,
                    "lags": list(c.sample.candidate_lags),
                    "split": "replay" if rank[q.lag] <= 32 else "primary",
                    "equal": labels[0] == labels[1],
                    "labels": labels,
                }
                for setting, logits in zip(settings, grouped, strict=True):
                    row[setting] = observation(name, logits[i], labels)
                print(json.dumps(row, allow_nan=False), file=f)
                rows.append(row)
    return summarize(rows, settings)


def decide(models):
    d1 = ("D1-L-P1", "D1-L-P2")
    controls = ("D0-L", "M0")
    data = {n: r["crossed"]["primary"]["robust"] for n, r in models.items()}

    def rate(n, s, m):
        return data[n]["equal_weight"][s][m]

    def exceeds(s, m):
        return min(rate(n, s, m) for n in d1) > max(rate(n, s, m) for n in controls)

    consistent = {
        s: exceeds(s, "correct")
        and all(c[s]["correct"] > c[s]["reversed"] for n in d1 for c in data[n]["by_pair"].values())
        for s in SETTINGS
    }
    losses = {
        n: [k for k, c in r["near"]["by_load"].items() if c["losses"] > c["gains"]]
        for n, r in models.items()
        if n != "T0"
    }
    improved = all(c["gained"] > c["lost"] for n in d1 for c in data[n]["by_pair"].values())
    follow = (
        consistent["amplified"]
        and improved
        and exceeds("amplified", "full")
        and not any(losses[n] for n in d1)
    )
    return {
        "consistent": consistent,
        "near_net_losses": losses,
        "full_improved_every_pair": improved,
        "flag_followup": follow,
    }
