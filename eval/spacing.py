"""Offline v0.11 temporal diagnostics. All accuracy differences are in pp.

Call observe once per independent Case with all models' query logits for
one seed. Use distinct model names for P1/P2. Optional scalar diagnostics
(e.g. target_gain, z_R_over_target, gate_entropy) come from the frozen
forward decomposition. Call each report separately per phase and seed,
with the same bootstrap_seed for seeds sharing a manifest.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import product
from math import isfinite

import numpy as np
import torch

from data.manifests import Case
from data.synthetic import ANCHOR, OFFSETS, SPACINGS, Sample

TRAIN = OFFSETS["near"] + OFFSETS["seen"]
BINS = ("1-4", "5-16", ">16", "NA")
ROTATING = ("D1-L-P1", "D1-L-P2")


def lag_distances(delta: int) -> dict:
    nearest = min(TRAIN, key=lambda d: abs(delta - d))
    return {
        "lag": delta,
        "nearest_train": nearest,
        "d_train": abs(delta - nearest),
        "d_holdout": min(abs(delta - d) for d in OFFSETS["holdout"]),
    }


def random_near(delta: int, candidates: Iterable[int], random_lags: Iterable[int]) -> dict:
    """Ages are positive query-relative lags. Keep both ages on a tie."""
    forced, random = set(candidates), set(random_lags)
    if delta not in forced or forced & random:
        raise ValueError("invalid candidate partition")
    competitors = (forced | random) - {delta}
    any_distance = min((abs(d - delta) for d in competitors), default=None)
    distance = min((abs(d - delta) for d in random), default=None)
    ages = tuple(sorted(d for d in random if abs(d - delta) == distance))
    if distance is None:
        side, label = "NA", "NA"
    else:
        side = "tie" if len(ages) == 2 else ("younger" if ages[0] < delta else "older")
        label = "1-4" if distance <= 4 else ("5-16" if distance <= 16 else ">16")
    return {
        "d_min_random": distance,
        "d_min_any": any_distance,
        "bin": label,
        "side": side,
        "nearest_random_lags": ages,
        "recent_competitors": sum(d <= 31 for d in competitors),
        "older_competitors": sum(d > 31 for d in competitors),
    }


def spacing_metadata(sample: Sample) -> dict:
    if sample.split != "spacing":
        raise ValueError("expected AT-Spacing")
    a, b = sample.candidate_lags
    delta = sample.queries[0].lag
    return {
        "s": b - a,
        "sign": 1 if a == ANCHOR else -1,
        "anchor": delta == ANCHOR,
        "target": lag_distances(delta),
        "competitor": lag_distances(a + b - delta),
    }


def intervention_metrics(case: Case, first: int, second: int) -> dict:
    """Predicted classes for the two paired public queries."""
    if case.intervention is None:
        raise ValueError("missing intervention")
    t = case.sample.queries[0].position
    a, b = int(case.sample.targets[t]), int(case.intervention.targets[t])
    return {"both_correct": (first, second) == (a, b), "changed": first != second}


@dataclass(frozen=True)
class Observation:
    case_id: str
    split: str
    n: int
    delta: int
    metadata: dict
    scores: dict[str, dict[str, float]]
    source: str
    phase: str


def observe(
    case: Case,
    logits: Mapping[str, torch.Tensor],
    *,
    diagnostics: Mapping[str, Mapping[str, float]] | None = None,
) -> Observation:
    """Pair models by construction. Supply 256 class logits per model."""
    x = case.sample
    if not x.candidate_lags or case.intervention is not None or not logits:
        raise ValueError("expected an independent temporal case and model outputs")
    if diagnostics is not None and not diagnostics.keys() <= logits.keys():
        raise ValueError("unknown diagnostic model")
    (q,) = x.queries
    t = q.position
    y = int(x.targets[t])
    candidates = [int(x.value[t - d]) for d in x.candidate_lags]
    stored = set(candidates) | {int(x.value[t - d]) for d in x.random_lags}
    scores = {}
    for model, raw in logits.items():
        z = raw.detach().double()
        if z.shape != (256,) or not torch.isfinite(z).all():
            raise ValueError("expected finite query logits")
        pred = int(z.argmax())
        # Restrict to distinct candidate *classes* and break ties by class
        # ID. Equal values are legal and do not identify a unique write.
        classes = sorted(set(candidates))
        selected = classes[int(z[classes].argmax())]
        metrics = {
            "accuracy": 100.0 * (pred == y),
            "nll": -float(z.log_softmax(0)[y]),
            "selection": 100.0 * (selected == y),
            "candidate_output": float(pred in candidates),
            "other_stored": float(pred != y and pred in stored),
            "unstored": float(pred not in stored),
            "collision": float(candidates.count(y) > 1),
        }
        extra = (diagnostics or {}).get(model, {})
        if metrics.keys() & extra.keys() or not all(isfinite(v) for v in extra.values()):
            raise ValueError("invalid or duplicate metric")
        scores[model] = {**metrics, **extra}
    info = (
        spacing_metadata(x)
        if x.split == "spacing"
        else random_near(q.lag, x.candidate_lags, x.random_lags)
    )
    m = len(candidates)
    info["candidate_baseline"] = 100 * (1 / m + (1 - 1 / m) / 256)
    return Observation(
        case.case_id, x.split, x.n_writes, q.lag, info, scores, case.source, case.phase
    )


def _groups(rows, key):
    """Align columns once. Rows sorted by case ID keep resampling reproducible."""
    rows = sorted(rows, key=lambda r: r.case_id)
    if not rows or len({r.case_id for r in rows}) != len(rows):
        raise ValueError("empty or duplicated cases")
    if len({r.phase for r in rows}) != 1:
        raise ValueError("cannot pool evaluation phases")
    columns = sorted((m, k) for m, scores in rows[0].scores.items() for k in scores)
    groups = defaultdict(list)
    for row in rows:
        if sorted((m, k) for m, scores in row.scores.items() for k in scores) != columns:
            raise ValueError("unpaired model or metric")
        groups[key(row)].append(row)
    return columns, groups


def _means(group, columns, rng, draws):
    """First row is the point estimate, followed by paired bootstrap draws."""
    x = np.array([[r.scores[m][k] for m, k in columns] for r in group], dtype=float)
    out = np.empty((draws + 1, len(columns)))
    out[0] = x.mean(axis=0)
    # Bound temporary storage even for many gate/readout metrics.
    for i in range(1, draws + 1, 32):
        size = min(32, draws + 1 - i)
        ids = rng.integers(len(group), size=(size, len(group)))
        out[i : i + size] = x[ids].mean(axis=1)
    return out


def _estimate(series, estimable):
    ci = None
    if estimable and len(series) > 1:
        ci = np.quantile(series[1:], [0.025, 0.975]).tolist()
    return {"mean": float(series[0]), "ci95": ci}


def _report(means, columns, estimable, comparisons=()):
    stats = defaultdict(dict)
    for j, (model, metric) in enumerate(columns):
        stats[model][metric] = _estimate(means[:, j], estimable)
    for left, right in comparisons:
        if left in stats and right in stats:
            i, j = (columns.index((model, "accuracy")) for model in (left, right))
            stats[f"{left} minus {right}"]["accuracy"] = _estimate(
                means[:, i] - means[:, j], estimable
            )
    return dict(stats)


def spacing_report(rows: Iterable[Observation], *, bootstrap_seed: int, draws: int = 2000) -> dict:
    """Independent histories across s. Equal weights within each target group."""

    def stratum(r):
        if r.split != "spacing" or r.source != "AT-Spacing":
            raise ValueError("cannot pool spacing with other tests")
        return r.metadata["s"], r.metadata["sign"], r.metadata["anchor"]

    columns, groups = _groups(rows, stratum)
    expected = set(product(SPACINGS, (-1, 1), (False, True)))
    if groups.keys() != expected:
        raise ValueError("need both signs and target types for every spacing")
    rng = np.random.default_rng(bootstrap_seed)
    means = {}
    result = {"strata": [], "all": {}, "anchor": {}}
    for key in sorted(groups):
        group = groups[key]
        means[key] = _means(group, columns, rng, draws)
        result["strata"].append(
            {
                **group[0].metadata,
                "count": len(group),
                "metrics": _report(means[key], columns, len(group) > 1),
            }
        )
    for label in ("all", "anchor"):
        levels, valid = {}, {}
        for s in SPACINGS:
            keys = [k for k in means if k[0] == s and (label == "all" or k[2])]
            levels[s] = np.mean([means[k] for k in keys], axis=0)
            valid[s] = all(len(groups[k]) > 1 for k in keys)
            result[label][s] = {
                "count": sum(len(groups[k]) for k in keys),
                "metrics": _report(levels[s], columns, valid[s]),
            }
        for s in (8, 16):
            pairs = [(m, "L16-L") for m in (*ROTATING, "D0-L")]
            result[label][s]["minus_32"] = _report(
                levels[s] - levels[32], columns, valid[s] and valid[32], pairs
            )
    return result


def random_near_report(
    rows: Iterable[Observation], *, bootstrap_seed: int, draws: int = 2000
) -> list[dict]:
    """Use AT1 cases unchanged. Include explicit empty bins in each N,Δ cell."""

    def stratum(r):
        if r.split not in ("seen", "holdout") or r.source != f"AT1-{r.split}":
            raise ValueError("expected AT1 far cases")
        return r.split, r.n, r.delta, r.metadata["bin"]

    columns, groups = _groups(rows, stratum)
    rng = np.random.default_rng(bootstrap_seed)
    pairs = list(product(ROTATING, ("L16-L", "D0-L")))
    result = []
    for split, n, delta in sorted({k[:3] for k in groups}):
        for label in BINS[:3] if n >= 4 else BINS[3:]:
            group = groups[split, n, delta, label]
            stats = {}
            if group:
                means = _means(group, columns, rng, draws)
                stats = _report(means, columns, len(group) > 1, pairs)
            result.append(
                {
                    "split": split,
                    "n": n,
                    "delta": delta,
                    "bin": label,
                    "count": len(group),
                    "metrics": stats,
                    "sides": dict(Counter(r.metadata["side"] for r in group)),
                    "nearest_ages": dict(
                        Counter(d for r in group for d in r.metadata["nearest_random_lags"])
                    ),
                    "d_min_any": dict(Counter(r.metadata["d_min_any"] for r in group)),
                    "d_min_random": dict(Counter(r.metadata["d_min_random"] for r in group)),
                }
            )
    return result
