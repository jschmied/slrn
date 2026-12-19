"""One locked at-shift-v2 screen. One paired JSONL row per original history.

Only the runner selects the budget. Integrity failures raise, retaining the
evidence so far. Performance misses are collected across the full matrix.
"""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binom

from data import at_shift
from data.manifests import Case, check_sample
from data.synthetic import LOADS, OFFSETS, WRITE, change_offset
from eval.decision import CHANCE_LIMIT, _upper95
from slrn.at_shift_model import is_shifted_control

_STREAMS = {
    "near": ("near", LOADS),
    "seen": ("seen", LOADS),
    "replication": ("seen", (2, 4)),
    "intervention-near": ("near", (2, 4)),
    "intervention-seen": ("seen", (2, 4)),
}
_CONTROLS = ("T0", "T1")
_PER_OFFSET = 250
_DRAWS = 10_000
_TOLERANCE = 1e-5


def _requests(stream: str, case: Case):
    """Keep the original first and the frozen diagnostic partner second."""
    split, loads = _STREAMS[stream]
    x = case.sample
    if x.split != split or x.n_writes not in loads or len(x.candidate_lags) != min(3, x.n_writes):
        raise ValueError(f"unexpected cell in {stream}")
    check_sample(x)
    partner = case.intervention
    if not stream.startswith("intervention-"):
        if partner is not None:
            raise ValueError("unexpected intervention")
        return (x,)

    if partner is None or partner.split != split:
        raise ValueError("missing or mismatched intervention")
    original = x.queries[0].lag
    other = partner.queries[0].lag
    lags = (original, other, *(d for d in x.candidate_lags if d not in (original, other)))
    requests = (x, *(change_offset(x, d) for d in lags[1:]))
    expected = requests[1]
    if (
        partner.queries != expected.queries
        or partner.candidate_lags != expected.candidate_lags
        or partner.random_lags != expected.random_lags
        or not torch.equal(partner.targets, expected.targets)
        or any(not torch.equal(v, partner.public()[k]) for k, v in expected.public().items())
    ):
        raise ValueError("intervention changed more than the request")
    if len({int(r.targets[r.queries[0].position]) for r in requests}) != len(requests):
        raise ValueError("intervention candidate collision")
    return requests


def _forward(model, inputs, times):
    """Fresh FP32 forward. Neither labels nor addresses enter the model."""
    with torch.autocast(times.device.type, enabled=False):
        logits, cache = model(**inputs)
    if logits.shape != (*inputs["kind"].shape, 256) or logits.dtype != torch.float32:
        raise ValueError("expected FP32 logits for every token and class")
    finite = torch.isfinite(logits).all()
    for block in cache or ():
        finite &= torch.isfinite(block.kv.keys).all() & torch.isfinite(block.kv.values).all()
    if not finite:
        raise FloatingPointError("nonfinite screen output")
    return logits[torch.arange(len(times), device=times.device), times].cpu()


def _infer(models, samples, batch_size, edit_indices, check_budget):
    # Reuse the public batch across controls and the baseline logits for edits.
    chunks = {name: [] for name in _CONTROLS}
    for chunk in batched(samples, batch_size):
        fields = [x.public() for x in chunk]
        inputs = {k: torch.stack([f[k] for f in fields]) for k in fields[0]}
        times = torch.tensor([x.queries[0].position for x in chunk])
        for name in _CONTROLS:
            check_budget()
            model = models[name]
            device = next(model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            times = times.to(device)
            chunks[name].append(_forward(model, inputs, times))

    edits = {}
    if edit_indices:
        # Only single-request batches have edits, so inputs covers the whole batch.
        check_budget()
        inputs = {k: v[edit_indices] for k, v in inputs.items()}
        times = times[edit_indices]
        rows = torch.arange(len(times), device=times.device)
        writes = times - inputs["lag"][rows, times]
        value = inputs["value"]
        value[rows, writes] = (value[rows, writes] + 1) % 256
        edited = _forward(models["T1"], inputs, times)
        edits = dict(zip(edit_indices, edited, strict=True))
    return {name: torch.cat(parts) for name, parts in chunks.items()}, edits


def _main(logits, target, candidates, stored):
    pred = int(logits.argmax())
    logp = logits.double().log_softmax(-1)
    return {
        "prediction": pred,
        "correct": int(pred == target),
        "nll": -float(logp[target]),
        "candidate_hit": int(pred in candidates),
        "candidate_mass": float(logp[sorted(set(candidates))].exp().sum()),
        "wrong_stored": int(pred != target and pred in stored),
        "wrong_unstored": int(pred not in stored),
    }


def _intervention(logits, targets):
    """Rows index requests, columns index the same ordered target classes."""
    winners = logits.argmax(-1).tolist()
    hits = [int(p == y) for p, y in zip(winners, targets, strict=True)]
    logp = logits.double().log_softmax(-1)[:, targets]
    m = len(targets)
    matched = logp.diagonal()
    alternatives = (logp.sum(0) - matched) / (m - 1)
    return {
        "predictions": winners,
        "candidate_log_probs": logp.tolist(),
        "correct": sum(hits),
        "winner_changed": int(winners[0] != winners[1]),
        "both_correct": hits[0] * hits[1],
        "all_correct": int(all(hits)),
        "log_probability_lift": float((matched - alternatives).mean()),
    }


def _batch(models, stream, histories, batch_size, check_budget):
    # Bound even the expanded intervention forwards by batch_size. A history
    # never crosses a paired batch boundary, even for batch_size one.
    samples = [x for _, requests in histories for x in requests]
    indices = []
    if not stream.startswith("intervention-"):
        indices = [i for i, x in enumerate(samples) if x.split == "seen" or x.n_writes == 4]
    scores, edits = _infer(models, samples, batch_size, indices, check_budget)

    start = 0
    for case, requests in histories:
        x = case.sample
        q = x.queries[0]
        end = start + len(requests)
        lags = [r.queries[0].lag for r in requests]
        targets = [int(r.targets[q.position]) for r in requests]
        candidates = [int(x.value[q.position - d]) for d in x.candidate_lags]
        row = dict(
            stream=stream,
            split=x.split,
            n=x.n_writes,
            case_id=case.case_id,
            position=q.position,
            offset=q.lag,
            lags=lags,
            targets=targets,
            candidate_lags=x.candidate_lags,
            candidate_values=candidates,
        )
        if len(requests) > 1:
            for name in _CONTROLS:
                row[name] = _intervention(scores[name][start:end], targets)
        else:
            stored = x.value[x.kind == WRITE].tolist()
            for name in _CONTROLS:
                row[name] = _main(scores[name][start], targets[0], candidates, stored)
            if start in edits:
                replay = edits[start]
                delta = float((scores["T1"][start].double() - replay.double()).abs().max())
                target = (targets[0] + 1) % 256
                prediction = int(replay.argmax())
                row["T1"].update(
                    edited_target=target,
                    edited_prediction=prediction,
                    edited_correct=int(target == prediction),
                    edit_max_abs=delta,
                )
        yield row
        start = end


def _bootstrap(values, rng):
    """Draw history IDs once per offset, sharing counts across all columns."""
    size, width = values.shape
    totals = np.empty((_DRAWS, width))
    # Bound temporary storage and avoid expanding every sampled history into
    # a copy of the full metric vector.
    for start in range(0, _DRAWS, 512):
        out = totals[start : start + 512]
        ids = rng.integers(size, size=(len(out), size))
        ids += size * np.arange(len(out))[:, None]
        counts = np.bincount(ids.ravel(), minlength=ids.size).reshape(ids.shape)
        np.einsum("ij,jk->ik", counts.astype(float), values, out=out)
    return totals


def _metrics(row, name):
    """Per-history contributions, with the denominator for each column."""
    score = row[name]
    metrics = {"accuracy": (score["correct"], len(row["lags"]))}
    if len(row["lags"]) == 1:
        fields = ("nll", "candidate_hit", "candidate_mass", "wrong_stored", "wrong_unstored")
        if "edited_correct" in score:
            metrics["edited_accuracy"] = (score["edited_correct"], 1)
    else:
        fields = ("winner_changed", "both_correct", "all_correct", "log_probability_lift")
    metrics.update({key: (score[key], 1) for key in fields})
    return metrics


def _summarize(rows, rng):
    """Yield per-original-offset and whole-cell results from the same draws."""
    columns = [
        (name, key, weight)
        for name in _CONTROLS
        for key, (_, weight) in _metrics(rows[0], name).items()
    ]
    strata = defaultdict(list)
    for row in rows:
        strata[row["offset"]].append(
            [value for name in _CONTROLS for value, _ in _metrics(row, name).values()]
        )

    def estimates(offset, size, sums, draws):
        denominators = np.array([size * weight for _, _, weight in columns])
        means = draws / denominators
        intervals = np.quantile(means, [0.025, 0.975], axis=0).T
        for name in _CONTROLS:
            result = {}
            for i, (control, key, _) in enumerate(columns):
                if control != name:
                    continue
                total = sums[i].item()
                denom = int(denominators[i])
                result[key] = dict(
                    numerator=total
                    if key in ("nll", "candidate_mass", "log_probability_lift")
                    else int(total),
                    denominator=denom,
                    value=total / denom,
                    ci95=intervals[i].tolist(),
                )
                if key == "accuracy":
                    accuracy_draws = means[:, i].copy()
            yield name, offset, result, accuracy_draws

    combined = np.zeros((_DRAWS, len(columns)))
    sums = np.zeros(len(columns))
    for offset, entries in sorted(strata.items()):
        values = np.asarray(entries, dtype=float)
        draws = _bootstrap(values, rng)
        combined += draws
        sums += values.sum(0)
        yield from estimates(offset, len(entries), values.sum(0), draws)
    yield from estimates(None, len(rows), sums, combined)


def _capacity(points):
    """First miss on each curve, including the point estimate in column 0."""
    accuracy = np.stack([points[n] for n in LOADS])
    labels = ["<1", *LOADS[:-1], f">={LOADS[-1]}"]
    result = {}
    for key, threshold in (("k90", 0.90), ("k50", 0.50)):
        lengths = np.logical_and.accumulate(accuracy >= threshold, axis=0).sum(axis=0)
        bounds = np.quantile(lengths[1:], [0.025, 0.975], method="inverted_cdf")
        result[key] = labels[lengths[0]]
        result[key + "_ci95"] = [labels[i] for i in bounds]
    return result


def _gates(stream, n, name, metrics):
    cell = f"{name} {stream} N={n}"
    if name == "T1" and stream in ("seen", "replication"):
        # _negative_controls checks original hits. _consume checks edits on every row.
        return
    if n not in (2, 4) or (name == "T1" and stream == "intervention-seen"):
        return
    floors = {"accuracy": 0.90}
    if stream.startswith("intervention-"):
        floors["both_correct"] = 0.80
        if n == 4:
            floors["all_correct"] = 0.70
    elif name == "T1" and n == 4:
        floors["edited_accuracy"] = 0.90
    for key, floor in floors.items():
        if metrics[key]["value"] < floor:
            yield f"{cell} {key} below {floor:.0%}"


def _negative_controls(results):
    """Use the same original T1 counts for the cell vetoes and the pooled bound."""
    strata = {}
    hits = {}
    offsets = OFFSETS["seen"]
    for cell in results:
        stream, n = cell["stream"], cell["n"]
        if cell["model"] != "T1" or stream not in ("seen", "replication"):
            continue
        if (stream, n) in hits:
            raise ValueError("duplicate T1 seen stratum")
        hits[stream, n] = 0
        for offset, metrics in cell["by_offset"].items():
            key = stream, n, int(offset)
            accuracy = metrics["accuracy"]
            k = accuracy["numerator"]
            if key in strata or accuracy["denominator"] != _PER_OFFSET or not 0 <= k <= _PER_OFFSET:
                raise ValueError("invalid T1 seen stratum")
            # Omit empty bins so _upper95 recognizes the all-zero fallback.
            strata[key] = +Counter({0: _PER_OFFSET - k, 1: k})
            hits[stream, n] += k
    expected = {
        (stream, n, offset)
        for stream, loads in (("seen", LOADS), ("replication", (2, 4)))
        for n in loads
        for offset in offsets
    }
    if strata.keys() != expected or len(hits) != 10:
        raise ValueError("incomplete T1 seen strata")

    # sf(k - 1) includes k. Derive the first strictly significant count.
    size = _PER_OFFSET * len(offsets)
    p0 = 1 / 256
    alpha = 0.05 / len(hits)
    cutoff = next(k for k in range(1, size + 1) if binom.sf(k - 1, size, p0) < alpha)
    reasons = []
    cells = []
    for (stream, n), k in hits.items():
        tail = float(binom.sf(k - 1, size, p0))
        cells.append(dict(stream=stream, n=n, hits=k, tail=tail, passed=k < cutoff))
        if k >= cutoff:
            reasons.append(f"T1 {stream} N={n} excess hits {k}/{size} (stop at {cutoff})")
    excess = dict(
        p0=p0, alpha=alpha, histories_per_cell=size, stop_at=cutoff, cells=cells, passed=not reasons
    )

    count = len(strata) * _PER_OFFSET
    upper = _upper95(strata, 1)
    total = sum(hits.values())
    pooled = dict(
        numerator=total,
        denominator=count,
        value=total / count,
        upper95=upper,
        passed=upper <= CHANCE_LIMIT,
        bootstrap=dict(
            seed=11,
            draws=10_000,
            unit="history",
            strata=["stream", "n", "offset"],
            groups=len(strata),
            per_group=_PER_OFFSET,
        ),
    )
    if not pooled["passed"]:
        reasons.append(f"T1 seen pooled upper95 exceeds {CHANCE_LIMIT}")
    return pooled, excess, reasons


def _report(cells, check_budget):
    rng = np.random.default_rng(11)
    results, reasons = [], []
    curves = defaultdict(dict)
    for stream, (split, loads) in _STREAMS.items():
        for n in loads:
            check_budget()
            rows = cells[stream, n]
            offsets = {name: {} for name in _CONTROLS}
            for name, offset, metrics, draws in _summarize(rows, rng):
                if stream in ("near", "seen"):
                    curves[name, stream, offset][n] = np.r_[metrics["accuracy"]["value"], draws]
                if offset is not None:
                    offsets[name][str(offset)] = metrics
                    continue
                if "edited_accuracy" in metrics:
                    metrics["edit_max_abs"] = max(r[name]["edit_max_abs"] for r in rows)
                reasons.extend(_gates(stream, n, name, metrics))
                results.append(
                    dict(
                        model=name,
                        stream=stream,
                        split=split,
                        n=n,
                        histories=len(rows),
                        metrics=metrics,
                        by_offset=offsets[name],
                    )
                )
    capacity = [
        dict(model=name, stream=stream, offset=offset, **_capacity(points))
        for (name, stream, offset), points in curves.items()
    ]
    check_budget()
    pooled, excess, misses = _negative_controls(results)
    reasons.extend(misses)
    check_budget()
    return dict(
        passed=not reasons,
        pooled_t1_seen=pooled,
        t1_seen_excess=excess,
        reasons=reasons,
        cells=results,
        capacity=capacity,
        chance_limit=CHANCE_LIMIT,
        leakage_atol=_TOLERANCE,
        bootstrap=dict(seed=11, draws=_DRAWS, strata="original offset", unit="history"),
    )


def _consume(models, file, digests, check_budget, batch_size):
    cells = defaultdict(list)
    ids = set()
    hashes = {}
    evidence = hashlib.sha256()
    for stream, (split, loads) in _STREAMS.items():
        check_budget()
        hasher = hashlib.sha256()
        counts = Counter()
        size = max(1, batch_size // 3) if stream.startswith("intervention-") else batch_size
        for cases in batched(at_shift.iter_cases(stream), size):
            check_budget()
            histories = []
            for case in cases:
                if case.source != stream or not case.case_id or case.case_id in ids:
                    raise ValueError(f"invalid or reused case ID or source in {stream}")
                ids.add(case.case_id)
                at_shift.update_digest(hasher, case)
                histories.append((case, _requests(stream, case)))
                key = case.sample.n_writes, case.sample.queries[0].lag
                counts[key] += 1
                if counts[key] > _PER_OFFSET:
                    raise ValueError(f"excess histories in {stream} {key}")

            for row in _batch(models, stream, histories, batch_size, check_budget):
                line = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
                file.write(line)
                evidence.update(line)
                cells[stream, row["n"]].append(row)
                if stream in ("seen", "replication") and row["T1"]["edit_max_abs"] > _TOLERANCE:
                    raise ValueError(f"T1 target leakage in {stream} {row['case_id']}")
            file.flush()
            check_budget()

        expected = {(n, offset): _PER_OFFSET for n in loads for offset in OFFSETS[split]}
        if counts != expected:
            raise ValueError(f"missing or unbalanced histories in {stream}")
        hashes[stream] = hasher.hexdigest()
        if hashes[stream] != digests[stream]:
            raise ValueError(f"digest mismatch in {stream}")
    return cells, hashes, evidence.hexdigest()


@torch.inference_mode()
def screen(
    models: dict,
    root: Path,
    digests: dict,
    check_budget: Callable[[], None],
    batch_size: int = 32,
) -> dict:
    """Evaluate the two locked shifted controls once, without changing their modes.

    digests maps each screen stream to its ordered SHA-256 hex digest.
    check_budget raises to interrupt. Never truncate even an interrupted run.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("expected a positive batch size")
    if set(models) != set(_CONTROLS) or not _STREAMS.keys() <= digests.keys():
        raise ValueError("missing screen digests or incorrect controls")
    for name, model in models.items():
        if (
            model.variant != name
            or not is_shifted_control(model)
            or any(p.dtype != torch.float32 for p in model.parameters())
        ):
            raise ValueError(f"expected shifted FP32 A-T {name}")
    root.mkdir(parents=True, exist_ok=True)
    paired = root / "at-shift-paired.jsonl"
    training = {name: model.training for name, model in models.items()}
    try:
        for model in models.values():
            model.eval()
        with paired.open("xb") as file:
            cells, hashes, checksum = _consume(models, file, digests, check_budget, batch_size)
        return dict(
            _report(cells, check_budget),
            digests=hashes,
            paired_file=paired.name,
            paired_sha256=checksum,
            histories=sum(map(len, cells.values())),
        )
    finally:
        for name, model in models.items():
            model.train(training[name])
