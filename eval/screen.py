"""One-pass frozen G2a evaluation. All primary accuracies are fractions.

The JSONL unit is an independent history. A1-H1 is A1 at N=16. Neither
replays nor temporal diagnostics add observations to the primary cells.
by_offset uses realized lags on both arms. K90/K50 are null for incomplete
offset sweeps. The nested eval.spacing reports use percentages and pp.
"""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import batched, groupby
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F

from data import manifests
from data.synthetic import LOADS, SPACINGS
from eval import spacing
from eval.contributions import EPS
from eval.frozen import recipes
from eval.gain_diagnostics import GainDiagnostics, target_only_writes
from slrn.matrix_state import rmsnorm_fixed
from slrn.model import ToyModel
from slrn.spectral_state import SpectralState

TOLERANCE = 1e-5
SWEEPS = {"validation", "A-Near", "A1", "A1-sequence", "AT-Near", "AT1-seen", "AT1-holdout"}


@dataclass
class _Totals:
    sequences: int = 0
    queries: int = 0
    correct: int = 0
    loss: float = 0.0

    def add(self, correct, loss, first):
        self.sequences += int(first)
        self.queries += 1
        self.correct += correct
        self.loss += loss

    def row(self, key):
        name, split, n, *offset = key
        return dict(
            name=name,
            split=split,
            n=n,
            sequences=self.sequences,
            queries=self.queries,
            correct=self.correct,
            accuracy=self.correct / self.queries,
            nll=self.loss / self.queries,
            **({"offset": offset[0]} if offset else {}),
        )


def _capacity(points, threshold):
    """Stop at the first missed threshold. Never infer an untested load."""
    if sorted(points) != list(LOADS):
        return None
    for i, n in enumerate(LOADS):
        if points[n] < threshold:
            return LOADS[i - 1] if i else "<1"
    return ">=128"


def _curves(cells, offsets):
    groups = defaultdict(dict)
    for row in cells + offsets:
        if row["name"] in SWEEPS:
            groups[row["name"], row["split"], row.get("offset")][row["n"]] = row["accuracy"]
    result = []
    for (name, split, offset), points in groups.items():
        loads = sorted(points)
        result.append(
            {
                "name": name,
                "split": split,
                "offset": offset,
                "tested_pair_counts": loads,
                "accuracy": [points[n] for n in loads],
                "mean_accuracy": sum(points.values()) / len(points),
                "k90": _capacity(points, 0.90),
                "k50": _capacity(points, 0.50),
            }
        )
    return result


def _powers(memory, length):
    """Impulse responses of the fixed transition, once per block per run."""
    initial = memory.initial(1)
    if isinstance(memory, SpectralState):
        # Each mode transforms channel pairs independently. Advance the
        # two row basis vectors to obtain the right-multiplication matrix.
        identity = torch.eye(2, device=initial.device).expand(1, initial.size(1), 2, 2)
    else:
        identity = torch.eye(initial.size(1), device=initial.device)[None]
    powers = [identity]
    for _ in range(1, length):
        powers.append(memory.advance(powers[-1]))
    return torch.cat(powers)


def _temporal_diagnostics(model, samples, traces, indices, powers):
    """Decompose actual writes only after the public A-T forward.

    The query factors are fixed, so the read is linear in state. Apply it
    jointly to the target, other forced candidates and random writes.
    """
    rows, times = indices
    width = max(len(x.random_lags) for x in samples)
    ages = []
    for x in samples:
        lag = x.queries[0].lag
        others = [d for d in x.candidate_lags if d != lag]
        # Padding lag zero indexes the query itself, whose write is zero.
        ages.append(
            [
                lag,
                *others,
                *([0] * (2 - len(others))),
                *x.random_lags,
                *([0] * (width - len(x.random_lags))),
            ]
        )
    ages = torch.tensor(ages, device=times.device)
    metrics = {}
    for i, (block, tr) in enumerate(zip(model.blocks, traces, strict=True)):
        memory = block.memory
        if memory not in powers:
            powers[memory] = _powers(memory, tr.writes.size(1))
        writes = tr.writes[rows[:, None], times[:, None] - ages]
        response = powers[memory][ages]
        parts = writes @ response if isinstance(memory, SpectralState) else response @ writes
        grouped = torch.stack((parts[:, 0], parts[:, 1:3].sum(1), parts[:, 3:].sum(1)))
        f = tr.features
        q, ell, lag = (field[indices] for field in (f.queries, f.ell, f.lag))
        factors = q.repeat(3, 1), ell.repeat(3, 1), lag.repeat(3)
        prefix = f"block{i + 1}_"
        norm = writes[:, 0].flatten(1).norm(dim=1)
        metrics[prefix + "write_norm"] = norm
        metrics[prefix + "state_norm"] = tr.states[indices].flatten(1).norm(dim=1)
        residual = tr.local[indices].norm(dim=1)
        metrics[prefix + "residual_norm"] = residual
        metrics[prefix + "memory_ratio"] = tr.reads[indices].norm(dim=1) / (residual + EPS)
        if getattr(memory, "W_gate", None) is not None:
            gate = memory.W_gate(torch.cat((rmsnorm_fixed(q), ell), -1)).softmax(-1)
            metrics[prefix + "gate_entropy"] = -torch.special.xlogy(gate, gate).sum(-1)
        for stage, read in (("before_", memory.unprojected), ("after_", memory.read)):
            target, other, random = read(grouped.flatten(0, 1), *factors).chunk(3)
            signal = target.norm(dim=1)
            key = prefix + stage
            metrics[key + "target_norm"] = signal
            metrics[key + "tiny_target"] = (signal < EPS).float()
            metrics[key + "gain"] = signal / (norm + EPS)
            metrics[key + "candidate_ratio"] = other.norm(dim=1) / (signal + EPS)
            metrics[key + "random_ratio"] = random.norm(dim=1) / (signal + EPS)
            metrics[key + "combined_ratio"] = (other + random).norm(dim=1) / (signal + EPS)
    values = torch.stack(list(metrics.values()), dim=1).tolist()
    return [dict(zip(metrics, row, strict=True)) for row in values]


def _forward(model, inputs, indices, memory_off=False, traces=None):
    # No cache, including on both memory-off passes. Transfer only scored logits.
    with torch.autocast(inputs["kind"].device.type, enabled=False):
        options = {"traces": traces} if traces is not None else {}
        logits, cache = model(**inputs, memory_off=memory_off, **options)
    finite = torch.isfinite(logits).all()
    if isinstance(model, ToyModel):
        for block in cache:
            if block.state is not None:
                finite &= torch.isfinite(block.state).all()
    if not finite:
        raise FloatingPointError("nonfinite screening logits or memory state")
    return logits[indices].float().cpu()


def _scores(logits, targets):
    loss = F.cross_entropy(logits, targets, reduction="none")
    if not torch.isfinite(loss).all():
        raise FloatingPointError("nonfinite query NLL")
    return list(zip(logits.argmax(-1).tolist(), targets.tolist(), loss.tolist(), strict=True))


def _batch(model, cases, device, check, powers, *, name=None, gain=None):
    samples = [case.sample for case in cases]
    fields = [sample.public() for sample in samples]
    inputs = {k: torch.stack([x[k] for x in fields]).to(device) for k in fields[0]}
    rows = [i for i, x in enumerate(samples) for _ in x.queries]
    times = [q.position for x in samples for q in x.queries]
    targets = torch.stack([x.targets for x in samples])[rows, times]
    indices = torch.tensor([rows, times], device=device).unbind()
    traces = [] if powers is not None or gain is not None else None
    logits = _forward(model, inputs, indices, traces=traces)
    diagnostics = [None] * len(samples)
    if gain is not None:
        if len(traces) != len(model.blocks):
            raise ValueError("missing A-K memory traces")
        gain.observe(name, samples, inputs["kind"], traces)
        traces.clear()
    elif traces:
        with torch.autocast(device.type, enabled=False):
            diagnostics = _temporal_diagnostics(model, samples, traces, indices, powers)
        traces.clear()
    scores = _scores(logits, targets)
    if gain is not None and check and name == "A1":
        # The leakage group contains only N=16. Replay from zero, scoring
        # just the first query before any preceding read can affect it.
        first = [i for i in range(len(rows)) if i == 0 or rows[i] != rows[i - 1]]
        first_indices = tuple(index[first] for index in indices)
        with target_only_writes(model, inputs["kind"], samples):
            replay = _forward(model, inputs, first_indices)
        diagnostics = [
            gain.first_query(scores[i][2], loss)
            for i, (_, _, loss) in zip(first, _scores(replay, targets[first]), strict=True)
        ]
    off = None
    if check:
        # Change only the last query's target. In multi-query histories a
        # different target write could be local to an earlier query.
        masked = model.variant != "T1"
        baseline = _forward(model, inputs, indices, True) if masked else logits
        if masked:
            off = _scores(baseline, targets)
        value = inputs["value"].clone()
        writes = torch.tensor([x.queries[-1].write_position for x in samples], device=device)
        ids = torch.arange(len(samples), device=device)
        value[ids, writes] = (value[ids, writes] + 1) % 256
        altered = _forward(model, dict(inputs, value=value), indices, masked)
        delta = (baseline.double() - altered.double()).abs().amax(-1).tolist()

    start = 0
    for case, diagnostic in zip(cases, diagnostics, strict=True):
        end = start + len(case.sample.queries)
        yield (
            case,
            scores[start:end],
            logits[start],
            off[start:end] if off is not None else None,
            delta[end - 1] if check else None,
            diagnostic,
        )
        start = end


def _batches(model, name, cases, batch_size, powers, gain=None):
    # Preserve generation order and avoid replaying unrelated rows when a
    # batch would cross the A1 N=16 boundary.
    def check(case):
        return model.variant != "T0" and (
            name in ("A2-H2-K", "AT2-seen", "AT2-holdout")
            or (name == "A1" and case.sample.n_writes == 16 and case.sample.split == "far")
        )

    device = next(model.parameters()).device
    if name == "validation" or model.task != "A-T" or not isinstance(model, ToyModel):
        powers = None
    for replay, group in groupby(cases, check):
        for batch in batched(group, batch_size):
            yield from _batch(model, batch, device, replay, powers, name=name, gain=gain)


class _Summary:
    def __init__(self):
        self.cells = defaultdict(_Totals)
        self.offsets = defaultdict(_Totals)
        self.loads = defaultdict(Counter)
        self.intervening = defaultdict(Counter)
        self.off = defaultdict(_Totals)
        self.deltas = defaultdict(float)
        self.spacings = []
        self.by_spacing = defaultdict(_Totals)
        self.random_near = []

    def record(self, name, case, scores, first_logits, off, delta, diagnostic):
        x = case.sample
        key = name, x.split, x.n_writes
        cell = "/".join(map(str, key))
        details = []
        seen = set()
        for i, (q, (pred, target, loss)) in enumerate(zip(x.queries, scores, strict=True)):
            if (
                name in ("A1", "A2-H2-K") or (name == "validation" and x.split == "far")
            ) and q.load_at_query != key[2]:
                raise ValueError(f"expected full load in {cell}")
            correct = int(pred == target)
            self.cells[key].add(correct, loss, i == 0)
            self.offsets[*key, q.lag].add(correct, loss, q.lag not in seen)
            seen.add(q.lag)
            self.loads[cell][str(q.load_at_query)] += 1
            self.intervening[cell][str(q.intervening_writes)] += 1
            detail = {
                "position": q.position,
                "write_position": q.write_position,
                "lag": q.lag,
                "load_at_query": q.load_at_query,
                "intervening_writes": q.intervening_writes,
                "prediction": pred,
                "target": target,
                "correct": correct,
                "nll": loss,
            }
            if off is not None:
                other, _, other_loss = off[i]
                self.off[key].add(int(other == target), other_loss, i == 0)
                detail.update(memory_off_prediction=other, memory_off_nll=other_loss)
            details.append(detail)

        record = {
            "name": name,
            "split": x.split,
            "n": key[2],
            "case_id": case.case_id,
            "correct": sum(q["correct"] for q in details),
            "queries": len(details),
            "lags": [q.lag for q in x.queries],
            "query_metadata": details,
        }
        if delta is not None:
            record["intervened_write_position"] = x.queries[-1].write_position
            self.deltas[key] = max(self.deltas[key], delta)
            record["leakage_max_abs"] = delta
        if x.candidate_lags:
            obs = spacing.observe(
                case, {"model": first_logits}, diagnostics={"model": diagnostic or {}}
            )
            record.update(
                candidate_lags=x.candidate_lags,
                random_lags=x.random_lags,
                temporal=obs.metadata,
                temporal_scores=obs.scores["model"],
            )
            if name == "AT-Spacing":
                self.spacings.append(obs)
                self.by_spacing[obs.metadata["s"]].add(record["correct"], details[0]["nll"], True)
            elif name in ("AT1-seen", "AT1-holdout"):
                self.random_near.append(obs)
        elif diagnostic is not None:
            details[0].update(diagnostic)
        return record

    def report(self, task):
        def rows(table):
            return [table[k].row(k) for k in sorted(table)]

        cells = rows(self.cells)
        offsets = rows(self.offsets)
        validation = [v for k, v in self.cells.items() if k[0] == "validation"]
        checks = [
            {
                "name": k[0],
                "split": k[1],
                "n": k[2],
                "sequences": self.cells[k].sequences,
                "max_abs": delta,
                "memory_off": k in self.off,
            }
            for k, delta in self.deltas.items()
        ]
        result = {
            "cells": cells,
            "by_offset": offsets,
            "load_at_query_counts": dict(self.loads),
            "intervening_write_counts": dict(self.intervening),
            "capacity_curve": _curves(cells, offsets if task == "A-T" else []),
            "validation_query_nll": sum(v.loss for v in validation)
            / sum(v.queries for v in validation),
            "leakage_ok": all(d <= TOLERANCE for d in self.deltas.values()),
            "leakage_checks": checks,
            "leakage_atol": TOLERANCE,
            "memory_off": rows(self.off),
            "replay_sequences": sum(r["sequences"] * (1 + r["memory_off"]) for r in checks),
        }
        # Reuse the offline reports' percentage units. Cross-model bootstrap
        # draws belong to paired analysis, not a single model's forward pass.
        if self.spacings:
            result["spacing"] = [
                dict(s=s, **totals.row(("AT-Spacing", "spacing", 2)))
                for s, totals in sorted(self.by_spacing.items())
            ]
            strata = {
                (r.metadata["s"], r.metadata["sign"], r.metadata["anchor"]) for r in self.spacings
            }
            if len(strata) == len(SPACINGS) * 4:
                result["spacing_report"] = spacing.spacing_report(
                    self.spacings, bootstrap_seed=0, draws=0
                )
        if self.random_near:
            result["random_near"] = spacing.random_near_report(
                self.random_near, bootstrap_seed=0, draws=0
            )
        return result


@torch.inference_mode()
def evaluate(
    model,
    directory: Path,
    *,
    seed: int,
    count: int,
    smoke: bool,
    batch_size: int = 8,
    gain_diagnostics: bool = False,
) -> dict:
    """Write paired.jsonl and return the evaluation section for the run report.

    count is histories per cell (per spacing for AT-Spacing). Smoke runs
    consume validation only. For designated far cells, change the last
    target value once per history and check that query's complete logits.
    A-K gain diagnostics use intact traces and an additional first-query
    memory replay on far A1 at N=16. T0 and T1 have no memory to measure.
    """
    if gain_diagnostics and model.task != "A-K":
        raise ValueError("gain diagnostics require A-K")
    gain = GainDiagnostics() if gain_diagnostics else None
    if count < 1 or batch_size < 1:
        raise ValueError("count and batch_size must be positive")
    directory.mkdir(parents=True, exist_ok=True)
    paired = directory / "paired.jsonl"
    summary = _Summary()
    digests = {}
    powers = {}
    training = model.training
    model.eval()
    try:
        with NamedTemporaryFile(mode="w", dir=directory, delete_on_close=False) as stream:
            for recipe in recipes(model.task, seed, count, smoke):
                name = "validation" if recipe["phase"] == "validation" else recipe["name"]
                digest = sha256()
                histories = 0
                cases = manifests.iter_cases(**recipe)
                for case, *outputs in _batches(
                    model,
                    name,
                    cases,
                    batch_size,
                    powers,
                    gain=None if model.variant in ("T0", "T1") else gain,
                ):
                    digest.update(manifests.fingerprint(case))
                    histories += 1
                    record = summary.record(name, case, *outputs)
                    stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
                digests[name] = {
                    "recipe": recipe,
                    "histories": histories,
                    "sha256": digest.hexdigest(),
                }
            result = dict(summary.report(model.task), manifests=digests, paired_file=paired.name)
            if gain is not None:
                result["gain_diagnostics"] = gain.report()
                result["replay_sequences"] += gain.sequences
            stream.close()
            Path(stream.name).replace(paired)
            return result
    finally:
        model.train(training)
