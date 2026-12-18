"""Regenerate the two pinned streams and verify ordered first-query receipts."""

import csv
import math
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import chain

from data import manifests
from data.gain_audit import _public_bytes
from eval.d0_inputs import RESULTS, _check
from slrn.checkpoint import ResumeState


def _select(stream, count, expected, *, evaluation):
    digest = sha256()
    selected = []
    first = total = 0
    for total, case in enumerate(stream, 1):
        digest.update(manifests.fingerprint(case))
        s = case.sample
        if s.split != "far" or (evaluation and s.n_writes != 16):
            continue
        if evaluation and selected and total != first + len(selected):
            raise ValueError(f"{case.case_id} noncontiguous A1 batch group")
        if not selected:
            first = total
        try:
            manifests.check_sample(s, full_load=evaluation)
            if s.lag.any() or case.intervention is not None or s.candidate_lags:
                raise ValueError("unexpected age, pairing or time task")
        except ValueError as exc:
            raise ValueError(f"{case.case_id} {exc}") from exc
        selected.append(case)
    _check("histories", total, count)
    _check("stream SHA-256", digest.hexdigest(), expected)
    return selected


def _inventory(evaluation, fit):
    seen = {}
    records = {}
    for split, cases in (("evaluation", evaluation), ("fit", fit)):
        rows = []
        ordered = sha256()
        for case in cases:
            public = sha256(_public_bytes(case.sample)).hexdigest()
            if public in seen:
                raise ValueError(f"public history overlap {seen[public]} and {case.case_id}")
            seen[public] = case.case_id
            ordered.update(manifests.fingerprint(case))
            rows.append({"case_id": case.case_id, "public_sha256": public})
        records[split] = {"ordered_sha256": ordered.hexdigest(), "rows": rows}
    return records


def regenerate(audit):
    a1 = audit["manifests"]["A1"]
    evaluation = _select(manifests.iter_cases(**a1["recipe"]), 8000, a1["sha256"], evaluation=True)
    _check("A1 N=16", len(evaluation), 1000)
    prefix = chain.from_iterable(ResumeState("A-K", 22).batches(977))
    fit = _select(prefix, 7816, audit["train_sha256"]["977"], evaluation=False)
    _check("far training prefix", len(fit), 2930)
    with (RESULTS / "training.csv").open() as f:
        loads = {int(r["n"]): int(r["sequences"]) for r in csv.DictReader(f) if r["split"] == "far"}
    _check("fit loads", dict(Counter(c.sample.n_writes for c in fit)), loads)
    return evaluation, fit, _inventory(evaluation, fit)


def match_cases(cases, saved):
    # Input verification has already compared all arms against this ordered reference.
    for i, (case, key) in enumerate(zip(cases, saved, strict=True)):
        _check(f"A1 case {i}", case.case_id, key)
        s = case.sample
        for j, (q, row) in enumerate(zip(s.queries, saved[key]["query_metadata"], strict=True)):
            fields = dict(asdict(q), lag=q.lag, target=s.targets[q.position].item())
            for name, value in fields.items():
                _check(f"{key} query {j} {name}", value, row[name])


def _error(name, actual, reference):
    error = abs(actual - reference)
    if not math.isfinite(error) or error > 2e-5 + 2e-5 * abs(reference):
        raise ValueError(f"{name}: got {actual}, expected {reference}, absolute error {error}")
    return error


def score_errors(arm, rows, saved):
    errors = {"intact": [], "target_only": []}
    for row, key in zip(rows, saved, strict=True):
        _check(f"{arm} case", row["case_id"], key)
        first = saved[key]["query_metadata"][0]
        _check(f"{arm} {key} prediction", row["prediction"], first["prediction"])
        for name, field in (("intact", "nll"), ("target_only", "target_only_nll")):
            errors[name].append(_error(f"{arm} {key} {name}", row[name], first[field]))
    return errors


def check_scores(arm, rows, saved):
    with (RESULTS / "first-query.csv").open() as f:
        reference = next(r for r in csv.DictReader(f) if r["arm"] == arm)
    _check(f"{arm} sequences", len(rows), int(reference["sequences"]))
    errors = score_errors(arm, rows, saved)
    checks = {"exact_predictions": len(rows)}
    for name, differences in errors.items():
        mean = math.fsum(r[name] for r in rows) / len(rows)
        expected = float(reference[f"{name}_nll"])
        _error(f"{arm} mean {name}", mean, expected)
        checks[name] = {"mean": mean, "reference": expected, "max_abs_error": max(differences)}
    return checks
