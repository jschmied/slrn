"""Paired native scores on six intermediate cells, joined to the standard endpoints."""

import json
import math
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import batched
from pathlib import Path

import torch

from data import aspect, gain_audit, manifests
from slrn import sweep_config
from slrn.aspect_run import ARMS, FITS, NAMESPACE
from slrn.cg_k_train import _json
from slrn.train import digest

from . import c2_screen, cg_k_controls, decision, screen
from .cg_k_v2_final import _Memory

_PAIRS = c2_screen._ASPECT_PAIRS
_COUNT = 1000


def _cell(key, scores, changes, count, pairs=_PAIRS):
    name, split, n = key
    queries = 8 * count
    models, paired = {}, {}
    for arm, row in scores.items():
        correct = row["correct"]
        if (
            (row["sequences"], row["queries"]) != (count, queries)
            or not 0 <= correct <= queries
            or row["accuracy"] != correct / queries
            or not math.isfinite(row["nll"])
            or row["nll"] < 0
        ):
            raise ValueError(f"invalid {arm} grid totals for {key}")
        models[arm] = {k: row[k] for k in ("correct", "accuracy", "nll")}
    for label, (a, b) in pairs.items():
        left, right = models[a], models[b]
        gained, lost = changes[label]["gained"], changes[label]["lost"]
        if (
            not 0 <= gained <= min(left["correct"], queries - right["correct"])
            or not 0 <= lost <= min(right["correct"], queries - left["correct"])
            or gained - lost != left["correct"] - right["correct"]
        ):
            raise ValueError(f"inconsistent paired grid totals for {label}")
        paired[label] = {
            "gained": gained,
            "lost": lost,
            "difference_pp": 100 * (gained - lost) / queries,
            "nll_change": left["nll"] - right["nll"],
        }
    return {
        "name": name,
        "split": split,
        "n": n,
        "sequences": count,
        "queries": queries,
        "models": models,
        "paired_changes": paired,
    }


def _endpoints(standard, audit, count, names=ARMS, pairs=_PAIRS, namespace=NAMESPACE):
    if (
        standard["namespace"] != namespace
        or standard["data_seed"] != audit["data_seed"]
        or standard["audit_sha256"] != digest(audit)
        or standard["manifests"] != audit["manifests"]
        or standard["ordered_ids_sha256"]
        != {name: audit["ordered_ids_sha256"][name] for name in audit["manifests"]}
        or set(standard["models"]) != set(names)
        or standard["decision_sha256"]
        != sha256(_json({k: v for k, v in standard.items() if k != "decision_sha256"})).hexdigest()
    ):
        raise ValueError("unmatched standard screen")

    def index(rows):
        table = {decision._key(r): r for r in rows}
        if len(rows) != len(table) or table.keys() != decision._grid("A-K"):
            raise ValueError("incomplete or duplicate standard cells")
        return table

    scores = {a: index(standard["models"][a]["cells"]) for a in names}
    changes = {label: index(standard["paired_changes"][label]) for label in pairs}
    for name, split in aspect.SPLITS.items():
        for n in (16, 32):
            key = name, split, n
            rows = {p: changes[p][key] for p in pairs}
            cell = _cell(key, {a: scores[a][key] for a in names}, rows, count, pairs)
            for label, metrics in cell["paired_changes"].items():
                row = rows[label]
                if row["queries"] != cell["queries"] or any(
                    row[k] != v for k, v in metrics.items()
                ):
                    raise ValueError(f"inconsistent standard comparison for {label}")
            yield cell


@dataclass
class _Prior:
    rows: BytesIO
    cells: dict
    names: tuple[str, ...]
    pairs: dict[str, tuple[str, str]]


def _prior(root, audit, standard, count, prior_specs=()):
    """The stage authenticates the parent report. Bind its exact grid bytes to this screen."""
    names = tuple(s.name for s in prior_specs) + ARMS
    namespace = sweep_config.NAMESPACE if prior_specs else NAMESPACE
    pairs = c2_screen._sweep_pairs(prior_specs) if prior_specs else _PAIRS
    report = json.loads((root / "report.json").read_bytes())
    grid, old = report["grid"], report["screen"]
    path = "grid/paired.jsonl"
    raw = (root / path).read_bytes()
    checksum = sha256(raw).hexdigest()
    if (
        report["passed"] is not True
        or report["files"][path] != checksum
        or grid["files_sha256"] != {path: checksum}
        or grid["namespace"] != namespace
        or grid["audit_sha256"] != digest(audit)
        or grid["data_seed"] != audit["data_seed"]
        or grid["standard_sha256"] != old["decision_sha256"]
        or old["models"] != {a: standard["models"][a] for a in names}
        or (prior_specs and old["paired_changes"].keys() != pairs.keys())
    ):
        raise ValueError("unmatched prior grid receipts")
    cells = {decision._key(c): c for c in grid["cells"]}
    if len(cells) != len(grid["cells"]):
        raise ValueError("duplicate prior grid cell")
    for cell in _endpoints(old, audit, count, names, pairs, namespace):
        if cells.pop(decision._key(cell), None) != cell:
            raise ValueError("unmatched prior grid endpoint")
    if set(cells) != {
        (name, split, n) for name, split in aspect.SPLITS.items() for n in aspect.LOADS
    }:
        raise ValueError("incomplete prior grid")
    return _Prior(BytesIO(raw), cells, names, pairs)


def _join(prior, row):
    line = prior.rows.readline()
    if not line:
        raise ValueError("incomplete prior grid rows")
    saved = json.loads(line)
    predictions, losses = saved.pop("predictions", {}), saved.pop("nll", {})
    if (
        _json(saved) != _json(row)
        or set(predictions) != set(prior.names)
        or set(losses) != set(prior.names)
    ):
        raise ValueError("unmatched prior grid history or arms")
    for a in prior.names:
        if (
            not isinstance(predictions[a], list)
            or not isinstance(losses[a], list)
            or len(predictions[a]) != 8
            or len(losses[a]) != 8
            or any(type(p) is not int or not 0 <= p < 256 for p in predictions[a])
            or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in losses[a])
        ):
            raise ValueError(f"invalid prior grid scores for {a}")
    return predictions, losses


def _score(arms, key, seed, count, seen, out, checksum, check, pairs=_PAIRS, prior=None):
    name, split, n = key
    names = (*arms, *prior.names) if prior else tuple(arms)
    comparisons = {**prior.pairs, **pairs} if prior else pairs
    totals = {a: screen._Totals() for a in names}
    changes = {p: {"gained": 0, "lost": 0} for p in comparisons}
    ids, fingerprints = sha256(), sha256()
    index = 0
    for batch in batched(aspect.cases(name, n, seed=seed, count=count), 32):
        check()
        rows = []
        for case in batch:
            aspect.validate(case, name, n, seed, index)
            index += 1
            x = case.sample
            public = sha256(gain_audit._public_bytes(x)).digest()
            if public in seen:
                raise ValueError("duplicate public grid history")
            seen.add(public)
            ids.update(case.case_id.encode())
            fingerprint = manifests.fingerprint(case)
            fingerprints.update(fingerprint)
            positions = [q.position for q in x.queries]
            row = {
                "name": name,
                "split": split,
                "n": n,
                "case_id": case.case_id,
                "fingerprint": fingerprint.hex(),
                "positions": positions,
                "writes": [q.write_position for q in x.queries],
                "targets": x.targets[positions].tolist(),
            }
            row["predictions"], row["nll"] = _join(prior, row) if prior else ({}, {})
            rows.append(row)
        for a, arm in arms.items():
            results = screen._batch(arm, batch, arm.device, False, None)
            for row, (case, scores, *_) in zip(rows, results, strict=True):
                predictions, targets, losses = zip(*scores, strict=True)
                if case.case_id != row["case_id"] or list(targets) != row["targets"]:
                    raise ValueError("unmatched grid queries")
                row["predictions"][a], row["nll"][a] = predictions, losses
        for row in rows:
            preds = row["predictions"]
            for a, total in totals.items():
                scores = zip(preds[a], row["targets"], row["nll"][a], strict=True)
                for i, (prediction, target, loss) in enumerate(scores):
                    total.add(int(prediction == target), loss, i == 0)
            for label, (a, b) in comparisons.items():
                for x, y, target in zip(preds[a], preds[b], row["targets"], strict=True):
                    changes[label]["gained"] += x == target != y
                    changes[label]["lost"] += y == target != x
            line = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
            checksum.update(line)
            out.write(line)
    if index != count:
        raise ValueError(f"incomplete grid coverage for {key}")
    scores = {a: t.row(key) for a, t in totals.items()}
    hashes = {"ordered_ids_sha256": ids.hexdigest(), "sha256": fingerprints.hexdigest()}
    if prior:
        old = _cell(key, {a: scores[a] for a in prior.names}, changes, count, prior.pairs)
        if dict(old, **hashes) != prior.cells[key]:
            raise ValueError(f"inconsistent prior grid summary for {key}")
    return dict(_cell(key, scores, changes, count, pairs), **hashes)


def _validate_models(models, specs, *, prior_specs=()):
    fresh = tuple(s.name for s in specs)
    names = fresh + tuple(s.name for s in prior_specs) + ARMS
    if len(set(names)) != len(names) or set(models) != set(fresh if prior_specs else names):
        if prior_specs:
            raise ValueError("expected only distinct new sweep fits")
        raise ValueError("expected all six aspect arms and exactly the requested fits")
    if not prior_specs:
        for a in ARMS:
            c2_screen._validate_model(a, models[a], NAMESPACE if a in FITS else c2_screen.NAMESPACE)
    for spec in specs:
        c2_screen._validate_sweep(spec, models[spec.name])
    return names


@torch.inference_mode()
def _run(
    models,
    folder,
    audit,
    check,
    standard,
    count,
    *,
    specs=(),
    prior_grid=None,
    prior_specs=(),
    extra_pairs=None,
):
    check()
    if not specs and (prior_specs or extra_pairs is not None):
        raise ValueError("expected new sweep specs")
    if bool(specs) != (prior_grid is not None):
        raise ValueError("sweep requires both specs and prior grid")
    names = _validate_models(models, specs, prior_specs=prior_specs)
    namespace, pairs = NAMESPACE, _PAIRS
    if specs:
        namespace = sweep_config.NAMESPACE
        pairs = c2_screen._sweep_pairs(specs, prior_specs=prior_specs, extra_pairs=extra_pairs)
    cells = list(_endpoints(standard, audit, count, names, pairs, namespace))
    for a, model in models.items():
        if standard["models"][a]["variant"] != model.variant:
            raise ValueError("grid model differs from standard screen")
    prior = _prior(Path(prior_grid), audit, standard, count, prior_specs) if specs else None
    path = Path(folder) / "grid/paired.jsonl"
    path.parent.mkdir(mode=0o700)
    checksum, seen = sha256(), set()
    with ExitStack() as stack:
        out = stack.enter_context(path.open("xb"))
        if specs:
            arms = {s.name: c2_screen._SweepArm(s, models[s.name], check) for s in specs}
        else:
            arms = {a: _Memory(c2_screen._Native(a, models[a]), check) for a in ARMS}
        for a in arms:
            model = models[a]
            stack.callback(model.train, model.training)
            model.eval()
        seed = audit["data_seed"]
        for name, split in aspect.SPLITS.items():
            for n in aspect.LOADS:
                key = name, split, n
                cells.append(
                    _score(arms, key, seed, count, seen, out, checksum, check, pairs, prior)
                )
        if prior and prior.rows.read(1):
            raise ValueError("unexpected extra prior grid rows")
    check()
    cg_k_controls._verify(path, checksum.hexdigest())
    return {
        "namespace": namespace,
        "data_seed": audit["data_seed"],
        "audit_sha256": digest(audit),
        "standard_sha256": standard["decision_sha256"],
        "cells": sorted(cells, key=lambda row: (row["split"], row["n"])),
        "files_sha256": {"grid/paired.jsonl": checksum.hexdigest()},
    }


def evaluate(models, folder, audit, check, standard):
    """Join the two standard endpoints without replaying them on any arm."""
    c2_screen._check_audit(audit, check)
    return _run(models, folder, audit, check, standard, _COUNT)


def sweep(
    models, folder, audit, check, standard, specs, prior_grid, *, prior_specs=(), extra_pairs=None
):
    """Join archived scores by query identity.

    With prior_specs, pass the previous sweep's screen directory as prior_grid
    and supply only the new scored models. Otherwise use the aspect screen
    and include all six aspect models alongside the new fits.
    """
    c2_screen._check_audit(audit, check)
    return _run(
        models,
        folder,
        audit,
        check,
        standard,
        _COUNT,
        specs=specs,
        prior_grid=prior_grid,
        prior_specs=prior_specs,
        extra_pairs=extra_pairs,
    )
