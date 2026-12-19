"""Paired native scores on six intermediate cells, joined to the standard endpoints."""

import json
import math
from contextlib import ExitStack
from hashlib import sha256
from itertools import batched
from pathlib import Path

import torch

from data import aspect, gain_audit, manifests
from slrn.aspect_run import ARMS, FITS, NAMESPACE
from slrn.cg_k_train import _json
from slrn.train import digest

from . import c2_screen, cg_k_controls, decision, screen
from .cg_k_v2_final import _Memory

_PAIRS = c2_screen._ASPECT_PAIRS


def _cell(key, scores, changes, count):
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
    for label, (a, b) in _PAIRS.items():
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


def _endpoints(standard, audit, count):
    if (
        standard["namespace"] != NAMESPACE
        or standard["data_seed"] != audit["data_seed"]
        or standard["audit_sha256"] != digest(audit)
        or standard["manifests"] != audit["manifests"]
        or standard["ordered_ids_sha256"]
        != {name: audit["ordered_ids_sha256"][name] for name in audit["manifests"]}
        or set(standard["models"]) != set(ARMS)
        or standard["decision_sha256"]
        != sha256(_json({k: v for k, v in standard.items() if k != "decision_sha256"})).hexdigest()
    ):
        raise ValueError("unmatched standard screen")

    def index(rows):
        table = {decision._key(r): r for r in rows}
        if len(rows) != len(table) or table.keys() != decision._grid("A-K"):
            raise ValueError("incomplete or duplicate standard cells")
        return table

    scores = {a: index(standard["models"][a]["cells"]) for a in ARMS}
    changes = {label: index(standard["paired_changes"][label]) for label in _PAIRS}
    for name, split in aspect.SPLITS.items():
        for n in (16, 32):
            key = name, split, n
            pairs = {p: changes[p][key] for p in _PAIRS}
            cell = _cell(key, {a: scores[a][key] for a in ARMS}, pairs, count)
            for label, metrics in cell["paired_changes"].items():
                row = pairs[label]
                if row["queries"] != cell["queries"] or any(
                    row[k] != v for k, v in metrics.items()
                ):
                    raise ValueError(f"inconsistent standard comparison for {label}")
            yield cell


def _score(arms, key, seed, count, seen, out, checksum, check):
    name, split, n = key
    totals = {a: screen._Totals() for a in ARMS}
    changes = {p: {"gained": 0, "lost": 0} for p in _PAIRS}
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
            rows.append(
                {
                    "name": name,
                    "split": split,
                    "n": n,
                    "case_id": case.case_id,
                    "fingerprint": fingerprint.hex(),
                    "positions": positions,
                    "writes": [q.write_position for q in x.queries],
                    "targets": x.targets[positions].tolist(),
                    "predictions": {},
                    "nll": {},
                }
            )
        for a, arm in arms.items():
            results = screen._batch(arm, batch, arm.device, False, None)
            for row, (case, scores, *_) in zip(rows, results, strict=True):
                predictions, targets, losses = zip(*scores, strict=True)
                if case.case_id != row["case_id"] or list(targets) != row["targets"]:
                    raise ValueError("unmatched grid queries")
                row["predictions"][a], row["nll"][a] = predictions, losses
                for i, (prediction, target, loss) in enumerate(scores):
                    totals[a].add(int(prediction == target), loss, i == 0)
        for row in rows:
            preds = row["predictions"]
            for label, (a, b) in _PAIRS.items():
                for x, y, target in zip(preds[a], preds[b], row["targets"], strict=True):
                    changes[label]["gained"] += x == target != y
                    changes[label]["lost"] += y == target != x
            line = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
            checksum.update(line)
            out.write(line)
    if index != count:
        raise ValueError(f"incomplete grid coverage for {key}")
    cell = _cell(key, {a: t.row(key) for a, t in totals.items()}, changes, count)
    return dict(cell, ordered_ids_sha256=ids.hexdigest(), sha256=fingerprints.hexdigest())


@torch.inference_mode()
def _run(models, folder, audit, check, standard, count):
    check()
    if set(models) != set(ARMS):
        raise ValueError("expected all six aspect arms")
    cells = list(_endpoints(standard, audit, count))
    for a, model in models.items():
        c2_screen._validate_model(a, model, NAMESPACE if a in FITS else c2_screen.NAMESPACE)
        if standard["models"][a]["variant"] != model.variant:
            raise ValueError("grid model differs from standard screen")
    path = Path(folder) / "grid/paired.jsonl"
    path.parent.mkdir(mode=0o700)
    checksum, seen = sha256(), set()
    with ExitStack() as stack:
        out = stack.enter_context(path.open("xb"))
        arms = {}
        for a in ARMS:
            model = models[a]
            stack.callback(model.train, model.training)
            model.eval()
            arms[a] = _Memory(c2_screen._Native(a, model), check)
        seed = audit["data_seed"]
        for name, split in aspect.SPLITS.items():
            for n in aspect.LOADS:
                key = name, split, n
                cells.append(_score(arms, key, seed, count, seen, out, checksum, check))
    check()
    cg_k_controls._verify(path, checksum.hexdigest())
    return {
        "namespace": NAMESPACE,
        "data_seed": audit["data_seed"],
        "audit_sha256": digest(audit),
        "standard_sha256": standard["decision_sha256"],
        "cells": sorted(cells, key=lambda row: (row["split"], row["n"])),
        "files_sha256": {"grid/paired.jsonl": checksum.hexdigest()},
    }


def evaluate(models, folder, audit, check, standard):
    """Join the two standard endpoints without replaying them on any arm."""
    c2_screen._check_audit(audit, check)
    return _run(models, folder, audit, check, standard, 1000)
