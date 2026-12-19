"""Frozen CG-K v2 memory screen. The stage worker enforces prior control and signal gates."""

import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from itertools import batched, groupby
from pathlib import Path

import numpy as np
import torch

from data import cg_k, cg_k_v2, gain_audit, manifests
from data.synthetic import LOADS
from eval import cg_k_controls as controls
from eval import cg_k_v2_exchange as exchange
from eval import decision, frozen, screen
from eval.state_memory import cache_bytes
from slrn.cg_k_v2 import ARMS, NAMESPACE

_ARMS = ARMS[:4]
_C, _Q = _ARMS[:2]
_SEED = 62
_DRAWS = 10_000


class _Memory:
    """Check the live cache on intact, memory-off and first-query forwards."""

    def __init__(self, model, check):
        self.model = model
        self.variant = model.name
        self.check = check
        self.cost = None
        self.device = next(model.parameters()).device
        self.summary = screen._Summary()
        self.digest = sha256()

    def __call__(self, *, memory_off, **inputs):
        self.check()
        kind = inputs["kind"]
        if kind.size(1) != 512 or inputs["lag"].any():
            raise ValueError("expected length-512 A-K inputs")
        logits, cache = self.model(**inputs, memory_off=memory_off)
        if logits.dtype != torch.float32 or logits.shape != (*kind.shape, 256) or len(cache) != 2:
            raise ValueError("expected FP32 byte logits and two caches")
        positions = torch.arange(480, 512, device=self.device).expand(len(kind), -1)
        for block, saved in zip(self.model.blocks, cache, strict=True):
            kv = saved.kv
            if (
                saved.memory_off != memory_off
                or saved.state is None
                or saved.state.shape != (len(kind), *block.memory.state_shape)
                or not torch.equal(kv.positions, positions)
                or kv.keys.shape != (len(kind), 2, 32, 64)
                or kv.values.shape != kv.keys.shape
            ):
                raise ValueError("unexpected memory cache")
            for x in (saved.state, kv.keys, kv.values):
                if x.dtype != torch.float32 or not x.isfinite().all():
                    raise FloatingPointError("expected finite FP32 cache")
        if self.cost is None:
            state, kv = cache_bytes(cache, len(kind))
            if state != [1024] * 2 or kv != [33024] * 2:
                raise ValueError("unexpected cache bytes")
            self._padding(inputs, cache)
            self.cost = {
                "state_bytes_per_block": state,
                "kv_and_position_bytes_per_block": kv,
                "padding_ok": True,
            }
        return logits, cache

    def _padding(self, inputs, cache):
        self.check()
        pad = {k: v[:, :1] for k, v in inputs.items()}
        logits, after = self.model(
            **pad, valid=torch.zeros_like(pad["kind"], dtype=torch.bool), cache=cache
        )
        if logits.count_nonzero():
            raise ValueError("nonzero padded logits")
        for a, b in zip(cache, after, strict=True):
            if (
                b.memory_off
                or b.state is None
                or not torch.equal(a.state, b.state)
                or any(
                    not torch.equal(getattr(a.kv, k), getattr(b.kv, k))
                    for k in ("positions", "keys", "values")
                )
            ):
                raise ValueError("padding changed memory cache")

    def score(self, name, batch, leakage, swapped, out):
        results = list(screen._batch(self, batch, self.device, leakage, None))
        records = [self.summary.record(name, *result) for result in results]
        if swapped:
            samples = [case.sample for case in batch]
            logits = torch.stack([result[2] for result in results])
            for row, edit in zip(
                records, exchange.replay(self, samples, swapped, logits), strict=True
            ):
                row["first_query"] = edit
        for row in records:
            line = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
            self.digest.update(line)
            out.write(line)


def _stream(recipe, cases, audit, seen, check):
    """Share one generated batch and the audited edit recipe across all arms."""
    name = "validation" if recipe["phase"] == "validation" else recipe["name"]
    ids, fingerprint = sha256(), sha256()
    counts = Counter()
    edits = defaultdict(sha256)
    edit_counts = Counter()
    no_ops = 0

    def group(case):
        key = name, case.sample.split, case.sample.n_writes
        return key in controls._EDITS, name == "A1" and key[2] in exchange.LOADS

    for (leakage, swap), group_cases in groupby(cases(name, check), group):
        for batch in batched(group_cases, 32):
            check()
            swapped = []
            for case in batch:
                if case.source != recipe["name"] or case.phase != recipe["phase"]:
                    raise ValueError(f"wrong stream for {name}")
                if not case.case_id or case.case_id in seen or case.intervention is not None:
                    raise ValueError(f"invalid or duplicate history in {name}")
                seen.add(case.case_id)
                ids.update(case.case_id.encode())
                fingerprint.update(manifests.fingerprint(case))
                sample = case.sample
                counts[name, sample.split, sample.n_writes] += 1
                # Same rule selector as the v2 audit. _edits consumes no RNG.
                for kind, edited in cg_k._edits(cg_k._SEED, name, sample):
                    label = f"seed {_SEED} {name} {kind}"
                    edits[label].update(gain_audit._public_bytes(edited))
                    edit_counts[label] += 1
                    if kind == "exchange":
                        no_ops += torch.equal(edited.value, sample.value)
                        swapped.append(edited)
            if len(swapped) != len(batch) * swap:
                raise ValueError("unexpected exchange coverage")
            yield name, batch, leakage, swapped
    expected = {key: recipe["count"] for key in decision._grid("A-K") if key[0] == name}
    record = {"recipe": recipe, "histories": counts.total(), "sha256": fingerprint.hexdigest()}
    if (
        counts != expected
        or record != audit["manifests"][name]
        or ids.hexdigest() != audit["ordered_ids_sha256"][name]
    ):
        raise ValueError(f"{name} manifest or ordered IDs differ from audit")
    for label, h in edits.items():
        if audit["interventions"].get(label) != {
            "count": edit_counts[label],
            "public_sha256": h.hexdigest(),
        }:
            raise ValueError(f"intervention mismatch for {label}")
    if name == "A1" and no_ops != audit["exchange_no_ops"]:
        raise ValueError("exchange no-op count differs from audit")


def _bootstrap(paired, check):
    """Resample whole rows (all four arms), in load order, then average the two strata."""
    rng = np.random.default_rng(61)
    # Both strata have exactly count histories. Query fractions are exact
    # multiples of 1/8. Pool before dividing to preserve the +3 pp boundary.
    values = np.stack([paired[n] for n in exchange.LOADS])
    differences = 100 * (values[:, :, 1] - values[:, :, 0])
    draws = np.empty((_DRAWS, len(exchange.LOADS)))
    cells = []
    for i, n in enumerate(exchange.LOADS):
        diff = differences[i]
        scratch = draws[:, i]
        for start in range(0, _DRAWS, 100):
            check()
            index = rng.integers(len(diff), size=(100, len(diff)))
            scratch[start : start + 100] = diff[index].sum(axis=1)
        cells.append(
            {
                "n": n,
                "histories": len(diff),
                "difference_pp": float(diff.mean()),
                "ci95_pp": np.percentile(
                    scratch / len(diff), [2.5, 97.5], method="linear"
                ).tolist(),
                "accuracy": dict(zip(_ARMS, values[i].mean(axis=0).tolist(), strict=True)),
            }
        )
    return {
        "name": "A1",
        "split": "far",
        "left": _Q,
        "right": _C,
        "bootstrap_seed": 61,
        "draws": _DRAWS,
        "cells": cells,
        "difference_pp": float(differences.mean()),
        "ci95_pp": np.percentile(
            draws.sum(axis=1) / differences.size, [2.5, 97.5], method="linear"
        ).tolist(),
    }


def _endpoints(means, paired, near, swaps, leakage, check):
    primary = _bootstrap(paired, check)
    isolated = {a: means[a]["A1", "far", 1] for a in _ARMS}
    floor = [a for a in (_C, _Q) if isolated[a] <= decision.CHANCE_LIMIT]
    joint = []
    for n in exchange.LOADS:
        c, q = (swaps[a][str(n)] for a in (_C, _Q))
        eligible = c["eligible"]
        if q["eligible"] != eligible:
            raise ValueError("unmatched exchange denominator")
        excess = q["both"] - c["both"]
        joint.append(
            {
                "n": n,
                "eligible": eligible,
                "excess_both": excess,
                "difference_pp": 100 * excess / eligible if eligible else None,
            }
        )
    changes = []
    for n in LOADS:
        c, q = near[n]
        gained, lost = (q & ~c).sum().item(), (c & ~q).sum().item()
        changes.append(
            {
                "n": n,
                "queries": c.size,
                "gained": gained,
                "lost": lost,
                "difference_pp": 100 * (gained - lost) / c.size,
            }
        )
    gates = {
        "leakage": not leakage,
        "isolated": not floor,
        "primary": primary["difference_pp"] >= 3 and primary["ci95_pp"][0] > 0,
        "exchange": all(x["excess_both"] > 0 for x in joint),
        "near": all(x["difference_pp"] >= -2 for x in changes),
    }
    return {
        "primary": primary,
        "isolated_accuracy": isolated,
        "isolated_failures": floor,
        "chance_limit": decision.CHANCE_LIMIT,
        "leakage_failures": leakage,
        "joint_exchange": joint,
        "near_changes": changes,
        "gates": gates,
        "descriptive": [
            decision._contrast(means, a, b, "A1", "far", exchange.LOADS)
            for a, b in ((_C, "D0"), (_Q, "M0"))
        ],
        "flag_followup": all(gates.values()),
    }


def _read(inputs, count, check):
    """Re-tabulate the same checksummed rows that will be retained for review."""
    primary = defaultdict(dict)
    near = defaultdict(dict)
    edits = defaultdict(lambda: defaultdict(list))

    def collector(arm):
        def observe(row):
            check()
            key = name, _, n = decision._key(row)
            if (key in controls._EDITS) != ("leakage_max_abs" in row):
                raise ValueError("wrong leakage coverage")
            if name == "A1" and n in exchange.LOADS:
                primary[n].setdefault(row["case_id"], {})[arm] = row["correct"] / row["queries"]
                edits[arm][str(n)].append(row["first_query"])
            if name == "A-Near" and arm in (_C, _Q):
                near[n].setdefault(row["case_id"], {})[arm] = [
                    bool(q["correct"]) for q in row["query_metadata"]
                ]

        return observe

    for _, ev, _ in inputs.values():
        for key in ("leakage_checks", "memory_off"):
            if {decision._key(c): c["sequences"] for c in ev[key]} != dict.fromkeys(
                controls._EDITS, count
            ):
                raise ValueError("incomplete memory-off checks")
    means, _, leakage = decision._read_pairs("A-K", inputs, count, collector)
    paired = {n: [[r[a] for a in _ARMS] for r in rows.values()] for n, rows in primary.items()}
    correctness = {
        n: [np.array([r[a] for r in rows.values()]) for a in (_C, _Q)] for n, rows in near.items()
    }
    swaps = {
        a: {n: exchange.summarize(rows) for n, rows in cells.items()} for a, cells in edits.items()
    }
    return _endpoints(means, paired, correctness, swaps, leakage, check), swaps


@torch.inference_mode()
def _run(models, folder, audit, check, cases, count):
    check()
    if set(models) != set(_ARMS):
        raise ValueError("expected all four memory arms")
    for a, model in models.items():
        if (
            (model.name, model.variant, model.task, model.permutation)
            != (a, f"{NAMESPACE}/{a}", "A-K", "P1")
            or len(model.blocks) != 2
            or any(hasattr(b, "read_gain") for b in model.blocks)
        ):
            raise ValueError(f"wrong memory model or gain for {a}")
    if audit["namespace"] != NAMESPACE or audit["data_seed"] != _SEED:
        raise ValueError("wrong final audit")
    root = Path(folder) / "screen"
    root.mkdir(mode=0o700)
    arms = {a: _Memory(models[a], check) for a in _ARMS}
    for a in arms:
        (root / a).mkdir()
    recipes = frozen.recipes("A-K", _SEED, count)
    seen = set()
    hashes = {}
    records = {}

    def score(phase, mode):
        with ExitStack() as stack:
            outputs = {}
            for a, arm in arms.items():
                outputs[a] = stack.enter_context((root / a / "paired.jsonl").open(mode))
                stack.callback(arm.model.train, arm.model.training)
                arm.model.eval()
            for recipe in phase:
                for name, batch, leakage, swapped in _stream(recipe, cases, audit, seen, check):
                    for a, arm in arms.items():
                        arm.score(name, batch, leakage, swapped, outputs[a])
                records[name] = audit["manifests"][name]
        return {
            a: (
                root / a,
                dict(
                    arm.summary.report("A-K"), paired_file="paired.jsonl", manifests=dict(records)
                ),
                arm.digest.hexdigest(),
            )
            for a, arm in arms.items()
        }

    # The validation receipt commits the exact prefix of each append-only paired file.
    reference = None
    locked = {}
    for a, (path, ev, checksum) in score(recipes[:1], "xb").items():
        cells = {decision._key(c): c for c in ev["cells"]}
        reference, _, _ = decision._paired(
            "A-K", path, ev, cells, reference, checksum, on_row=lambda row: check()
        )
        locked[a] = {
            "cells": ev["cells"],
            "validation_query_nll": ev["validation_query_nll"],
            "prefix_sha256": checksum,
            "prefix_bytes": (path / "paired.jsonl").stat().st_size,
        }
    hashes["validation.json"] = controls._write(root / "validation.json", locked)
    inputs = score(recipes[1:], "ab")
    result, swaps = _read(inputs, count, check)
    summaries = {}
    for a, (path, ev, checksum) in inputs.items():
        hashes[f"{a}/paired.jsonl"] = checksum
        extra = sum(cell["histories"] for cell in swaps[a].values())
        ev["replays"] = {
            "memory_off": ev["replay_sequences"],
            "exchange": extra,
            "target_only": extra,
        }
        ev["replay_sequences"] = sum(ev["replays"].values())
        common = {"variant": models[a].variant, **arms[a].cost, "first_query": swaps[a]}
        summaries[a] = dict(
            common,
            **{
                k: ev[k]
                for k in (
                    "cells",
                    "capacity_curve",
                    "validation_query_nll",
                    "leakage_ok",
                    "leakage_checks",
                    "memory_off",
                    "replays",
                    "replay_sequences",
                )
            },
        )
        report = dict(common, evaluation=ev, paired_sha256=checksum)
        hashes[f"{a}/report.json"] = controls._write(path / "report.json", report)
    result.update(
        namespace=NAMESPACE,
        data_seed=_SEED,
        models=summaries,
        manifests=records,
        ordered_ids_sha256={k: audit["ordered_ids_sha256"][k] for k in records},
        files_sha256=dict(hashes),
    )
    for filename, expected in hashes.items():
        check()
        controls._verify(root / filename, expected)
    check()
    result["decision_sha256"] = controls._write(root / "decision.json", result)
    return result


def evaluate(models, folder, audit, check):
    """Score the worker's four 1,220-update models in a fresh folder/screen.

    File hashes are relative to screen/. The decision hash is returned separately.
    The caller must enforce both prior gates. A leakage failure blocks follow-up.
    Integrity, numerical and deadline failures propagate without a decision.
    """
    return _run(models, folder, audit, check, cg_k_v2.cases, 1000)
