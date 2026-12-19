"""Native C2 gain and Delta comparisons on paired functional histories."""

import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from itertools import groupby
from pathlib import Path

import torch

from data import functional, gain_audit
from slrn import functional_run, gain
from slrn.c2_gain import NAMESPACE
from slrn.train import digest

from . import cg_k_controls as controls
from . import decision, frozen, functional_final, screen
from .cg_k_v2_final import _Memory
from .gain_diagnostics import GainDiagnostics
from .shared_causal_decision import _metrics, _switch
from .shared_causal_path import _scores_for
from .shared_final import _lock, _phase

ARMS = ("C2-0", "Delta", "D0", "M0")
_PAIRS = {"D0": ("C2-0", "D0"), "M0": ("C2-0", "M0"), "Delta_vs_M0": ("Delta", "M0")}
LOADS = (1, 4, 16, 32)


def _stream(recipe, cases, audit, seen, check, *, extra):
    """The audited stream can mix A1 loads 2, 4 and 8 in a batch."""
    index, edits = 0, sha256()
    for name, batch, leakage, replacements in functional_final._stream(
        recipe, cases, audit, seen, check
    ):
        if name != "A1" or replacements:
            yield name, batch, leakage, replacements
            continue
        for four, group in groupby(batch, lambda c: c.sample.n_writes == 4):
            rows = tuple(group)
            changed = []
            if four:
                for case in rows:
                    sample = functional.payload(case.sample, index)
                    edits.update(gain_audit._public_bytes(sample))
                    changed.append(sample)
                    index += 1
            yield name, rows, leakage, changed
    if recipe["name"] == "A1":
        if index != recipe["count"]:
            raise ValueError("incomplete A1 far/4 edits")
        extra.update(count=index, public_sha256=edits.hexdigest())


class _Native:
    """Expose the v2 cache-check interface without changing native reference models."""

    samples = None

    def __init__(self, name, model):
        self.name, self.model = name, model
        self.blocks, self.parameters = model.blocks, model.parameters
        self.gain = GainDiagnostics()
        self.beta = defaultdict(list)

    def __call__(self, **inputs):
        samples, self.samples = self.samples, None
        if samples is None:
            return self.model(**inputs)
        traces = []
        with ExitStack() as hooks:
            if self.name == "Delta":
                n = samples[0].n_writes
                for i, block in enumerate(self.blocks, 1):
                    values = self.beta[n, i]
                    hooks.enter_context(
                        block.memory.W_beta.register_forward_hook(
                            lambda module, args, out, group=values: group.append(out.flatten())
                        )
                    )
            result = self.model(**inputs, traces=traces)
        if len(traces) != 2 or inputs["memory_off"]:
            raise ValueError("expected both intact block traces")
        self.gain.observe("A1", samples, inputs["kind"], traces)
        return result

    def beta_stats(self, count):
        rows = []
        for n in LOADS:
            for i in (1, 2):
                raw = torch.cat(self.beta[n, i])
                if raw.numel() != count * n or not raw.isfinite().all():
                    raise ValueError("invalid Delta write coefficients")
                beta = raw.sigmoid().double()
                rows.append(
                    {
                        "n": n,
                        "block": i,
                        "writes": beta.numel(),
                        "mean": beta.mean().item(),
                        "min": beta.min().item(),
                        "max": beta.max().item(),
                    }
                )
        return rows

    def ratios(self, count):
        rows = self.gain.report()["read_local_rms"]
        if [(r["n"], r["block"], r["queries"]) for r in rows] != [
            (n, b, count * min(n, 8)) for n in LOADS for b in (1, 2)
        ]:
            raise ValueError("incomplete intact read measurements")
        for r in rows:
            power = self.gain.power["A1", "far", r["n"], r["block"]]
            r["read_rms"] = math.sqrt(power.read / (256 * power.queries))
            r["local_rms"] = math.sqrt(power.local / (256 * power.queries))
        return rows


class _Arm(_Memory):
    def score(self, name, batch, leakage, replacements, out):
        if replacements:
            self.model.samples = [c.sample for c in batch]
        results = list(screen._batch(self, batch, self.device, leakage, None))
        rows = [self.summary.record(name, *x) for x in results]
        if replacements:
            fields = [s.public() for s in replacements]
            inputs = {k: torch.stack([f[k] for f in fields]).to(self.device) for k in fields[0]}
            queries = [r["query_metadata"][0] for r in rows]
            ids = torch.arange(len(rows), device=self.device)
            times = torch.tensor([q["position"] for q in queries], device=self.device)
            edited = screen._forward(self, inputs, (ids, times))
            intact = torch.stack([x[2] for x in results])
            old = torch.tensor([q["target"] for q in queries])
            new = torch.stack(
                [s.value[q["write_position"]] for s, q in zip(replacements, queries, strict=True)]
            )
            before = _scores_for(intact, old, new, "old")
            after = _scores_for(edited, old, new, "new")
            for row, q, c, a, b in zip(rows, queries, new.tolist(), before, after, strict=True):
                row["causal"] = {
                    "case_id": row["case_id"],
                    "query": q["position"],
                    "target_write": q["write_position"],
                    "target": q["target"],
                    "replacement": c,
                    "paths": {"11": {"old": a, "new": b}},
                }
        for row in rows:
            line = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
            self.digest.update(line)
            out.write(line)


def _record_order(totals, n, queries):
    # All n writes precede every A1 query, so the first write has n - 1 successors.
    for q in queries:
        later = q["intervening_writes"]
        if not 0 <= later < n:
            raise ValueError("invalid A1 write order")
        half = "first" if later >= n // 2 else "second"
        totals[n, half, q["correct"]] += 1


def _write_order(totals):
    rows = []
    for n in (16, 32):
        for half in ("first", "second"):
            correct = totals[n, half, 1]
            queries = correct + totals[n, half, 0]
            rows.append(
                {
                    "n": n,
                    "half": half,
                    "queries": queries,
                    "correct": correct,
                    "accuracy": correct / queries if queries else None,
                }
            )
    return rows


def _read(inputs, count, check):
    reference, cells = {"C2-0": {}, "Delta": {}}, {}
    order = {a: Counter() for a in ARMS}
    changes = {label: defaultdict(Counter) for label in _PAIRS}
    causal = {a: defaultdict(list) for a in ARMS}
    for arm, (_, ev, _) in inputs.items():
        cells[arm] = {decision._key(c): c for c in ev["cells"]}
        for field in ("memory_off", "leakage_checks"):
            if {decision._key(c): c["sequences"] for c in ev[field]} != dict.fromkeys(
                controls._EDITS, count
            ):
                raise ValueError("incomplete memory-off coverage")

    def collector(arm):
        def observe(row):
            check()
            key = name, _, n = decision._key(row)
            if (key in controls._EDITS) != ("leakage_max_abs" in row):
                raise ValueError("invalid leakage coverage")
            hits = tuple(q["correct"] for q in row["query_metadata"])
            if len(hits) != row["queries"] or sum(hits) != row["correct"]:
                raise ValueError("inconsistent query scores")
            case = row["case_id"]
            if arm in reference:
                reference[arm][case] = hits
            for label, (left, right) in _PAIRS.items():
                if arm == right:
                    diff = [x - y for x, y in zip(reference[left][case], hits, strict=True)]
                    changes[label][key].update(gained=diff.count(1), lost=diff.count(-1))
            if name == "A1" and n in (16, 32):
                _record_order(order[arm], n, row["query_metadata"])
            if (name == "A1" and n in LOADS) != ("causal" in row):
                raise ValueError("invalid payload coverage")
            if "causal" in row:
                edit = functional_final._match(row)
                group = causal[arm][n]
                if edit["replacement"] != edit["target"] ^ (1 + len(group) % 255):
                    raise ValueError("wrong payload cycle")
                if arm != "C2-0":
                    other = causal["C2-0"][n][len(group)]
                    if any(
                        edit[k] != other[k]
                        for k in ("case_id", "query", "target_write", "target", "replacement")
                    ):
                        raise ValueError("unmatched payload pair")
                group.append(edit)

        return observe

    _, _, leakage = decision._read_pairs("A-K", inputs, count, collector)
    first = {a: {str(n): _metrics(causal[a][n], "11") for n in LOADS} for a in ARMS}
    paired = {}
    for label, (lhs, rhs) in _PAIRS.items():
        paired[label] = []
        for key, counts in sorted(changes[label].items()):
            left, right = cells[lhs][key], cells[rhs][key]
            row = dict(
                name=key[0],
                split=key[1],
                n=key[2],
                queries=left["queries"],
                **counts,
                difference_pp=100 * (counts["gained"] - counts["lost"]) / left["queries"],
                nll_change=left["nll"] - right["nll"],
            )
            if key[0] == "A1" and key[2] in LOADS:
                n = key[2]
                diffs = [
                    _switch(x, "11") - _switch(y, "11")
                    for x, y in zip(causal[lhs][n], causal[rhs][n], strict=True)
                ]
                a, b = first[lhs][str(n)], first[rhs][str(n)]
                row.update(
                    switch_gained=diffs.count(1),
                    switch_lost=diffs.count(-1),
                    switch_difference_pp=100 * sum(diffs) / count,
                    old_nll_change=a["old"]["nll"] - b["old"]["nll"],
                    new_nll_change=a["new"]["nll"] - b["new"]["nll"],
                )
            paired[label].append(row)
    return (
        {"valid": not leakage, "leakage_failures": leakage, "paired_changes": paired},
        first,
        order,
    )


@torch.inference_mode()
def _run(models, folder, audit, check, cases, count):
    check()
    if (
        set(models) != set(ARMS)
        or audit["namespace"] != functional_run.NAMESPACE
        or audit["data_seed"] != 92
    ):
        raise ValueError("wrong arms or functional audit")
    for a, m in models.items():
        variant = f"{NAMESPACE}/{a}" if a in ("C2-0", "Delta") else a
        if (
            (m.variant, m.task, m.permutation) != (variant, "A-K", "P1")
            or len(m.blocks) != 2
            or any(p.dtype != torch.float32 for p in m.parameters())
        ):
            raise ValueError(f"invalid model for {a}")
        if a in ("D0", "M0"):
            gain.check(m, gain.settings(a, init_seed=21, data_seed=22))
        elif a == "Delta":
            if m.name != a or any(
                hasattr(b, "read_gain") or not hasattr(b.memory, "W_beta") for b in m.blocks
            ):
                raise ValueError("expected ungained Delta blocks")
        elif m.name != a or any(
            "read_gain" not in b._buffers or b.read_gain.dtype != torch.float32 for b in m.blocks
        ):
            raise ValueError("missing C2 gain buffers")
    root = Path(folder) / "screen"
    root.mkdir(mode=0o700)
    recipes = frozen.recipes("A-K", 92, count)
    hashes, records, seen, extra = {}, {}, set(), {}
    arms = {a: _Arm(_Native(a, models[a]), check) for a in ARMS}
    with ExitStack() as stack:
        for a, m in models.items():
            (root / a).mkdir()
            stack.callback(m.train, m.training)
            m.eval()

        stream = partial(_stream, extra=extra)

        def phase(recipes, mode):
            return _phase(
                root,
                arms,
                recipes,
                cases,
                audit,
                seen,
                records,
                check,
                mode,
                stream=stream,
            )

        locked = _lock(phase(recipes[:1], "xb"), check)
        hashes["validation.json"] = controls._write(root / "validation.json", locked)
        inputs = phase(recipes[1:], "ab")
        result, first, order = _read(inputs, count, check)
        summaries = {}
        for a, (path, ev, checksum) in inputs.items():
            check()
            hashes[f"{a}/paired.jsonl"] = checksum
            ev["replays"] = {"memory_off": ev["replay_sequences"], "payload": len(LOADS) * count}
            ev["replay_sequences"] = sum(ev["replays"].values())
            common = dict(
                variant=models[a].variant,
                **arms[a].cost,
                first_query=first[a],
                write_order=_write_order(order[a]),
                read_local_rms=arms[a].model.ratios(count),
            )
            if a == "Delta":
                common["beta"] = arms[a].model.beta_stats(count)
            report = dict(common, evaluation=ev, paired_sha256=checksum)
            hashes[f"{a}/report.json"] = controls._write(path / "report.json", report)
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
    result.update(
        namespace=NAMESPACE,
        data_seed=92,
        audit_sha256=digest(audit),
        models=summaries,
        manifests=records,
        ordered_ids_sha256={k: audit["ordered_ids_sha256"][k] for k in records},
        payload_4=extra,
        files_sha256=hashes,
    )
    for name, checksum in hashes.items():
        check()
        controls._verify(root / name, checksum)
    check()
    result["decision_sha256"] = controls._write(root / "decision.json", result)
    return result


def evaluate(models, folder, audit, check):
    """Compare C2-0 with both references and Delta with M0. File keys are relative to folder/screen."""
    check()
    if digest(audit) != functional_run.AUDIT:
        raise ValueError("functional audit digest mismatch")
    return _run(models, folder, audit, check, functional.cases, 1000)
