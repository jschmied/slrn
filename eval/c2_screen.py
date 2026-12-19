"""Native memory screens and paired comparisons on the functional histories."""

import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import torch

from data import functional, gain_audit
from slrn import aspect_run, functional_run, gain, sweep_config
from slrn.c2_gain import NAMESPACE
from slrn.train import digest

from . import cg_k_controls as controls
from . import decision, frozen, functional_final, screen
from .cg_k_v2_final import _Memory
from .gain_diagnostics import GainDiagnostics
from .shared_causal_decision import _metrics, _switch
from .shared_causal_path import _scores_for
from .shared_final import _lock, _phase
from .state_memory import cache_bytes

ARMS = ("C2-0", "Delta", "D0", "M0")
_PAIRS = {"D0": ("C2-0", "D0"), "M0": ("C2-0", "M0"), "Delta_vs_M0": ("Delta", "M0")}
_ASPECT_PAIRS = {
    f"{left}_vs_{right}": (left, right)
    for left, right in (("Delta-lowbeta", "Delta"), ("Delta-lowbeta", "M0"), ("M0-32x8", "M0"))
}
_DELTA = ("Delta", "Delta-lowbeta")
LOADS = (1, 4, 16, 32)


def _sweep_pairs(specs, *, prior_specs=(), extra_pairs=None):
    """Return only the requested comparisons, reserving historical receipt labels."""
    names = [s.name for s in (*specs, *prior_specs)] + list(aspect_run.ARMS)
    if not specs or len(set(map(str.casefold, names))) != len(names):
        raise ValueError("expected distinct new sweep arms")
    known = set(names)
    reserved = _PAIRS.keys() | _ASPECT_PAIRS.keys()
    if prior_specs:
        reserved.update(_sweep_pairs(prior_specs))
    pairs = {}

    def add(label, left, right):
        if (
            not isinstance(label, str)
            or not label
            or label in reserved
            or label in pairs
            or left == right
            or left not in known
            or right not in known
        ):
            raise ValueError(f"invalid sweep comparison {label}")
        pairs[label] = left, right

    for spec in specs:
        for ref in dict.fromkeys((spec.reference, "M0")):
            add(f"{spec.name}_vs_{ref}", spec.name, ref)
    if extra_pairs is not None:
        for label, (left, right) in extra_pairs.items():
            add(label, left, right)
    return pairs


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
        self.beta = defaultdict(list) if hasattr(self.blocks[0].memory, "W_beta") else None

    def __call__(self, **inputs):
        samples, self.samples = self.samples, None
        if samples is None:
            return self.model(**inputs)
        traces = []
        with ExitStack() as hooks:
            if self.beta is not None:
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


class _SweepArm(_Arm):
    """Retain the native per-forward cache checks and verify the spec's byte budget."""

    def __init__(self, spec, model, check):
        super().__init__(_Native(spec.name, model), check)
        # _Memory uses cost=None to trigger its fixed 1,024-byte check.
        self.cost = {
            "state_bytes_per_block": [spec.state_bytes] * 2,
            "kv_and_position_bytes_per_block": [33024] * 2,
            "padding_ok": False,
        }

    def __call__(self, *, memory_off, **inputs):
        logits, cache = super().__call__(memory_off=memory_off, **inputs)
        if not self.cost["padding_ok"]:
            state, kv = cache_bytes(cache, len(inputs["kind"]))
            if (
                state != self.cost["state_bytes_per_block"]
                or kv != self.cost["kv_and_position_bytes_per_block"]
            ):
                raise ValueError("unexpected sweep cache bytes")
            self._padding(inputs, cache)
            self.cost["padding_ok"] = True
        return logits, cache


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


def _read(inputs, count, check, pairs=_PAIRS, *, capture=None):
    if capture is not None and not capture.keys() <= inputs.keys():
        raise ValueError("unknown capture arm")
    # Keep one shared query order and one byte per arm per query.
    query_identity = itemgetter(
        "position", "write_position", "target", "lag", "load_at_query", "intervening_writes"
    )
    anchor = next(iter(inputs))
    histories, cells = [], {}
    scores = {a: defaultdict(bytearray) for a in inputs}
    order = {a: Counter() for a in inputs}
    causal = {a: defaultdict(list) for a in inputs}
    for arm, (_, ev, _) in inputs.items():
        cells[arm] = {decision._key(c): c for c in ev["cells"]}
        for field in ("memory_off", "leakage_checks"):
            if {decision._key(c): c["sequences"] for c in ev[field]} != dict.fromkeys(
                controls._EDITS, count
            ):
                raise ValueError("incomplete memory-off coverage")

    def collector(arm):
        index = 0

        def observe(row):
            nonlocal index
            check()
            key = name, _, n = decision._key(row)
            if (key in controls._EDITS) != ("leakage_max_abs" in row):
                raise ValueError("invalid leakage coverage")
            hits = tuple(q["correct"] for q in row["query_metadata"])
            if len(hits) != row["queries"] or sum(hits) != row["correct"]:
                raise ValueError("inconsistent query scores")
            identity = key, row["case_id"], tuple(map(query_identity, row["query_metadata"]))
            if arm == anchor:
                histories.append(identity)
            elif index >= len(histories) or identity != histories[index]:
                raise ValueError("unmatched paired history order")
            index += 1
            scores[arm][key].extend(hits)
            if name == "A1" and n in (16, 32):
                _record_order(order[arm], n, row["query_metadata"])
            if (name == "A1" and n in LOADS) != ("causal" in row):
                raise ValueError("invalid payload coverage")
            if "causal" in row:
                edit = functional_final._match(row)
                group = causal[arm][n]
                if edit["replacement"] != edit["target"] ^ (1 + len(group) % 255):
                    raise ValueError("wrong payload cycle")
                if arm != anchor:
                    other = causal[anchor][n][len(group)]
                    if any(
                        edit[k] != other[k]
                        for k in ("case_id", "query", "target_write", "target", "replacement")
                    ):
                        raise ValueError("unmatched payload pair")
                group.append(edit)
            if capture is not None and arm in capture and key == ("A1", "far", 32):
                capture[arm].append(row)

        return observe

    _, _, leakage = decision._read_pairs("A-K", inputs, count, collector)
    first = {a: {str(n): _metrics(causal[a][n], "11") for n in LOADS} for a in inputs}
    paired = {}
    for label, (lhs, rhs) in pairs.items():
        paired[label] = []
        for key in sorted(cells[lhs]):
            left, right = cells[lhs][key], cells[rhs][key]
            diff = [x - y for x, y in zip(scores[lhs][key], scores[rhs][key], strict=True)]
            row = {
                "name": key[0],
                "split": key[1],
                "n": key[2],
                "queries": left["queries"],
                "gained": diff.count(1),
                "lost": diff.count(-1),
                "difference_pp": 100 * sum(diff) / left["queries"],
                "nll_change": left["nll"] - right["nll"],
            }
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


def _prior(root, audit, check, base=None, *, prior_specs=()):
    """Load only the reports produced at this stage. Paired files are read once in _read."""
    namespace, names, expected = NAMESPACE, aspect_run.ARMS[len(aspect_run.FITS) :], ARMS
    if prior_specs:
        namespace = sweep_config.NAMESPACE
        names = tuple(s.name for s in prior_specs)
        expected = (*names, *aspect_run.ARMS)
    elif base is not None:
        namespace, names, expected = aspect_run.NAMESPACE, aspect_run.FITS, aspect_run.ARMS
    prior = json.loads((root / "decision.json").read_bytes())
    if (
        prior["namespace"] != namespace
        or prior["data_seed"] != 92
        or prior["audit_sha256"] != digest(audit)
        or prior["manifests"] != audit["manifests"]
        or prior["ordered_ids_sha256"]
        != {k: audit["ordered_ids_sha256"][k] for k in prior["manifests"]}
        or set(prior["models"]) != set(expected)
    ):
        raise ValueError("unmatched prior screen")
    if base is not None and (
        prior["payload_4"] != base["payload_4"]
        or any(prior["models"][a] != base["models"][a] for a in base["models"])
    ):
        raise ValueError("prior screens disagree on payloads or historical summaries")
    failures = [a for a in expected if prior["models"][a]["leakage_ok"] is not True]
    if prior["valid"] is not (not failures) or sorted(prior["leakage_failures"]) != sorted(
        failures
    ):
        raise ValueError("unmatched prior leakage status")
    hashes = prior["files_sha256"]
    expected_files = {"validation.json"} | {
        f"{a}/{file}" for a in names for file in ("report.json", "paired.jsonl")
    }
    if set(hashes) != expected_files:
        raise ValueError("unexpected prior screen receipts")
    controls._verify(root / "validation.json", hashes["validation.json"])
    for spec in prior_specs:
        summary = prior["models"][spec.name]
        if (
            summary["variant"] != f"{namespace}/{spec.name}"
            or summary["state_bytes_per_block"] != [spec.state_bytes] * 2
            or summary["kv_and_position_bytes_per_block"] != [33024] * 2
            or summary["padding_ok"] is not True
            or ("beta" in summary) != (spec.family == "delta")
            or ("alpha" in summary) != (spec.alpha is not None)
        ):
            raise ValueError(f"unmatched prior spec for {spec.name}")
    inputs = {}
    for a in names:
        check()
        path = root / a
        raw = (path / "report.json").read_bytes()
        if sha256(raw).hexdigest() != hashes[f"{a}/report.json"]:
            raise ValueError(f"changed prior report for {a}")
        report = json.loads(raw)
        ev, checksum = report["evaluation"], report["paired_sha256"]
        if (
            not isinstance(checksum, str)
            or checksum != hashes[f"{a}/paired.jsonl"]
            or ev["paired_file"] != "paired.jsonl"
            or ev["manifests"] != prior["manifests"]
            or _summary(report) != prior["models"][a]
        ):
            raise ValueError(f"inconsistent prior receipts for {a}")
        inputs[a] = path, ev, checksum
    return prior, inputs


def _summary(report):
    result = {k: v for k, v in report.items() if k not in ("evaluation", "paired_sha256")}
    for k in (
        "cells",
        "capacity_curve",
        "validation_query_nll",
        "leakage_ok",
        "leakage_checks",
        "memory_off",
        "replays",
        "replay_sequences",
    ):
        result[k] = report["evaluation"][k]
    return result


def _validate_model(a, m, namespace, *, spec=None):
    native = a in ("D0", "M0")
    variant = a if native else f"{namespace}/{a}"
    if (
        (m.variant, m.task, m.permutation) != (variant, "A-K", "P1")
        or (not native and m.name != a)
        or len(m.blocks) != 2
        or any(p.dtype != torch.float32 for p in m.parameters())
    ):
        raise ValueError(f"invalid model for {a}")
    if native:
        gain.check(m, gain.settings(a, init_seed=21, data_seed=22))
        return

    spectral = spec is not None and spec.family in sweep_config.SPECTRAL
    calibrated = a == "C2-0" or spectral or (spec is not None and spec.calibrated)
    for block in m.blocks:
        if not calibrated:
            if hasattr(block, "read_gain"):
                raise ValueError(f"unexpected gain for {a}")
            continue
        value = block._buffers.get("read_gain")
        if value is None or value.dtype != torch.float32 or value.ndim or value.requires_grad:
            raise ValueError(f"missing scalar gain buffer for {a}")
        scalar = value.item()
        if not math.isfinite(scalar) or scalar <= 0:
            raise ValueError(f"invalid gain for {a}")
    if spectral:
        width = 256 if spec.family == "d0_l2" else 2
        if any(getattr(b.memory, "width", None) != width for b in m.blocks):
            raise ValueError(f"invalid normalization for {a}")
    if a == "C2-0" or spectral:
        return

    if spec is None:
        delta, bias, gated = a in _DELTA, a == "Delta-lowbeta", False
        shape = (16, 16) if delta else (32, 8)
    else:
        delta, bias, gated = spec.family == "delta", spec.beta is not None, spec.alpha is not None
        shape = (spec.key_dim, spec.value_dim)
    for block in m.blocks:
        beta = getattr(block.memory, "W_beta", None)
        alpha = getattr(block.memory, "alpha_logit", None)
        if (
            block.memory.state_shape != shape
            or (beta is not None) != delta
            or (beta is not None and beta.bias is not None) != bias
            or (alpha is not None) != gated
            or (gated and (not delta or alpha.numel() != 1 or not alpha.isfinite().all()))
        ):
            raise ValueError(f"invalid memory for {a}")


def _validate_sweep(spec, model):
    _validate_model(spec.name, model, sweep_config.NAMESPACE, spec=spec)


@torch.inference_mode()
def _run(
    models,
    folder,
    audit,
    check,
    cases,
    count,
    *,
    prior_screen=None,
    specs=None,
    aspect_screen=None,
    sweep_screen=None,
    prior_specs=(),
    extra_pairs=None,
    capture=None,
):
    check()
    if (sweep_screen is not None) != bool(prior_specs):
        raise ValueError("sweep_screen and prior_specs must be supplied together")
    if specs is None and (prior_specs or extra_pairs is not None):
        raise ValueError("expected new sweep specs")
    names, namespace, pairs = ARMS, NAMESPACE, _PAIRS
    if specs is not None:
        names = tuple(s.name for s in specs)
        namespace = sweep_config.NAMESPACE
        pairs = _sweep_pairs(specs, prior_specs=prior_specs, extra_pairs=extra_pairs)
        if prior_screen is None or aspect_screen is None:
            raise ValueError("sweep requires both prior screens")
    elif prior_screen is not None:
        names, namespace, pairs = aspect_run.FITS, aspect_run.NAMESPACE, _ASPECT_PAIRS
    if (
        set(models) != set(names)
        or audit["namespace"] != functional_run.NAMESPACE
        or audit["data_seed"] != 92
    ):
        raise ValueError("wrong arms or functional audit")
    if specs is None:
        for a, m in models.items():
            _validate_model(a, m, namespace)
    else:
        for spec in specs:
            _validate_sweep(spec, models[spec.name])
    prior, history, receipts = None, {}, []
    if prior_screen is not None:
        prior, history = _prior(prior_screen, audit, check)
    if specs is not None:
        base = prior
        prior, additional = _prior(aspect_screen, audit, check, base)
        history = {**additional, **history}
        receipts = [(base, _PAIRS), (prior, _ASPECT_PAIRS)]
        if prior_specs:
            prior, additional = _prior(
                Path(sweep_screen), audit, check, prior, prior_specs=prior_specs
            )
            history = {**additional, **history}
            receipts.append((prior, _sweep_pairs(prior_specs)))
    archived = {label: pair for _, labels in receipts for label, pair in labels.items()}
    root = Path(folder) / "screen"
    root.mkdir(mode=0o700)
    recipes = frozen.recipes("A-K", 92, count)
    hashes, records, seen, extra = {}, {}, set(), {}
    if specs is None:
        arms = {a: _Arm(_Native(a, models[a]), check) for a in names}
    else:
        arms = {s.name: _SweepArm(s, models[s.name], check) for s in specs}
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
        if prior is not None and prior["payload_4"] != extra:
            raise ValueError("prior A1 far/4 payload digest mismatch")
        result, first, order = _read(
            {**inputs, **history}, count, check, {**pairs, **archived}, capture=capture
        )
        changes = result["paired_changes"]
        for receipt, labels in receipts:
            if {k: changes.pop(k) for k in labels} != receipt["paired_changes"]:
                raise ValueError("unmatched prior paired comparisons")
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
            if arms[a].model.beta is not None:
                common["beta"] = arms[a].model.beta_stats(count)
                if getattr(models[a].blocks[0].memory, "alpha_logit", None) is not None:
                    common["alpha"] = [
                        b.memory.alpha_logit.sigmoid().item() for b in models[a].blocks
                    ]
            report = dict(common, evaluation=ev, paired_sha256=checksum)
            hashes[f"{a}/report.json"] = controls._write(path / "report.json", report)
            summaries[a] = _summary(report)
        for a in history:
            summary = prior["models"][a]
            if summary["first_query"] != first[a] or summary["write_order"] != _write_order(
                order[a]
            ):
                raise ValueError(f"unmatched prior query summary for {a}")
            summaries[a] = summary
    result.update(
        namespace=namespace,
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


def _check_audit(audit, check):
    check()
    if digest(audit) != functional_run.AUDIT:
        raise ValueError("functional audit digest mismatch")


def evaluate(models, folder, audit, check):
    """Compare C2-0 with both references and Delta with M0."""
    _check_audit(audit, check)
    return _run(models, folder, audit, check, functional.cases, 1000)


def aspect(models, folder, audit, check, prior_screen):
    """Score only the two aspect fits. File receipts cover only this screen's outputs."""
    _check_audit(audit, check)
    return _run(
        models, folder, audit, check, functional.cases, 1000, prior_screen=Path(prior_screen)
    )


def sweep(
    models,
    folder,
    audit,
    check,
    specs,
    c2_screen,
    aspect_screen,
    *,
    sweep_screen=None,
    prior_specs=(),
    extra_pairs=None,
    capture=None,
):
    """Score new arms and join archived histories. Capture selected A1 far/32 rows in place."""
    _check_audit(audit, check)
    return _run(
        models,
        folder,
        audit,
        check,
        functional.cases,
        1000,
        specs=specs,
        prior_screen=Path(c2_screen),
        aspect_screen=Path(aspect_screen),
        sweep_screen=sweep_screen,
        prior_specs=prior_specs,
        extra_pairs=extra_pairs,
        capture=capture,
    )
