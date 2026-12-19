"""Frozen S32 versus M0 final screen. Prior controls and 245 custody belong to the worker."""

import json
from contextlib import ExitStack
from pathlib import Path

import torch

from eval import cg_k_controls as controls
from eval import cg_k_v2_final as v2
from eval import decision, frozen, screen
from eval import shared_endpoint as endpoint
from eval import shared_endpoint_reads as reads
from eval.shared_signal import _finite
from eval.state_memory import cache_bytes
from slrn.shared_model import NAMESPACE

_SEED = 82


def _cache(cache, kind, shared, off):
    """Enforce the physical layout on every forward, including both leakage replays."""
    positions = torch.arange(480, 512, device=kind.device).expand(len(kind), -1)
    shapes = ((32, 12), None) if shared else ((16, 16), (16, 16))
    tensors = []
    for block, shape in zip(cache, shapes, strict=True):
        kv, state = block.kv, block.state
        if (
            block.memory_off != off
            or not torch.equal(kv.positions, positions)
            or kv.positions.dtype != torch.long
            or kv.keys.shape != (len(kind), 2, 32, 64)
            or kv.values.shape != kv.keys.shape
        ):
            raise ValueError("unexpected local KV cache or memory-off flag")
        tensors.extend((kv.keys, kv.values))
        if shape is None:
            if state is not None:
                raise ValueError("duplicate shared matrix")
        elif state is None or state.shape != (len(kind), *shape):
            raise ValueError("unexpected matrix cache")
        else:
            tensors.append(state)
    _finite(*tensors)


def _padding(model, inputs, cache):
    pad = {k: v[:, :1] for k, v in inputs.items()}
    valid = torch.zeros_like(pad["kind"], dtype=torch.bool)

    def contents(block):
        return [block.kv.positions, block.kv.keys, block.kv.values] + (
            [] if block.state is None else [block.state]
        )

    before = [[x.clone() for x in contents(b)] for b in cache]
    logits, after = model(**pad, valid=valid, reset=~valid, cache=cache)
    if logits.count_nonzero():
        raise ValueError("nonzero padded logits")
    for old, b in zip(before, after, strict=True):
        if b.memory_off or any(
            not torch.equal(x, y) for x, y in zip(old, contents(b), strict=True)
        ):
            raise ValueError("padded reset changed live cache")


class _Memory(v2._Memory):
    """Keep the v2 batch interface and capture only selected first-query traces."""

    traces = None

    def __call__(self, *, memory_off, **inputs):
        self.check()
        kind = inputs["kind"]
        if kind.size(1) != 512 or inputs["lag"].any():
            raise ValueError("expected length-512 public A-K inputs")
        capture = self.traces if self.traces == [] and not memory_off else None
        logits, cache = self.model(**inputs, memory_off=memory_off, traces=capture)
        if logits.dtype != torch.float32 or logits.shape != (*kind.shape, 256):
            raise ValueError("expected FP32 byte logits")
        shared = self.variant == "S32"
        _cache(cache, kind, shared, memory_off)
        if capture is not None:
            for tr, block in zip(capture, cache, strict=True):
                _finite(tr.states, tr.reads, tr.writes, tr.local)
                if block.state is not None and not torch.equal(block.state, tr.states[:, -1]):
                    raise ValueError("trace and cached matrix disagree")
        if self.cost is None:
            state, kv = cache_bytes(cache, len(kind))
            if state != ([1536, 0] if shared else [1024, 1024]) or kv != [33024, 33024]:
                raise ValueError("unexpected cache bytes")
            self.check()
            _padding(self.model, inputs, cache)
            self.cost = {
                "state_bytes_per_block": state,
                "kv_and_position_bytes_per_block": kv,
                "padding_ok": True,
            }
        return logits, cache

    def score(self, name, batch, leakage, swapped, out):
        samples = [case.sample for case in batch]
        if name == "A1" and (swapped or any(s.n_writes == 1 for s in samples)):
            self.traces = []
        results = list(screen._batch(self, batch, self.device, leakage, None))
        rows = [self.summary.record(name, *result) for result in results]
        if self.traces is not None:
            logits = torch.stack([x[2] for x in results])
            reads.observe(self, samples, swapped, logits, rows)
        for row in rows:
            data = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
            self.digest.update(data)
            out.write(data)


def _stream_audit(audit):
    # v2._stream hardcodes its seed only in the three edit dictionary labels.
    # Supply the corresponding 82 commitments, never any historical edit hashes.
    edits = {}
    for family in ("A1 exchange", "A1 leakage", "A2-H2-K leakage"):
        key = f"seed {_SEED} {family}"
        if key not in audit["interventions"]:
            raise ValueError(f"missing intervention receipt for {key}")
        edits[f"seed {v2._SEED} {family}"] = audit["interventions"][key]
    return dict(audit, interventions=edits)


def _phase(root, arms, recipes, cases, audit, seen, records, check, mode, *, stream=v2._stream):
    with ExitStack() as stack:
        outputs = {a: stack.enter_context((root / a / "paired.jsonl").open(mode)) for a in arms}
        for recipe in recipes:
            for name, batch, leakage, swapped in stream(recipe, cases, audit, seen, check):
                for a, arm in arms.items():
                    arm.score(name, batch, leakage, swapped, outputs[a])
            records[name] = audit["manifests"][name]
    return {
        a: (
            root / a,
            dict(arm.summary.report("A-K"), paired_file="paired.jsonl", manifests=dict(records)),
            arm.digest.hexdigest(),
        )
        for a, arm in arms.items()
    }


def _lock(inputs, check):
    reference, locked = None, {}
    for a, (path, ev, digest) in inputs.items():
        cells = {decision._key(c): c for c in ev["cells"]}
        reference, _, _ = decision._paired(
            "A-K", path, ev, cells, reference, digest, on_row=lambda row: check()
        )
        locked[a] = {
            "cells": ev["cells"],
            "validation_query_nll": ev["validation_query_nll"],
            "prefix_sha256": digest,
            "prefix_bytes": (path / "paired.jsonl").stat().st_size,
        }
    return locked


@torch.inference_mode()
def _run(models, folder, audit, check, cases, count):
    check()
    if set(models) != set(endpoint.ARMS):
        raise ValueError("expected S32 and M0")
    for a, m in models.items():
        if (
            (m.name, m.variant, m.task, m.permutation) != (a, f"{NAMESPACE}/{a}", "A-K", "P1")
            or len(m.blocks) != 2
            or any(hasattr(b, "read_gain") for b in m.blocks)
            or any(p.dtype != torch.float32 for p in m.parameters())
        ):
            raise ValueError(f"invalid memory model for {a}")
    if audit["namespace"] != NAMESPACE or audit["data_seed"] != _SEED:
        raise ValueError("wrong shared evaluation audit")
    commitments = _stream_audit(audit)
    root = Path(folder) / "screen"
    root.mkdir(mode=0o700)
    recipes = frozen.recipes("A-K", _SEED, count)
    hashes, records, seen = {}, {}, set()
    arms = {a: _Memory(models[a], check) for a in endpoint.ARMS}
    with ExitStack() as stack:
        for a, arm in arms.items():
            (root / a).mkdir()
            stack.callback(arm.model.train, arm.model.training)
            arm.model.eval()

        def phase(recipes, mode):
            return _phase(root, arms, recipes, cases, commitments, seen, records, check, mode)

        locked = _lock(phase(recipes[:1], "xb"), check)
        hashes["validation.json"] = controls._write(root / "validation.json", locked)
        inputs = phase(recipes[1:], "ab")
        result, swaps = endpoint.read(inputs, count, check)
        summaries = {}
        for a, (path, ev, digest) in inputs.items():
            check()
            hashes[f"{a}/paired.jsonl"] = digest
            probe = reads.probe(arms[a].model)
            hashes[f"{a}/probe.json"] = controls._write(path / "probe.json", probe)
            extra = sum(c["histories"] for c in swaps[a].values())
            ev["replays"] = {
                "memory_off": ev["replay_sequences"],
                "exchange": extra,
                "target_only": extra,
            }
            ev["replay_sequences"] = sum(ev["replays"].values())
            common = {
                "variant": models[a].variant,
                **arms[a].cost,
                "first_query": swaps[a],
                "probe": endpoint.ranks(probe["ranks"]),
            }
            report = dict(common, evaluation=ev, paired_sha256=digest)
            hashes[f"{a}/report.json"] = controls._write(path / "report.json", report)
            summaries[a] = {
                **common,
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
            }
    result.update(
        namespace=NAMESPACE,
        data_seed=_SEED,
        models=summaries,
        manifests=records,
        ordered_ids_sha256={k: audit["ordered_ids_sha256"][k] for k in records},
        files_sha256=hashes,
    )
    for name, digest in hashes.items():
        check()
        controls._verify(root / name, digest)
    check()
    result["decision_sha256"] = controls._write(root / "decision.json", result)
    return result


def evaluate(models, folder, audit, check):
    """Score the worker's final pair. All file receipts are relative to folder/screen."""
    from data.shared_retrieval import cases

    return _run(models, folder, audit, check, cases, 1000)
