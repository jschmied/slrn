"""Lock both validations, then join the full paired screen with the first-query replays."""

import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from itertools import batched, groupby
from pathlib import Path

import torch

from data import cg_k, functional, gain_audit, manifests
from eval import cg_k_controls as controls
from eval import decision, frozen, functional_path, screen
from eval import functional_decision as endpoint
from eval import shared_endpoint_reads as reads
from eval.shared_endpoint import ARMS, ranks
from eval.shared_final import _lock, _Memory, _phase
from slrn.functional_model import NAMESPACE


def _stream(recipe, cases, audit, seen, check):
    name = "validation" if recipe["phase"] == "validation" else recipe["name"]
    ids, fingerprint = sha256(), sha256()
    counts, edit_counts = Counter(), Counter()
    edits = defaultdict(sha256)

    def commit(kind, sample):
        label = f"seed 92 {name} {kind}"
        edits[label].update(gain_audit._public_bytes(sample))
        edit_counts[label] += 1

    def group(case):
        key = name, case.sample.split, case.sample.n_writes
        load = key[2] if name == "A1" and key[2] in endpoint.CAUSAL else None
        return key in controls._EDITS, load

    for (leakage, load), rows in groupby(cases(name, check), group):
        for batch in batched(rows, 32):
            check()
            replacements = []
            for case in batch:
                if case.source != recipe["name"] or case.phase != recipe["phase"]:
                    raise ValueError(f"wrong stream for {name}")
                if not case.case_id or case.case_id in seen or case.intervention is not None:
                    raise ValueError(f"invalid or duplicate history in {name}")
                seen.add(case.case_id)
                ids.update(case.case_id.encode())
                fingerprint.update(manifests.fingerprint(case))
                sample = case.sample
                key = name, sample.split, sample.n_writes
                if load is not None:
                    alternative = functional.payload(sample, counts[key])
                    commit("payload", alternative)
                    commit("no-op", sample)
                    replacements.append(alternative)
                counts[key] += 1
                for kind, edited in cg_k._edits(92, name, sample):
                    commit(kind, edited)
            yield name, batch, leakage, replacements
    expected = {key: recipe["count"] for key in decision._grid("A-K") if key[0] == name}
    record = {"recipe": recipe, "histories": counts.total(), "sha256": fingerprint.hexdigest()}
    if (
        counts != expected
        or record != audit["manifests"][name]
        or ids.hexdigest() != audit["ordered_ids_sha256"][name]
    ):
        raise ValueError(f"{name} manifest or ordered IDs differ from audit")
    actual = {
        k: {"count": edit_counts[k], "public_sha256": h.hexdigest()} for k, h in edits.items()
    }
    if actual != {
        k: v for k, v in audit["interventions"].items() if k.startswith(f"seed 92 {name} ")
    }:
        raise ValueError(f"intervention mismatch for {name}")


class _Arm(_Memory):
    def score(self, name, batch, leakage, replacements, out):
        results = list(screen._batch(self, batch, self.device, leakage, None))
        rows = [self.summary.record(name, *result) for result in results]
        if replacements:
            extra = functional_path.batch(
                self.model,
                [case.sample for case in batch],
                replacements,
                torch.stack([x[2] for x in results]),
                self.check,
            )
            for row, edit in zip(rows, extra, strict=True):
                # Keep the decomposition statistics and coefficients. The full vectors
                # were used for reconstruction and are redundant in the paired files.
                stages = [edit["summed"]]
                for matrix in edit["interference"]:
                    stages.extend((matrix["matched"], matrix["projected"]))
                for stage in stages:
                    for field in ("target", "other", "wrong_key_read"):
                        del stage[field]
                row["causal"] = dict(edit, case_id=row["case_id"])
        for row in rows:
            data = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
            self.digest.update(data)
            out.write(data)


def _match(row):
    edit, q = row["causal"], row["query_metadata"][0]
    full = edit["paths"]["11"]["old"]
    if (
        edit["case_id"] != row["case_id"]
        or edit["target"] != q["target"]
        or edit["target_write"] != q["write_position"]
        or edit["query"] != q["position"]
        or full["prediction"] != q["prediction"]
        or not math.isclose(full["nll"], q["nll"], abs_tol=1e-5, rel_tol=1e-5)
    ):
        raise ValueError("first query differs from intact screen")
    return edit


def _read(inputs, count, check):
    reference, changes, paired = {}, defaultdict(Counter), defaultdict(list)
    causal = {a: defaultdict(list) for a in ARMS}
    cells = {}
    for a in ARMS:
        _, ev, _ = inputs[a]
        cells[a] = {decision._key(c): c for c in ev["cells"]}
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
            if (name == "A1" and n in endpoint.CAUSAL) != ("causal" in row):
                raise ValueError("invalid causal coverage")
            if "causal" in row:
                causal[arm][n].append(_match(row))
            case = row["case_id"]
            if arm == "S32":
                reference[case] = hits
            else:
                left = reference.pop(case)
                deltas = [s - m for s, m in zip(left, hits, strict=True)]
                changes[key].update(gained=deltas.count(1), lost=deltas.count(-1))
                if name == "A1" and n in endpoint.PRIMARY:
                    if len(hits) != 8:
                        raise ValueError("incomplete primary history")
                    paired[n].append((sum(left) / 8, sum(hits) / 8))

        return observe

    _, _, leakage = decision._read_pairs("A-K", {a: inputs[a] for a in ARMS}, count, collector)
    if reference:
        raise ValueError("unmatched histories")
    comparisons, near = [], {}
    for key in sorted(changes):
        s, m = (cells[a][key] for a in ARMS)
        delta = changes[key]["gained"] - changes[key]["lost"]
        comparisons.append(
            dict(
                name=key[0],
                split=key[1],
                n=key[2],
                queries=s["queries"],
                **changes[key],
                difference_pp=100 * delta / s["queries"],
                nll_change=s["nll"] - m["nll"],
            )
        )
        if key[0] == "A-Near":
            near[key[2]] = (s["accuracy"], m["accuracy"])
    result = endpoint.decide(paired, near, causal, leakage, check)
    result["paired_changes"] = comparisons
    return result


@torch.inference_mode()
def _run(models, folder, audit, check, cases, count):
    check()
    if set(models) != set(ARMS):
        raise ValueError("expected S32 and M0")
    for a, m in models.items():
        if (
            (m.name, m.variant, m.task, m.permutation) != (a, f"{NAMESPACE}/{a}", "A-K", "P1")
            or len(m.blocks) != 2
            or any(hasattr(b, "read_gain") for b in m.blocks)
            or any(p.dtype != torch.float32 for p in m.parameters())
        ):
            raise ValueError(f"invalid memory model for {a}")
    if audit["namespace"] != NAMESPACE or audit["data_seed"] != 92:
        raise ValueError("wrong functional evaluation audit")
    root = Path(folder) / "screen"
    root.mkdir(mode=0o700)
    recipes = frozen.recipes("A-K", 92, count)
    hashes, records, seen = {}, {}, set()
    arms = {a: _Arm(models[a], check) for a in ARMS}
    with ExitStack() as stack:
        for a, arm in arms.items():
            (root / a).mkdir()
            stack.callback(arm.model.train, arm.model.training)
            arm.model.eval()

        def phase(recipes, mode):
            return _phase(
                root, arms, recipes, cases, audit, seen, records, check, mode, stream=_stream
            )

        locked = _lock(phase(recipes[:1], "xb"), check)
        hashes["validation.json"] = controls._write(root / "validation.json", locked)
        inputs = phase(recipes[1:], "ab")
        result = _read(inputs, count, check)
        summaries = {}
        for a, (path, ev, digest) in inputs.items():
            check()
            hashes[f"{a}/paired.jsonl"] = digest
            probe = reads.probe(arms[a].model)
            hashes[f"{a}/probe.json"] = controls._write(path / "probe.json", probe)
            extra = len(endpoint.CAUSAL) * count
            ev["replays"] = {
                "memory_off": ev["replay_sequences"],
                "causal_native": 2 * extra,
                "causal_off": 2 * extra,
            }
            ev["replay_sequences"] = sum(ev["replays"].values())
            common = {
                "variant": models[a].variant,
                **arms[a].cost,
                "first_query_reconstructions": 8 * count + 4 * (extra - count),
                "probe": ranks(probe["ranks"]),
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
        data_seed=92,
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
    return _run(models, folder, audit, check, functional.cases, 1000)
