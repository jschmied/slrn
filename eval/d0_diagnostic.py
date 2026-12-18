"""Offline A-K D0 diagnostic for the original 21/22 gain screen at update 977."""

import argparse
import json
import math
import platform
import time
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from data.manifests import Case
from data.synthetic import _events
from eval import d0_statistics
from eval.d0_cases import check_scores, match_cases, regenerate
from eval.d0_inputs import ARMS, ROOT, load_model, verify_inputs, verify_receipts
from eval.d0_probe import fit_probe
from eval.d0_replay import replay_batch
from slrn import gain
from slrn.model import ToyModel
from slrn.train import file_hash, prepare, revision, write_json


def _traces(rows):
    groups = {"overall": rows}
    for lo in range(128, 256, 32):
        groups[f"{lo}-{lo + 31}"] = [r for r in rows if lo <= r["lag"] < lo + 32]
    result = {}
    for label, group in groups.items():
        stats = {"histories": len(group), "means": {}, "undefined": {}}
        for key in rows[0]["trace"]:
            values = [r["trace"][key] for r in group if r["trace"][key] is not None]
            stats["means"][key] = math.fsum(values) / len(values) if values else None
            if len(values) != len(group):
                stats["undefined"][key] = len(group) - len(values)
        result[label] = stats
    return result


def _arm(model, evaluation, fit, batch_size, progress, saved=None):
    rows, features, labels = [], [], []
    arm = model.variant
    for batch in batched(evaluation, batch_size):
        progress("replay", arm=arm, offset=len(rows), cases=[c.case_id for c in batch])
        records, x, y = replay_batch(model, batch, saved)
        rows.extend(records)
        features.append(x)
        labels.append(y)
    progress("baseline", arm=arm)
    checks = check_scores(arm, rows, saved) if saved is not None else None
    progress("probe", arm=arm)
    correct, probe = fit_probe(model, fit, torch.cat(features), torch.cat(labels), batch_size)
    for row, hit in zip(rows, correct, strict=True):
        row["probe_correct"] = hit
    probe["native_accuracy"] = sum(r["native_correct"] for r in rows) / len(rows)
    return rows, {
        "baseline": checks,
        "trace": _traces(rows),
        "probe": probe,
        "batch_size": batch_size,
    }


def _fixture(i):
    writes = {j: (j + 1, (j + 11 * i) % 256) for j in range(16)}
    questions = {144 + 32 * (i % 4) + j: (j + i) % 16 for j in range(8)}
    return Case(f"fixture-{i}", _events(512, writes, questions, "far"))


def check():
    """Exercise all arms with handcrafted CPU inputs. No run directory is opened."""
    evidence = verify_receipts()
    prepare(21, "cpu")
    evaluation = [_fixture(i) for i in range(2)]
    fit = [_fixture(i) for i in range(2, 5)]
    rows = {}
    for arm in ARMS:
        torch.manual_seed(21)
        model = ToyModel(arm).eval()
        gain.install(model, gain.settings(arm, init_seed=21, data_seed=22))
        rows[arm], _ = _arm(model, evaluation, fit, 2, lambda *a, **kw: None)
    stats = d0_statistics._analyze(rows, 100)
    return {
        "status": "fixture_pass",
        "arms": ARMS,
        "contrasts": len(stats["contrasts"]),
        "original_revision": evidence["revision"],
    }


def _paired(out, rows):
    effects = d0_statistics.effects(rows)
    with (out / "paired.jsonl").open("x") as stream:
        for i, record in enumerate(rows["D0"]):
            line = {
                "case_id": record["case_id"],
                "lag": record["lag"],
                "arms": {arm: rows[arm][i] for arm in ARMS},
                "effects": {k: float(v[i]) for k, v in effects.items()},
            }
            stream.write(json.dumps(line, allow_nan=False) + "\n")


def run(runs, out):
    if out.resolve().is_relative_to(runs.resolve()) or out.resolve().is_relative_to(ROOT):
        raise ValueError("use a fresh directory outside the source and input trees")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    stage = {}

    def progress(name, **details):
        stage.clear()
        stage.update(stage=name, **details)
        write_json(out / "status.json", dict(status="running", **stage))

    try:
        progress("evidence")
        commit, dirty = revision()
        if not commit or dirty:
            raise ValueError("use a clean Git checkout for the analysis revision")
        evidence = verify_receipts()
        provenance = dict(
            revision=commit,
            modules={p.name: file_hash(p) for p in (ROOT / "eval").glob("d0_*.py")},
            calibration_sha256=gain.RECORD_SHA256,
            **{k: evidence[k] for k in ("receipt_sha256", "original_code", "code", "runs")},
            original_revision=evidence["revision"],
            original_environment=evidence["environment"],
            a1=evidence["audit"]["manifests"]["A1"],
            train_sha256=evidence["audit"]["train_sha256"]["977"],
        )
        write_json(out / "inputs.json", provenance)
        verified = verify_inputs(runs)
        progress("manifests")
        evaluation, fit, inventory = regenerate(evidence["audit"])
        match_cases(evaluation, verified["D0"].cases)
        write_json(out / "cases.json", inventory)
        progress("device")
        prepare(21, "cuda")
        environment = {
            "device": torch.cuda.get_device_name(),
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "dtype": "float32",
            "autocast": False,
        }
        write_json(out / "environment.json", environment)
        rows, arms = {}, {}
        for arm in ARMS:
            progress("checkpoint", arm=arm)
            source = verified[arm]
            model = load_model(arm, source, "cuda")
            with torch.autocast("cuda", enabled=False):
                rows[arm], arms[arm] = _arm(
                    model, evaluation, fit, source.report["eval_batch_size"], progress, source.cases
                )
            del model
            if arms[arm]["probe"]["fit_sha256"] != inventory["fit"]["ordered_sha256"]:
                raise ValueError(f"{arm} probe fit order changed")
            write_json(out / f"{arm}.json", arms[arm])
        progress("paired")
        _paired(out, rows)
        progress("bootstrap")
        write_json(out / "statistics.json", d0_statistics.analyze(rows))
        hashes = {p.name: file_hash(p) for p in out.iterdir() if p.name != "status.json"}
        result = {
            "status": "complete",
            "revision": commit,
            "sha256": hashes,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "wall_seconds": time.monotonic() - start,
        }
        write_json(out / "status.json", result)
        return result
    except BaseException as exc:
        write_json(
            out / "status.json",
            dict(status="stopped", **stage, reason=f"{type(exc).__name__}: {exc}"),
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="CPU fixture and published receipts only"
    )
    parser.add_argument("--runs", type=Path, help="original gain screen root")
    parser.add_argument("--out", type=Path, help="fresh analysis directory outside source and runs")
    args = parser.parse_args()
    if args.check and not (args.runs or args.out):
        result = check()
    elif not args.check and args.runs and args.out:
        result = run(args.runs, args.out)
    else:
        parser.error("supply either --check or both --runs and --out")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
