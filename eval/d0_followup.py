"""Replay the three approved D0 changes on 21/22, then only survivors on 31/32."""

import argparse
import json
import platform
import resource
import sys
import time
from hashlib import sha256
from itertools import batched, chain
from pathlib import Path

import numpy as np
import torch

from data import manifests
from eval import d0_followup_statistics as stats
from eval.d0_cases import _select, match_cases, score_errors
from eval.d0_diagnostic import _fixture
from eval.d0_followup_inputs import load_model, verify_inputs, verify_receipts
from eval.d0_followup_replay import replay_batch
from eval.d0_followup_report import TESTS, controls, effects, inventory, transfer
from eval.d0_inputs import ROOT, _check
from slrn import gain
from slrn.checkpoint import ResumeState
from slrn.model import ToyModel
from slrn.train import file_hash, prepare, revision, write_json


def regenerate(audit):
    a1 = audit["manifests"]["A1"]
    evaluation = _select(manifests.iter_cases(**a1["recipe"]), 8000, a1["sha256"], evaluation=True)
    _check("A1 N=16", len(evaluation), 1000)
    prefix = ResumeState("A-K", a1["recipe"]["seed"]).batches(977)
    checksum = sha256()
    count = 0
    for case in chain.from_iterable(prefix):
        checksum.update(manifests.fingerprint(case))
        count += 1
    _check("training sequences", count, 7816)
    _check("training SHA-256", checksum.hexdigest(), audit["train_sha256"]["977"])
    return evaluation


def smoke(device, tests):
    prepare(21, device)
    model = ToyModel("D0").eval()
    gain.install(model, gain.settings("D0", init_seed=21, data_seed=22))
    with torch.autocast(device, enabled=False):
        rows = replay_batch(model.to(device), [_fixture(0), _fixture(1)], tests)
    for row in rows:
        effects(row, tests)
    stats._analyze(rows, tests, 100)


def check():
    sources = [inventory(verify_receipts(stage), None)["original_revision"] for stage in (1, 2)]
    smoke("cpu", TESTS)
    return {"status": "fixture_pass", "tests": TESTS, "original_revisions": sources}


def _device(seed, tests):
    smoke("cpu", tests)
    smoke("cuda", tests)
    prepare(seed, "cuda")
    return {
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


def _replay(stage, source, cases, tests, out, progress):
    model = load_model(stage, source, "cuda")
    rows = []
    with (out / "paired.jsonl").open("x") as stream, torch.autocast("cuda", enabled=False):
        for batch in batched(cases, source.report["eval_batch_size"]):
            progress("replay", offset=len(rows), cases=[c.case_id for c in batch])
            for row in replay_batch(model, batch, tests, saved=source.cases):
                row.update(effects(row, tests))
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
            stream.flush()
    return rows


def _measurements(start, out):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "wall_seconds": time.monotonic() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "peak_host_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "paired_bytes": (out / "paired.jsonl").stat().st_size,
    }


def run(stage, runs, out, stage1_report=None, stage1_sha256=None):
    start = time.monotonic()
    commit, dirty = revision()
    if not commit or dirty:
        raise ValueError("use a clean Git checkout for the analysis revision")
    if stage == 1 and stage1_report is None and stage1_sha256 is None:
        tests = TESTS
    elif stage == 2:
        tests = transfer(stage1_report, stage1_sha256, commit)
    else:
        raise ValueError("use stage 1 without a prior report or stage 2 with one")
    protected = [ROOT, runs.resolve()]
    if stage1_report:
        protected.append(stage1_report.resolve().parent)
    if any(out.resolve().is_relative_to(root) for root in protected):
        raise ValueError("use a fresh directory outside source, inputs and prior outputs")
    out.mkdir(parents=True, exist_ok=False)
    status = out / "status.json"
    current = {}

    def progress(step, **details):
        current.clear()
        current.update(stage=stage, step=step, tests=tests, **details)
        write_json(status, {"status": "running", **current})

    try:
        progress("evidence")
        evidence = verify_receipts(stage)
        inputs = inventory(evidence, commit)
        source = verify_inputs(stage, runs)
        progress("manifests")
        cases = regenerate(evidence["audit"])
        match_cases(cases, source.cases)
        progress("smoke")
        environment = _device(evidence["options"]["init_seed"], tests)
        progress("checkpoint")
        rows = _replay(stage, source, cases, tests, out, progress)
        progress("controls")
        errors = score_errors("D0", [dict(r, **r["native"]) for r in rows], source.cases)
        checks = {
            "passed": True,
            "exact_predictions": len(rows),
            "max_abs_error": {k: max(v) for k, v in errors.items()},
            "means": controls(rows, stage, tests, evidence),
            "batch_size": source.report["eval_batch_size"],
        }
        progress("bootstrap")
        statistics = stats.analyze(rows, tests)
        progress("report")
        _check("analysis checkout", revision(), (commit, False))
        report = {
            "status": "complete",
            "stage": stage,
            "stage1_sha256": stage1_sha256,
            "tests": tests,
            "skipped": {t: "did not pass stage 1" for t in TESTS if t not in tests},
            "inputs": inputs,
            "environment": environment,
            "checks": checks,
            "statistics": statistics,
            "paired_sha256": file_hash(out / "paired.jsonl"),
            "resources": _measurements(start, out),
        }
        path = out / "report.json"
        write_json(path, report)
        result = {
            "status": "complete",
            "stage": stage,
            "report_sha256": file_hash(path),
            "survivors": statistics["survivors"],
            "report_bytes": path.stat().st_size,
            "temporary_report_bytes": path.stat().st_size,
        }
        write_json(status, result)
        return result
    except BaseException as exc:
        write_json(
            status, {"status": "stopped", **current, "reason": f"{type(exc).__name__}: {exc}"}
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--check", action="store_true", help="CPU fixture and published receipts")
    parser.add_argument("--stage", type=int, choices=(1, 2))
    parser.add_argument("--runs", type=Path, help="original screen root for this pair")
    parser.add_argument("--out", type=Path, help="new directory outside source and input trees")
    parser.add_argument("--stage1-report", type=Path)
    parser.add_argument("--stage1-sha256")
    args = parser.parse_args()
    prior = (args.stage1_report, args.stage1_sha256)
    if args.check:
        if any(v is not None for v in (args.stage, args.runs, args.out, *prior)):
            parser.error("use --check alone")
        result = check()
    else:
        if not (args.stage and args.runs and args.out):
            parser.error("supply --check or --stage, --runs and --out")
        if args.stage == 2 and not all(prior):
            parser.error("stage 2 requires --stage1-report and the frozen --stage1-sha256")
        if args.stage == 1 and any(v is not None for v in prior):
            parser.error("stage 1 takes no prior report")
        result = run(args.stage, args.runs, args.out, *prior)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
