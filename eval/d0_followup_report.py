"""Evidence shared by the D0 screen and the offline transfer gate."""

import json
import math
import re

from data import manifests
from eval import d0_followup_statistics as stats
from eval.d0_cases import _error
from eval.d0_followup_inputs import verify_receipts
from eval.d0_inputs import ROOT, _check, _verified_bytes
from slrn.train import digest, file_hash

TESTS = ("A", "B", "C")
PROTOCOL = "da32f48c589d84e1766607d28d4f5ed1de6e45dae274fb8726257f089eb4d235"
DIAGNOSTIC = "993e86f5379880466f885398878671a9ea9cb4888a5127be2f69c7f98cce08fd"


def _matched_uniform():
    path = ROOT / "docs/results/ak-d0-diagnostic-2026-12-18/statistics.json"
    previous = json.loads(_verified_bytes(path, DIAGNOSTIC))
    return previous["means"]["D0"]["matched_uniform"]


def inventory(evidence, commit):
    _verified_bytes(ROOT / "docs/ak-d0-followup-proposal.md", PROTOCOL)
    if evidence["options"]["data_seed"] == 22:
        _matched_uniform()
    return {
        "protocol_sha256": PROTOCOL,
        "revision": commit,
        "modules": {p.name: file_hash(p) for p in sorted((ROOT / "eval").glob("d0_*.py"))},
        "original_revision": evidence["revision"],
        "original_environment": evidence["environment"],
        "a1": evidence["audit"]["manifests"]["A1"],
        "train_sha256": evidence["audit"]["train_sha256"]["977"],
        **{
            k: evidence[k]
            for k in (
                "run_id",
                "options",
                "receipt_sha256",
                "original_code",
                "code",
                "runs",
                "first_query",
            )
        },
    }


def effects(row, tests):
    penalty = {t: row[t]["intact"] - row[t]["target_only"] for t in ("native", *tests)}
    benefits = {}
    for test in tests:
        g = row["native"]["target_only"] - row[test]["target_only"]
        c = penalty["native"] - penalty[test]
        i = row["native"]["intact"] - row[test]["intact"]
        if not abs(i - g - c) <= 1e-10:
            raise ValueError(f"{row['case_id']} {test} expected i=g+c, got {i}, {g}, {c}")
        benefits[test] = {"g": g, "c": c, "i": i}
    return {"penalty": penalty, "benefits": benefits}


def controls(rows, stage, tests, evidence):
    reference = evidence["first_query"]
    _check("histories", len(rows), int(reference["sequences"]))
    seed = evidence["options"]["data_seed"]
    for index, row in enumerate(rows):
        expected = manifests._id(seed, "screening", "A1", 16, "far", index)
        _check(f"case {index}", row["case_id"], expected)
        for key, value in effects(row, tests).items():
            _check(f"{expected} {key}", row[key], value)

    def compare(arm, condition, expected):
        mean = math.fsum(r[arm][condition] for r in rows) / len(rows)
        _error(f"{arm} mean {condition}", mean, expected)
        return {"mean": mean, "reference": expected}

    checks = {
        key: compare("native", key, float(reference[f"{key}_nll"]))
        for key in ("intact", "target_only")
    }
    if stage == 1:
        checks["diagnostic_sha256"] = DIAGNOSTIC
        checks["B_target_only"] = compare("B", "target_only", _matched_uniform())
    return checks


def transfer(report_path, frozen, commit):
    """Authenticate stage 1 and repeat its decisions without opening either checkpoint."""
    if report_path is None or not frozen or not re.fullmatch(r"[0-9a-f]{64}", frozen):
        raise ValueError("stage 2 requires --stage1-report and the frozen --stage1-sha256")
    report = json.loads(_verified_bytes(report_path, frozen))
    directory = report_path.parent
    status = json.loads((directory / "status.json").read_bytes())
    for name, record in (("status", status), ("report", report)):
        _check(name, record["status"], "complete")
        _check(f"{name} stage", record["stage"], 1)
    _check("completed report SHA-256", status["report_sha256"], frozen)
    _check("stage 1 tests", report["tests"], list(TESTS))
    _check("stage 1 prior", report["stage1_sha256"], None)
    _check("evidence checks", report["checks"]["passed"], True)
    _check("exact predictions", report["checks"]["exact_predictions"], 1000)
    _check("batch size", report["checks"]["batch_size"], 32)
    for key, expected in {
        "deterministic": True,
        "matmul_tf32": False,
        "cudnn_tf32": False,
        "dtype": "float32",
        "autocast": False,
    }.items():
        _check(key, report["environment"][key], expected)
    evidence = verify_receipts(1)
    _check("stage 1 inventory", digest(report["inputs"]), digest(inventory(evidence, commit)))
    raw = _verified_bytes(directory / "paired.jsonl", report["paired_sha256"])
    rows = [json.loads(line) for line in raw.splitlines()]
    means = controls(rows, 1, TESTS, evidence)
    _check("stage 1 means", report["checks"]["means"], means)
    result = stats.analyze(rows, TESTS)
    _check("stage 1 statistics", digest(report["statistics"]), digest(result))
    _check("completed survivors", status["survivors"], result["survivors"])
    if not result["survivors"]:
        raise ValueError("no stage 1 survivors, retain native D0")
    return tuple(result["survivors"])
