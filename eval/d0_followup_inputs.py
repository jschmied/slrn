"""Read one completed D0 screen at a time. The caller gates transfer to stage 2."""

import csv
import io
import json
from pathlib import Path

import torch

from eval import d0_inputs as base
from eval.d0_inputs import VerifiedArm, _check, _verified_bytes, _verify_json
from slrn import gain, single_write, single_write_derivation
from slrn.checkpoint import ResumeState, _check_read_gains
from slrn.config import resolve_config
from slrn.model import ToyModel
from slrn.train import digest, file_hash
from slrn.training import checkpoint_paths

_SINGLE = base.ROOT / "docs/results/ak-single-write-screen-2026-12-18"
_REVISION = "f5f647aecabdd6312608d2ea71fc4b0adcfdabf8"
_RECEIPTS = {
    "runs.csv": "2aea9acccc76f0f4c3ff02532a9269fccbbf2cf39d28efbe6a1ab1646e6dfeac",
    "single-write-audit.json": "30acdfb2719f30f75d7e5e8b4dc273df978cd6efb9aa0eea0bc8d76f2cf2f2eb",
    "single-write-summary.json": "ef33acb60c9fd0628c3e3ac5a49dcc42f463b214882c815a619be93c7c4d10b0",
    "first-query.csv": "2a550967786ba82b525e7f39d8fd44960257dd0dcffa8a7fe9b62b1b6b7f4ad4",
    "training.csv": "0f3f74355285c8695b2aa7cd0b68b8d193d119607c02c6bdc1bf06c92c0aa3ca",
}
# f5f647a contains the 36 original paths with the nine reviewed replacements
# plus these seven new files. Later diagnostic and follow-up modules stay out.
_ADDED = {
    "eval/single_write.py": "3478e9f12d972afa6a1aeea8a86e297bcbb4931a175294293c7e7adf038cd5db",
    "eval/single_write_probe.py": "524e26f27567d386c68b04c613ae49bf77d51ca3313b78870be19f829c5ae7a7",
    "slrn/single_write.py": "76532774eaa2890fef01073697c1b1543aa59fbcec6e51457b702d520bca1578",
    "slrn/single_write_derivation.py": "b595e2fb936609bf59faa2a51ed25423d31590d1574421c7b68ea111c4aa484d",
    "slrn/single_write_preflight.py": "7ee65e8828a6ad9553a3f6ee369acda33562aab51d75efb67a65067a17fff009",
    "slrn/single_write_results.py": "fd0b2e9ac9c2027997fd7efce92015b301933beb711fa1ccfb1b45782b7d5c00",
    "slrn/single_write_screen.py": "e746cadef398ecbb41fe42590882834e1df6831c4400b61d29c901099b79b570",
}


def _d0(table):
    (row,) = (r for r in csv.DictReader(table.decode().splitlines()) if r["arm"] == "D0")
    return row


def _single_receipts():
    original = base._ORIGINAL | base._REVIEWED | _ADDED
    code = {path: file_hash(base.ROOT / path) for path in original}
    for path, expected in original.items():
        _check(path, code[path], expected)
    _verified_bytes(
        base.ROOT / "slrn/defaults.yaml",
        "71748e541dfd4d7bafe62ff5de02b46b40612f572b6597897b3a4aa025bfe55a",
    )
    files = {name: _verified_bytes(_SINGLE / name, h) for name, h in _RECEIPTS.items()}
    row = _d0(files["runs.csv"])
    summary = json.loads(files[single_write.SUMMARY])
    audit = json.loads(files[single_write.AUDIT])
    single_write_derivation.load_record()
    _check(
        "31/32 calibration input",
        audit["calibration_input_sha256"],
        gain.load_record()["input_sha256"],
    )
    _check("31/32 data seed", audit["data_seed"], 32)
    _check("31/32 screen", summary["status"], "complete")
    _check("31/32 controls", summary["chapter6"]["decision"], "screen_pass")
    _check("31/32 budget", summary["optimizer_updates"], 977)
    run_id = single_write.run_id("D0", 31, 32)
    _check("31/32 path", summary["reports"]["D0"], f"{run_id}/0977-screening/report.json")
    _check("31/32 report", summary["report_sha256"]["D0"], row["report_sha256"])
    options = single_write.settings("D0", init_seed=31, data_seed=32)
    options["audit_sha256"] = digest(audit)
    for field in (
        "experiment",
        "init_seed",
        "data_seed",
        "calibration_sha256",
        "derivation_sha256",
        "audit_sha256",
    ):
        _check(f"31/32 summary {field}", summary[field], options[field])
    _check("D0 receipt gains", row["gain_bits"].split(), base._BITS)
    _check("D0 gain bits", options["gain_bits"], base._BITS)
    cfg = resolve_config("A-K", "D0", "P1", 31, "screening") | options
    _check("31/32 config_hash", digest([cfg, base._ENV, original]), row["config_hash"])
    return {
        "revision": _REVISION,
        "environment": dict(base._ENV),
        "receipt_sha256": dict(_RECEIPTS),
        "original_code": original,
        "code": code,
        "runs": {"D0": row},
        "audit": audit,
        "summary": summary,
        "run_id": run_id,
        "options": options,
        "first_query": _d0(files["first-query.csv"]),
    }


def verify_receipts(stage: int) -> dict:
    """Verify the selected published inventory, without opening either run root."""
    if type(stage) is not int or stage not in (1, 2):
        raise ValueError("expected stage 1 or 2")
    if stage == 2:
        return _single_receipts()
    evidence = base.verify_receipts()
    table = "first-query.csv"
    first = _verified_bytes(base.RESULTS / table, evidence["receipt_sha256"][table])
    # Only the labels are needed to reconstruct the omitted stage 1 path map.
    return dict(
        evidence,
        screen_arms=list(evidence["runs"]),
        runs={"D0": evidence["runs"]["D0"]},
        run_id=base._run_id("D0"),
        options=base._options("D0", evidence["audit"]),
        first_query=_d0(first),
    )


def _verify_report(report, evidence):
    row = evidence["runs"]["D0"]
    audit = evidence["audit"]
    options = evidence["options"]
    expected = dict(
        **options,
        **evidence["environment"],
        run_id=evidence["run_id"],
        status="complete",
        revision=evidence["revision"],
        git_commit=evidence["revision"],
        dirty=False,
        task="A-K",
        variant="D0",
        permutation="P1",
        seed=options["init_seed"],
        optimizer_updates=977,
        evaluation_phase="screening",
        eval_count=1000,
        eval_batch_size=32,
        load_policy="full_load",
        train_data_hash=audit["train_sha256"]["977"],
        dataset_manifest=digest(audit["manifests"]),
        config_hash=row["config_hash"],
        checkpoint_sha256=row["checkpoint_sha256"],
        paired_sha256=row["paired_sha256"],
    )
    for field, value in expected.items():
        _check(f"D0 report {field}", report[field], value)
    env = {k: report[k] for k in evidence["environment"]}
    actual = digest([report["config"], env, evidence["original_code"]])
    _check("D0 configuration", actual, row["config_hash"])
    for field, value in {
        "task": "A-K",
        "seed": options["data_seed"],
        "updates": 977,
        "train_sequences": 7816,
        "positions": 4001792,
        "config_hash": row["config_hash"],
        "train_data_hash": expected["train_data_hash"],
    }.items():
        _check(f"D0 training {field}", report["training"][field], value)

    ev = report["evaluation"]
    _check("D0 paired file", ev["paired_file"], "paired.jsonl")
    _check("D0 manifests", digest(ev["manifests"]), expected["dataset_manifest"])
    _verify_controls(ev)


def _verify_controls(ev):
    checks = ev["leakage_checks"]
    cells = {("A1", "far", 16), ("A2-H2-K", "far", 4), ("A2-H2-K", "far", 16)}
    for field in ("leakage_checks", "memory_off"):
        rows = ev[field]
        _check(f"D0 {field} count", len(rows), len(cells))
        _check(f"D0 {field} cells", {(r["name"], r["split"], r["n"]) for r in rows}, cells)
        for r in rows:
            _check(f"D0 {field} sequences", r["sequences"], 1000)
    if ev["leakage_ok"] is not True or any(
        c["memory_off"] is not True or c["max_abs"] != 0 for c in checks
    ):
        raise ValueError(f"D0 leakage controls failed: {checks}")
    diag = ev["gain_diagnostics"]
    if diag["nonquery_reads_zero"] is not True:
        raise ValueError("D0 off-query reads")
    target = diag["target_only"]
    _check(
        "D0 target-only cell",
        tuple(target[k] for k in ("name", "split", "n", "sequences")),
        ("A1", "far", 16, 1000),
    )


def verify_inputs(stage: int, runs: Path) -> VerifiedArm:
    """Verify the original screen root and open only its D0 arm."""
    evidence = verify_receipts(stage)
    if stage == 1:
        base._verify_root(runs, dict(evidence, runs=evidence["screen_arms"]))
    else:
        _verify_json(runs / single_write.SUMMARY, evidence["summary"])
        _verify_json(runs / single_write.AUDIT, evidence["audit"])
    row = evidence["runs"]["D0"]
    directory = runs / evidence["run_id"]
    output = directory / "0977-screening"
    report = json.loads(_verified_bytes(output / "report.json", row["report_sha256"]))
    _verify_report(report, evidence)
    weights, sidecar = checkpoint_paths(directory, 977)
    _check(f"{weights} SHA-256", file_hash(weights), row["checkpoint_sha256"])
    _verify_json(sidecar, dict(report["training"], checkpoint_sha256=row["checkpoint_sha256"]))
    return VerifiedArm(report, weights, base._cases(output / "paired.jsonl", row["paired_sha256"]))


def load_model(stage: int, verified_arm: VerifiedArm, device) -> ToyModel:
    """Recheck the exact bytes before restricted loading. Never restore training state."""
    evidence = verify_receipts(stage)
    options = evidence["options"]
    row = evidence["runs"]["D0"]
    _verify_report(verified_arm.report, evidence)
    raw = _verified_bytes(verified_arm.weights, row["checkpoint_sha256"])
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    state = ResumeState("A-K", options["data_seed"], 977)
    _check("D0 version", saved["version"], "v0.11")
    _check("D0 identity", saved["identity"], ("A-K", "D0", "P1"))
    _check("D0 sampler", ResumeState(**saved["state"]), state)
    _check("D0 cursor", saved["cursor"], state.cursor)
    _check("D0 positions", saved["positions"], state.positions)
    if stage == 1 and "derivation_sha256" in saved:
        raise ValueError("unexpected single-write checkpoint in stage 1")
    if stage == 2:
        _check("D0 derivation", saved.get("derivation_sha256"), options["derivation_sha256"])

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(options["init_seed"])
        model = ToyModel("D0", "A-K", "P1").float()
    gain.install(model, options)
    _check_read_gains(saved, model)
    for name, value in saved["model"].items():
        if value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"D0 invalid FP32 weight {name}")
    model.load_state_dict(saved["model"], strict=True)
    gain.check(model, options)
    return model.eval().requires_grad_(False).to(device)
