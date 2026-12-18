"""Validate original controls and independently recheck the evidence behind a repeat."""

import json

from eval.screen import TOLERANCE
from eval.single_write import evaluate

from . import budget, gain
from . import single_write as protocol
from .single_write_preflight import check_cost
from .train import checkpoint_report, digest, file_hash


def _read(path):
    return json.loads(path.read_text())


def _check_diagnostics(label, ev):
    if ev["leakage_ok"] is not True:
        raise ValueError(f"leakage in {label}")
    if label == "T0":
        return
    expected = {("A1", "far", 16), ("A2-H2-K", "far", 4), ("A2-H2-K", "far", 16)}
    memory = label != "T1"
    for field in ("leakage_checks", "memory_off"):
        cells = ev[field]
        required = expected if memory or field == "leakage_checks" else set()
        if (
            {(c["name"], c["split"], c["n"]) for c in cells} != required
            or len(cells) != len(required)
            or any(c["sequences"] != gain.COUNT for c in cells)
        ):
            raise ValueError(f"incomplete {field} for {label}")
    if any(
        c["memory_off"] is not memory or not 0 <= c["max_abs"] <= TOLERANCE
        for c in ev["leakage_checks"]
    ):
        raise ValueError(f"invalid leakage checks for {label}")
    if not memory:
        return
    diag = ev["gain_diagnostics"]
    target = diag["target_only"]
    if (
        len(diag["read_local_rms"]) != 2 * len(ev["cells"])
        or diag["nonquery_reads_zero"] is not True
        or (target["name"], target["split"], target["n"], target["sequences"])
        != ("A1", "far", 16, gain.COUNT)
    ):
        raise ValueError(f"incomplete diagnostics for {label}")


def results(root, receipt, init_seed, candidates, updates):
    """Build paths from the fixed matrix, never from a caller's pass file."""
    if updates not in (budget.SCREENING_UPDATES, budget.ESCALATION_UPDATES):
        raise ValueError("unexpected single-write budget")
    data_seed = receipt["data_seed"]
    audit_hash = digest(receipt)
    paths, reports = {}, {}
    for label in (*protocol.ORIGINALS, *candidates):
        unit = label == "D0-unit"
        variant = "D0" if unit else label
        run_id = protocol.run_id(label, init_seed, data_seed)
        path = root / run_id / f"{updates:04d}-screening" / "report.json"
        identity = dict(
            protocol.settings(variant, init_seed=init_seed, data_seed=data_seed, unscaled=unit),
            run_id=run_id,
            task="A-K",
            variant=variant,
            permutation="P1",
            seed=init_seed,
            optimizer_updates=updates,
            eval_count=gain.COUNT,
            precision="fp32",
            evaluation_phase="screening",
            audit_sha256=audit_hash,
            dataset_manifest=digest(receipt["manifests"]),
            train_data_hash=receipt["train_sha256"][str(updates)],
        )
        row = checkpoint_report(path, identity, receipt["manifests"])
        if (
            not row
            or row["training"]["seed"] != data_seed
            or row["training"]["config_hash"] != row["config_hash"]
            or row["training"]["train_data_hash"] != row["train_data_hash"]
            or not row["paired_sha256"]
        ):
            raise ValueError(f"missing or incompatible single-write evidence for {label}")
        _check_diagnostics(label, row["evaluation"])
        if label in candidates:
            check_cost(row)
        paths[label] = path
        reports[label] = row

    chapter6, comparison = evaluate(paths, reports, gain.COUNT)
    return {
        "optimizer_updates": updates,
        "audit_sha256": audit_hash,
        "reports": {k: str(p.relative_to(root)) for k, p in paths.items()},
        "report_sha256": {k: file_hash(p) for k, p in paths.items()},
        "chapter6": chapter6,
        "comparison": comparison,
        "replicated": comparison["passed"] if data_seed == protocol.REPEAT[1] else [],
    }


def pass_record(summary):
    return {"summary_sha256": digest(summary), "passed": summary["comparison"]["passed"]}


def verify_pass(path):
    """Never trust a pass flag alone. A repeat needs the complete original screen."""
    from .single_write_derivation import RECORD_SHA256

    if path.name != protocol.PASS or not path.is_file():
        raise ValueError("expected the original single-write pass record")
    root = path.parent
    summary = _read(root / protocol.SUMMARY)
    if (
        summary["status"] != "complete"
        or summary["experiment"] != protocol.VERSION
        or (summary["init_seed"], summary["data_seed"]) != protocol.SCREEN
        or summary["derivation_sha256"] != RECORD_SHA256
        or summary["calibration_sha256"] != gain.RECORD_SHA256
        or summary["chapter6"]["decision"] != "screen_pass"
        or not summary["comparison"]["passed"]
        or _read(path) != pass_record(summary)
    ):
        raise ValueError("missing or inconsistent 31/32 pass")
    audit = _read(root / protocol.AUDIT)
    if audit["data_seed"] != protocol.SCREEN[1] or digest(audit) != summary["audit_sha256"]:
        raise ValueError("screen audit digest mismatch")
    checked = results(
        root, audit, protocol.SCREEN[0], tuple(protocol.PARENTS), summary["optimizer_updates"]
    )
    if any(checked[k] != summary[k] for k in checked):
        raise ValueError("screen pass disagrees with paired evidence")
    return tuple(checked["comparison"]["passed"]), checked["audit_sha256"]
