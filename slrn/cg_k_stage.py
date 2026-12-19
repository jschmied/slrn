"""CG-K stage worker. CUDA and torch are imported only inside the guarded child."""

import json
import time
from hashlib import sha256

import torch

from data import cg_k as data
from data.manifests import fingerprint
from eval import cg_k_signal as signal
from eval.cg_k_controls import controls

from . import at_shift
from . import cg_k_train as training
from .cg_k import ARMS, NAMESPACE
from .cg_k_preflight import preflight
from .cg_k_run import AUDIT, inventory, reserved
from .train import digest, file_hash, prepare, write_json
from .training import checkpoint_paths


def check_streams(result, audit):
    keys = set(audit["manifests"]) if "controls" in result else {"validation"}
    for field in ("manifests", "ordered_ids_sha256"):
        if result[field] != {k: audit[field][k] for k in keys}:
            raise ValueError(f"controls differ from audit at {field}")
    if result["passed"] and "controls" not in result:
        raise ValueError("missing control screen")


def signal_inputs(audit, check, *, cases=data.cases):
    """Check all validation rows once, retaining only the paired diagnostic subset."""
    history, ids = sha256(), sha256()

    def stream():
        for case in cases("validation", check):
            history.update(fingerprint(case))
            ids.update(case.case_id.encode())
            yield case

    source = stream()
    groups = signal._select(source, check)
    for _ in source:
        pass
    if (
        history.hexdigest() != audit["manifests"]["validation"]["sha256"]
        or ids.hexdigest() != audit["ordered_ids_sha256"]["validation"]
    ):
        raise ValueError("validation audit mismatch")
    return [case for group in groups.values() for case in group]


def fit_arm(name, folder, binding, check, control, prepared):
    folder.mkdir()
    for target in (245, 971) if control else (245,):
        model, record = training.fit(
            name, folder, binding, target, check, prepared=prepared[target]
        )
        path, metadata = checkpoint_paths(folder, target)
        if (
            record["positions"] != target * 4096
            or record["updates"] != target
            or file_hash(path) != record["checkpoint_sha256"]
            or json.loads(metadata.read_bytes()) != record
            or training._state_hash(model) != record["state_sha256"]
        ):
            raise ValueError("checkpoint custody mismatch")
        if control and target == 245:
            del model
    return model, {
        k: record[k]
        for k in (
            "updates",
            "positions",
            "checkpoint_sha256",
            "state_sha256",
            "train_data_hash",
            "final_loss",
            "max_grad_norm",
            "positions_per_s",
        )
    }


def stage_fit(folder, report, audit, check):
    attempt = report["attempt"]
    control = attempt["stage"] == "controls"
    names = ("T0", "T1") if control else ARMS[:-2]
    selected = None if control else signal_inputs(audit, check)
    binding = {
        "namespace": NAMESPACE,
        "commit": report["commit"],
        "audit_sha256": AUDIT,
        "train_sha256": audit["train_sha256"],
        "ordered_ids_sha256": audit["ordered_ids_sha256"],
        "attempt_sha256": digest(attempt),
    }
    report["fits"] = {}
    models = {}
    if not control:
        report["signals"] = {}
    # The same read-only CPU tensors feed all arms. Verify stream hashes before fitting.
    prepared = training.prepare_batches(971 if control else 245, check)
    remaining = sum(attempt["device_forecast"].values())
    for name in names:
        check(remaining)
        print(name, flush=True)
        path = folder / name
        model, fit = fit_arm(name, path, binding, check, control, prepared)
        report["fits"][name] = fit
        if control:
            models[name] = model
            remaining -= 971 * report["rates"][name]["step"]
        else:
            result = signal.measure(model, selected, path, check)
            if result["rows_sha256"] != file_hash(path / "signal.jsonl"):
                raise ValueError("signal row checksum mismatch")
            report["signals"][name] = result
            remaining -= attempt["device_forecast"][name]
        if training._state_hash(model) != fit["state_sha256"]:
            raise ValueError("evaluation mutated weights")
        del model
        write_json(folder / "progress.json", report)
    if control:
        check(remaining)
        result = controls(models, folder, check)
        check_streams(result, audit)
        if any(
            training._state_hash(m) != report["fits"][n]["state_sha256"] for n, m in models.items()
        ):
            raise ValueError("control evaluation mutated weights")
        report["controls"] = result
        return result["passed"]
    report["decision"] = signal.decide(report["signals"])
    return not report["decision"]["stop"]


def run(folder, deadline, attempt, records):
    check = at_shift.Budget(deadline)
    head = at_shift.source()
    if any(r["commit"] != head for r in records.values()):
        raise ValueError("CG-K source changed between stages")
    torch.set_num_threads(1)
    prepare(51, "cuda")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GB10":
        raise ValueError("one visible GB10 required")
    environment = {
        **at_shift.environment(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
    }
    if any(r["environment"] != environment for r in records.values()):
        raise ValueError("CG-K environment changed")
    stage = attempt["stage"]
    report = {
        "attempt": attempt,
        "commit": head,
        "environment": environment,
        "reserved_total": reserved(stage),
        "audit_sha256": AUDIT,
        "passed": False,
    }
    check()
    if stage == "preflight":
        audit = data.audit(check)
        if digest(audit) != AUDIT:
            raise ValueError("CPU commitment mismatch")
        write_json(folder / "audit.json", audit)
        report["probe"] = preflight(folder, check)
        passed = report["probe"]["passed"]
    else:
        audit = json.loads((folder.parent / "preflight" / "audit.json").read_bytes())
        if digest(audit) != AUDIT:
            raise ValueError("CG-K audit changed")
        arms = records["preflight"]["probe"]["arms"]
        report["rates"] = {
            n: {"step": a["training"]["seconds"], "forward": a["eval_forward"]["seconds"]}
            for n, a in arms.items()
        }
        passed = stage_fit(folder, report, audit, check)
    torch.cuda.synchronize()
    check()
    if head != at_shift.source():
        raise ValueError("source changed during run")
    report.update(passed=passed, files=inventory(folder), remaining_s=deadline - time.monotonic())
    write_json(folder / "candidate.json", report)
