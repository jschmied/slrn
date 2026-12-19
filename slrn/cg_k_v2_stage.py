"""Private CG-K v2 worker. No device imports in the dispatcher process."""

import json
import time

import torch

from data import cg_k_v2 as data
from eval import cg_k_v2_attention as attention
from eval import cg_k_v2_final as final
from eval import cg_k_v2_signal as signal
from eval.cg_k_v2_controls import controls

from . import at_shift
from . import cg_k_v2_train as training
from .cg_k_run import inventory
from .cg_k_stage import check_streams, signal_inputs
from .cg_k_v2 import ARMS, NAMESPACE
from .cg_k_v2_preflight import preflight
from .cg_k_v2_run import AUDIT, CONTROLS, MEMORY, reserved
from .train import digest, file_hash, prepare, write_json
from .training import checkpoint_paths

_FIELDS = (
    "updates",
    "positions",
    "checkpoint_sha256",
    "state_sha256",
    "train_data_hash",
    "final_loss",
    "max_grad_norm",
    "positions_per_s",
    "fallback_count",
    "key_channels",
)


def _fit(name, path, report, binding, batches, check):
    path.mkdir()
    stage = report["attempt"]["stage"]
    ancestor = {}
    if stage == "final":
        # Read the original 245 receipt in place. Never mutate or duplicate the signal stage.
        ancestor["signal_root"] = path.parent.parent / "signal" / name
    for target, prepared in batches.items():
        check()
        model, record = training.fit(
            name, path, binding, target, check, prepared=prepared, **ancestor
        )
        weights, metadata = checkpoint_paths(path, target)
        if (
            record["updates"] != target
            or record["positions"] != 4096 * target
            or record["train_data_hash"] != binding["train_sha256"][str(target)]
            or record["checkpoint_sha256"] != file_hash(weights)
            or record != json.loads(metadata.read_bytes())
        ):
            raise ValueError("unmatched training receipt")
        if name == "T0":
            report["attention"][str(target)] = attention.measure(model, target, path, check)
        if training._state_hash(model) != record["state_sha256"]:
            raise ValueError("state changed across checkpoint diagnostics")
        if target != max(batches):
            del model
    report["fits"][name] = {k: record[k] for k in _FIELDS}
    return model


def _stage_fit(folder, report, audit, records, check):
    attempt = report["attempt"]
    stage = attempt["stage"]
    control = stage == "controls"
    names = CONTROLS if control else MEMORY
    report["fits"] = {}
    report["attention" if control else "signals"] = {}
    # A resumed arm stays bound to its initial signal allocation. The final
    # attempt separately pins that report and the entire preceding chain.
    origin = records["signal"]["attempt"] if stage == "final" else attempt
    binding = {
        "namespace": NAMESPACE,
        "commit": report["commit"],
        "audit_sha256": AUDIT,
        "train_sha256": audit["train_sha256"],
        "ordered_ids_sha256": audit["ordered_ids_sha256"],
        "attempt_sha256": digest(origin),
    }
    selected = None if control else signal_inputs(audit, check, cases=data.cases)
    batches = training.prepare_batches(245 if stage == "signal" else 1220, check)
    if stage == "final":
        del batches[245]
    expected = {"controls": [245, 971, 1220], "signal": [245], "final": [971, 1220]}
    if list(batches) != expected[stage]:
        raise ValueError("wrong checkpoint plan")
    models = {}
    remaining = sum(attempt["device_forecast"].values())
    for name in names:
        check(remaining)
        print(stage, name, flush=True)
        path = folder / name
        model = _fit(name, path, report, binding, batches, check)
        if not control:
            result = signal.measure(model, selected, path, check)
            if training._state_hash(model) != report["fits"][name]["state_sha256"]:
                raise ValueError("signal measurement changed state")
            report["signals"][name] = result
        if stage == "signal":
            remaining -= attempt["device_forecast"][name]
        else:
            models[name] = model.eval()
            rate = records["preflight"]["probe"]["arms"][name]["training"]["seconds"]
            remaining -= (1220 if control else 975) * rate
        del model
        write_json(folder / "progress.json", report)
    del batches
    if not control:
        gate = signal.decide(report["signals"])
        if stage == "signal":
            report["decision"] = gate
            return not gate["stop"]
        for name in names:
            before = records["signal"]["signals"][name]["cells"]
            after = report["signals"][name]["cells"]
            if any(before[k]["input_sha256"] != v["input_sha256"] for k, v in after.items()):
                raise ValueError("signal inputs changed between milestones")
    check(remaining)
    if control:
        result = controls(models, folder, check)
        check_streams(result, audit)
        report["controls"] = result
        report["attention"]["1220"]["rank_alone_insufficient"] = (
            not result["validation"]["T0"]["passed"]
            and report["attention"]["1220"]["unique"]["all_heads_top1_ge_90"] is True
        )
        passed = result["passed"]
    else:
        report["screen"] = final.evaluate(models, folder, audit, check)
        passed = report["screen"]["gates"]["leakage"]
    if any(training._state_hash(m) != report["fits"][n]["state_sha256"] for n, m in models.items()):
        raise ValueError("scoring changed model state")
    return passed


def run(folder, deadline, attempt, records):
    check = at_shift.Budget(deadline)
    head = at_shift.source()
    if ARMS != MEMORY + CONTROLS or any(r["commit"] != head for r in records.values()):
        raise ValueError("arm set or code revision changed")
    torch.set_num_threads(1)
    prepare(61, "cuda")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GB10":
        raise ValueError("one visible GB10 required")
    environment = {
        **at_shift.environment(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
    }
    if any(r["environment"] != environment for r in records.values()):
        raise ValueError("environment changed")
    stage = attempt["stage"]
    report = {
        "namespace": NAMESPACE,
        "commit": head,
        "environment": environment,
        "attempt": attempt,
        "audit_sha256": AUDIT,
        "reserved_total": reserved(stage),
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
            raise ValueError("preflight audit mismatch")
        passed = _stage_fit(folder, report, audit, records, check)
    torch.cuda.synchronize()
    check()
    if head != at_shift.source():
        raise ValueError("source changed during run")
    report.update(passed=passed, files=inventory(folder), remaining_s=deadline - time.monotonic())
    write_json(folder / "candidate.json", report)
