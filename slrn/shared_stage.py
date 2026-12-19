"""One child per allocation. CUDA and torch stay out of the parent process."""

import json
import time

import torch

from data import shared_retrieval as data
from eval import shared_controls, shared_final, shared_signal
from eval.shared_signal_decision import decide

from . import at_shift
from . import shared_train as training
from .cg_k_run import inventory
from .cg_k_stage import check_streams, signal_inputs
from .cg_k_train import _state_hash
from .shared_model import ARMS, NAMESPACE
from .shared_preflight import preflight
from .shared_run import AUDIT, CONTROLS, MEMORY, reserved
from .train import digest, file_hash, prepare, write_json
from .training import checkpoint_paths

_FIELDS = (
    "updates",
    "positions",
    "checkpoint_sha256",
    "state_sha256",
    "train_data_hash",
    "initial_state_sha256",
    "final_loss",
    "max_grad_norm",
    "positions_per_s",
    "state_bytes_per_block",
    "kv_and_position_bytes_per_block",
)


def _fit(name, path, report, binding, batches, check):
    path.mkdir()
    ancestor = None
    if report["attempt"]["stage"] == "final":
        ancestor = path.parent.parent / "signal" / name
    for target, prepared in batches.items():
        check()
        model, record = training.fit(
            name, path, binding, target, check, prepared=prepared, signal_root=ancestor
        )
        weights, metadata = checkpoint_paths(path, target)
        if (
            record["updates"] != target
            or record["positions"] != 4096 * target
            or record["train_data_hash"] != binding["train_sha256"][str(target)]
            or record["checkpoint_sha256"] != file_hash(weights)
            or record != json.loads(metadata.read_bytes())
            or _state_hash(model) != record["state_sha256"]
        ):
            raise ValueError("unmatched training receipt")
        if target != max(batches):
            del model
    report["fits"][name] = {k: record[k] for k in _FIELDS}
    return model.eval()


def _memory(folder, report, audit, records, check):
    attempt = report["attempt"]
    stage = attempt["stage"]
    report.update(fits={}, signals={})
    # Both continuations must preserve the identity of the 245 allocation.
    origin = records["signal"]["attempt"] if stage == "final" else attempt
    binding = {
        "namespace": NAMESPACE,
        "commit": report["commit"],
        "audit_sha256": AUDIT,
        "train_sha256": audit["train_sha256"],
        "ordered_ids_sha256": audit["ordered_ids_sha256"],
        "attempt_sha256": digest(origin),
        "controls_sha256": origin["prior_sha256"],
    }
    selected = signal_inputs(audit, check, cases=data.cases)
    batches = training.prepare_batches(stage, check)
    if list(batches) != {"signal": [245], "final": [971, 1220]}[stage]:
        raise ValueError("wrong checkpoint plan")
    models = {}
    remaining = sum(attempt["device_forecast"].values())
    for name in MEMORY:
        check(remaining)
        print(stage, name, flush=True)
        path = folder / name
        model = _fit(name, path, report, binding, batches, check)
        result = shared_signal.measure(model, selected, path, check)
        if _state_hash(model) != report["fits"][name]["state_sha256"]:
            raise ValueError("signal measurement changed state")
        report["signals"][name] = result
        if stage == "signal":
            remaining -= attempt["device_forecast"][name]
        else:
            before = records["signal"]["signals"][name]["cells"]
            if any(
                before[k]["input_sha256"] != v["input_sha256"] for k, v in result["cells"].items()
            ):
                raise ValueError("signal inputs changed between milestones")
            models[name] = model
            rate = records["preflight"]["probe"]["arms"][name]["training"]["seconds"]
            remaining -= 975 * rate
        del model
        write_json(folder / "progress.json", report)
    del batches
    if stage == "signal":
        report["decision"] = decide(report["signals"])
        return not report["decision"]["stop"]

    check(remaining)
    report["screen"] = shared_final.evaluate(models, folder, audit, check)
    if any(_state_hash(m) != report["fits"][n]["state_sha256"] for n, m in models.items()):
        raise ValueError("screening changed model state")
    return report["screen"]["gates"]["leakage"]


def run(folder, deadline, attempt, records, *, archive):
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
        report["archive"] = shared_controls.verify_archive(archive, check)
        audit = data.audit(check)
        if digest(audit) != AUDIT:
            raise ValueError("CPU commitment mismatch")
        write_json(folder / "audit.json", audit)
        # Check host-specific tensor identity before any disposable optimizer work.
        for name in MEMORY:
            torch.manual_seed(61)
            training._initialize(name, check=check)
        report["probe"] = preflight(folder, check)
        passed = report["probe"]["passed"]
    else:
        audit = json.loads((folder.parent / "preflight" / "audit.json").read_bytes())
        if digest(audit) != AUDIT:
            raise ValueError("preflight audit mismatch")
        report["archive"] = records["preflight"]["archive"]
        if stage == "controls":
            check(sum(attempt["device_forecast"].values()))
            result = shared_controls.rescore(archive, folder, audit, check)
            if result["archive"] != report["archive"]:
                raise ValueError("control archive changed")
            check_streams(result, audit)
            report["controls"] = result
            passed = result["passed"]
        else:
            # Re-hash all pinned originals. The memory stages never load old weights.
            shared_controls._chain(archive, check)
            passed = _memory(folder, report, audit, records, check)
    torch.cuda.synchronize()
    check()
    if stage != "controls":
        shared_controls._chain(archive, check)
    if head != at_shift.source():
        raise ValueError("source changed during run")
    report.update(passed=passed, files=inventory(folder), remaining_s=deadline - time.monotonic())
    write_json(folder / "candidate.json", report)
