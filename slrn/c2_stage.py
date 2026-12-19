"""Two exploratory fits, using the existing functional CPU audit and archive."""

import torch

from eval import c2_archive, c2_screen

from . import at_shift, c2_gain, c2_preflight, c2_train, functional_run, functional_stage
from .c2_run import CALIBRATION, FITS, NAMESPACE, binding, reserved
from .cg_k_train import _state_hash
from .train import digest, prepare


def _fit(folder, report, records, audit, check, fits, bind):
    report["fit"] = {}
    inputs = bind(report, audit)
    prepared = c2_train.batches(inputs, check)
    for name in fits:
        path = folder / name
        path.mkdir()
        record = c2_train.fit(path, inputs, check, name=name, prepared=prepared)
        if (
            name != "C2-0"
            and record["initial_state_sha256"]
            != records["preflight"]["probe"]["arms"][name]["initial_state_sha256"]
        ):
            raise ValueError(f"{name} initialization changed")
        report["fit"][name] = {k: v for k, v in record.items() if k != "steps"}
    return True


def _restore(root, fit, audit, check, fits, bind):
    arms = {}
    for name in fits:
        path = root / "fit" / name
        model, record = c2_train.restore(path, bind(fit, audit), check, name=name)
        if fit["fit"][name] != {k: v for k, v in record.items() if k != "steps"}:
            raise ValueError(f"changed {name} checkpoint")
        arms[name] = model.to("cuda")
    return arms


def _check_states(arms, fit, fits):
    for name in fits:
        if _state_hash(arms[name]) != fit["fit"][name]["state_sha256"]:
            raise ValueError(f"screen changed {name} state")


def _execute(folder, report, records, models, audit, check):
    attempt = report["attempt"]
    stage = attempt["stage"]
    check(sum(attempt["device_forecast"].values()))
    if stage == "preflight":
        report["probe"] = c2_preflight.preflight(folder, check, report["calibration"])
        return report["probe"]["passed"]
    if stage == "fit":
        return _fit(folder, report, records, audit, check, FITS, binding)
    if stage != "screen":
        raise ValueError("unexpected C2 stage")
    fit = records["fit"]
    arms = _restore(folder.parent, fit, audit, check, FITS, binding)
    arms.update({k: m.to("cuda") for k, m in models.items()})
    report["screen"] = c2_screen.evaluate(arms, folder, audit, check)
    _check_states(arms, fit, FITS)
    return report["screen"]["valid"]


def _setup(deadline, attempt, records, archive, cpu, sha, namespace):
    check = at_shift.Budget(deadline)
    check()
    receipt, audit = functional_run.cpu_receipt(cpu, sha)
    # The older receipt binds the common data and M0. Pin this implementation separately.
    head = at_shift.source()
    if any(r["commit"] != head for r in records.values()):
        raise ValueError("C2 revision changed")
    torch.set_num_threads(1)
    prepare(21, "cuda")
    env = functional_stage._environment()
    if (
        env != receipt["environment"]
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() != "NVIDIA GB10"
    ):
        raise ValueError("original environment and one visible GB10 required")
    summary, models = c2_archive.load(archive, check)
    original = receipt["archive"]
    if (
        summary["backbone_sha256"] != original["backbone_sha256"]
        or summary["arms"]["M0"]["state_sha256"] != original["arms"]["M0"]["state_sha256"]
        or summary["train_sha256"] != audit["train_sha256"]["977"]
        or any(r["archive"] != summary for r in records.values())
    ):
        raise ValueError("archive changed since verification")
    report = {
        "namespace": namespace,
        "commit": head,
        "environment": dict(env, device=torch.cuda.get_device_name()),
        "attempt": attempt,
        "audit_sha256": functional_run.AUDIT,
        "cpu_sha256": sha,
        "archive": summary,
        "reserved_total": reserved(attempt["stage"]),
        "passed": False,
    }
    return report, models, audit, check


def _finish(folder, report, records, check, deadline, passed, archive, models):
    torch.cuda.synchronize()
    check()
    c2_archive.recheck(archive, report["archive"], models, check)
    functional_stage._finish(folder, report, records, check, deadline, passed)


def run(folder, deadline, attempt, records, *, archive, cpu, sha):
    report, models, audit, check = _setup(deadline, attempt, records, archive, cpu, sha, NAMESPACE)
    calibration = c2_gain.load_record()
    if digest(calibration) != CALIBRATION:
        raise ValueError("changed C2 calibration")
    report["calibration"] = calibration
    passed = _execute(folder, report, records, models, audit, check)
    _finish(folder, report, records, check, deadline, passed, archive, models)
