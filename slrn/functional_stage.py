"""Verify the original 21/22 archive and pin the CPU audit before device admission."""

import argparse
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from data import functional as data
from eval import cg_k_controls, functional_archive, functional_final

from . import at_shift, functional_preflight, functional_train
from .cg_k_run import checksum, inventory
from .cg_k_stage import check_streams
from .cg_k_train import _state_hash
from .functional_run import AUDIT, CONTROLS, NAMESPACE, binding, cpu_receipt, reserved, separate
from .train import digest, file_hash, prepare, write_json


def _environment():
    env = {**at_shift.environment(), "numpy": np.__version__, "cuda": torch.version.cuda}
    for key in ("python", "torch", "numpy", "cuda"):
        if env[key] != functional_archive.source._ENV[key]:
            raise ValueError(f"original {key} version required")
    return env


def _noop():
    pass


def cpu_verify(archive, output):
    separate(archive, output)
    if output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("use private CPU output outside the checkout")
    head = at_shift.source()
    torch.set_num_threads(1)
    prepare(21, "cpu")
    environment = _environment()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    summary, models = functional_archive.load(archive, _noop)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        model = functional_train._initialize("S32", binding=summary, check=_noop)
        initial = _state_hash(model)
    audit = data.audit(_noop)
    if digest(audit) != AUDIT or audit["train_sha256"]["977"] != summary["train_sha256"]:
        raise ValueError("canonical functional audit mismatch")
    write_json(output / "audit.json", audit)
    functional_archive.recheck(archive, summary, models, _noop)
    if head != at_shift.source():
        raise ValueError("source changed during verification")
    receipt = {
        "namespace": NAMESPACE,
        "commit": head,
        "archive": summary,
        "environment": environment,
        "initial_state_sha256": initial,
        "audit_sha256": AUDIT,
        "passed": True,
        "audit_file_sha256": file_hash(output / "audit.json"),
    }
    write_json(output / "receipt.json", receipt)
    sha = file_hash(output / "receipt.json")
    if cpu_receipt(output, sha) != (receipt, audit):
        raise ValueError("CPU receipt readback mismatch")
    return sha


def _execute(folder, report, records, models, audit, check):
    attempt = report["attempt"]
    stage = attempt["stage"]
    check(sum(attempt["device_forecast"].values()))
    if stage == "preflight":
        report["probe"] = functional_preflight.preflight(folder, check)
        return report["probe"]["passed"]
    if stage == "reference":
        controls = {name: models[name].to("cuda") for name in CONTROLS}
        result = cg_k_controls._run(
            controls,
            folder,
            check,
            partial(data.cases, check=check),
            1000,
            namespace=NAMESPACE,
            seed=92,
        )
        check_streams(result, audit)
        report["controls"] = dict(result, archive=report["archive"])
        return result["passed"]
    if stage == "fit":
        path = folder / "S32"
        path.mkdir()
        record = functional_train.fit(path, binding(report, audit), check)
        if record["initial_state_sha256"] != report["initial_state_sha256"]:
            raise ValueError("S32 initial state changed")
        report["fit"] = {k: v for k, v in record.items() if k != "steps"}
        return True
    if stage != "final":
        raise ValueError("unexpected functional stage")
    fit = records["fit"]
    path = folder.parent / "fit" / "S32"
    model, record = functional_train.restore(path, binding(fit, audit), check)
    if fit["fit"] != {k: v for k, v in record.items() if k != "steps"}:
        raise ValueError("changed S32 checkpoint")
    pair = {"S32": model.to("cuda"), "M0": models["M0"].to("cuda")}
    report["screen"] = functional_final.evaluate(pair, folder, audit, check)
    if _state_hash(model) != record["state_sha256"]:
        raise ValueError("screen changed S32 state")
    return report["screen"]["valid"]


def run(folder, deadline, attempt, records, *, archive, cpu, sha):
    """Called only by the guarded child. No stage can launch a successor."""
    check = at_shift.Budget(deadline)
    check()
    receipt, audit = cpu_receipt(cpu, sha)
    head = at_shift.source()
    if head != receipt["commit"] or any(r["commit"] != head for r in records.values()):
        raise ValueError("reviewed revision changed")
    torch.set_num_threads(1)
    prepare(21, "cuda")
    env = _environment()
    if (
        env != receipt["environment"]
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() != "NVIDIA GB10"
    ):
        raise ValueError("original environment and one visible GB10 required")
    environment = dict(env, device=torch.cuda.get_device_name())
    if any(r["environment"] != environment for r in records.values()):
        raise ValueError("environment changed")
    summary, models = functional_archive.load(archive, check)
    if summary != receipt["archive"]:
        raise ValueError("archive changed after CPU verification")
    report = {
        "namespace": NAMESPACE,
        "commit": head,
        "environment": environment,
        "attempt": attempt,
        "audit_sha256": AUDIT,
        "cpu_sha256": sha,
        "archive": summary,
        "reserved_total": reserved(attempt["stage"]),
        "initial_state_sha256": receipt["initial_state_sha256"],
        "passed": False,
    }
    passed = _execute(folder, report, records, models, audit, check)
    torch.cuda.synchronize()
    check()
    functional_archive.recheck(archive, summary, models, check)
    _finish(folder, report, records, check, deadline, passed)


def _finish(folder, report, records, check, deadline, passed):
    head = report["commit"]
    previous = report["attempt"]["prior_sha256"]
    for name, r in records.items():  # Newest first, as authenticated by guard._prior.
        check()
        prior = folder.parent / name
        if checksum(prior / "report.json") != previous or inventory(prior) != r["files"]:
            raise ValueError("prior evidence changed")
        previous = r["attempt"]["prior_sha256"]
    if head != at_shift.source():
        raise ValueError("source changed during stage")
    check()
    report.update(passed=passed, files=inventory(folder), remaining_s=deadline - time.monotonic())
    check()
    write_json(folder / "candidate.json", report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print("CPU receipt SHA256", cpu_verify(args.archive, args.output), flush=True)


if __name__ == "__main__":
    main()
