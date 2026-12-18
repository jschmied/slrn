"""Only the approved A-K v1 matrix. This command opens the new screen."""

import argparse
import json
from pathlib import Path

from data.gain_audit import AuditedStreams
from eval.decision import decide, validation_passes
from eval.gain_diagnostics import paired_gain

from . import budget, gain
from .gain_preflight import check_device
from .model import configurations
from .train import run, write_json


def _read(path):
    return json.loads(path.read_text())


def _paired(path):
    return path.parent / _read(path)["evaluation"]["paired_file"]


def matrix(
    root: Path, device="cuda", batch_size=32, *, init_seed=gain.INIT_SEED, data_seed=gain.DATA_SEED
):
    gain.check_seeds(init_seed, data_seed)
    if batch_size < 1:
        raise ValueError("expected positive evaluation batch size")
    root.mkdir(exist_ok=True, parents=True)
    metadata = {
        "experiment": gain.VERSION,
        "data_seed": data_seed,
        "init_seed": init_seed,
        "calibration_sha256": gain.RECORD_SHA256,
        "confirmatory": False,  # Chapter 6 G2b has a separate multi-seed protocol.
        "d0_replication": (init_seed, data_seed) == gain.REPLICATION,
    }
    summary = root / "gain-summary.json"

    if summary.exists():
        previous = _read(summary)
        if (previous["init_seed"], previous["data_seed"]) != (init_seed, data_seed):
            raise ValueError("use a separate root for each seed pair")

    def report(status, **results):
        row = dict(metadata, status=status, **results)
        write_json(summary, row)
        return row

    report("auditing")
    try:
        record = gain.load_record()
        streams = AuditedStreams(data_seed)
        receipt = streams.receipt()
        if receipt["data_seed"] != data_seed:
            raise ValueError("audited data seed mismatch")
        if receipt["calibration_input_sha256"] != record["input_sha256"]:
            raise ValueError("calibration history digest mismatch")
        write_json(root / "gain-audit.json", receipt)
        report("preflight")
        metadata["preflight"] = check_device(device, init_seed, data_seed)
        report("running")
        return _run_matrix(root, device, batch_size, streams, report, init_seed)
    except (Exception, KeyboardInterrupt) as exc:
        report("stopped", reason=str(exc) or type(exc).__name__)
        raise


def validation_budget(root, launch):
    """Select the common final update from validation controls only."""
    attempts = []
    for updates in (budget.SCREENING_UPDATES, budget.ESCALATION_UPDATES):
        controls = {v: launch(v, updates, validation_only=True) for v in ("T0", "T1")}
        attempts.append({k: str(v.relative_to(root)) for k, v in controls.items()})
        if all(validation_passes("A-K", v, _read(p)["evaluation"]) for v, p in controls.items()):
            break
    else:
        return None, attempts

    return updates, attempts


def _run_matrix(root, device, batch_size, streams, report, init_seed):
    receipt = streams.receipt()
    data_seed = receipt["data_seed"]

    def launch(variant, updates, *, validation_only=False, unscaled=False):
        return run(
            root,
            "A-K",
            variant,
            seed=init_seed,
            updates=updates,
            device=device,
            count=gain.COUNT,
            batch_size=batch_size,
            validation_only=validation_only,
            gain_audit=streams,
            unscaled=unscaled,
        )

    updates, attempts = validation_budget(root, launch)
    if updates is None:
        return report("stopped", reason="validation limit", validation=attempts)

    paths = {v: launch(v, updates) for v, _ in configurations("A-K")}
    chapter6 = decide(list(paths.values()))["tasks"]["A-K"]
    if chapter6["decision"] not in ("review", "screen_pass"):
        raise ValueError(f"chapter 6 integrity or validation failure: {chapter6}")
    paths["D0-unit"] = launch("D0", updates, unscaled=True)
    for label, path in paths.items():
        row = _read(path)
        options = gain.settings(
            row["variant"], unscaled=label == "D0-unit", init_seed=init_seed, data_seed=data_seed
        )
        if (
            row["train_data_hash"] != receipt["train_sha256"][str(updates)]
            or any(row[k] != value for k, value in options.items())
            or row["training"]["seed"] != data_seed
        ):
            raise ValueError(f"inconsistent A-K run for {label}")
        ev = row["evaluation"]
        if label not in ("T0", "T1"):
            diag = ev["gain_diagnostics"]
            if (
                len(diag["read_local_rms"]) != 2 * len(ev["cells"])
                or not diag["nonquery_reads_zero"]
                or diag["target_only"]["sequences"] != gain.COUNT
                or not ev["memory_off"]
                or not ev["leakage_checks"]
                or not ev["leakage_ok"]
            ):
                raise ValueError(f"incomplete diagnostics for {label}")
    main = paired_gain(_paired(paths["D0"]), _paired(paths["D0-unit"]))
    if main["sequences"] != gain.COUNT:
        raise ValueError("wrong number of paired A1 histories")
    main["conclusion"] = (
        "exploratory improvement at load, needs independent confirmation"
        if main["clear_improvement"]
        else "no clear improvement at load"
    )
    if (init_seed, data_seed) == gain.REPLICATION:
        if chapter6["decision"] == "review":
            main["conclusion"] = "controls require review before interpreting replication"
        elif main["clear_improvement"]:
            main["conclusion"] = "D0 improvement reproduced in one independent seed pair"
    return report(
        "complete",
        optimizer_updates=updates,
        validation=attempts,
        reports={k: str(v.relative_to(root)) for k, v in paths.items()},
        chapter6=chapter6,
        paired_d0=main,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--init-seed", type=int, default=gain.INIT_SEED)
    parser.add_argument("--data-seed", type=int, default=gain.DATA_SEED)
    args = parser.parse_args()
    if (args.init_seed, args.data_seed) not in (gain.ORIGINAL, gain.REPLICATION):
        parser.error("use --init-seed 11 --data-seed 12 or --init-seed 21 --data-seed 22")
    print(
        json.dumps(
            matrix(
                args.root,
                args.device,
                args.eval_batch,
                init_seed=args.init_seed,
                data_seed=args.data_seed,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
