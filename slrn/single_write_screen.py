"""Run one approved A-K read screen, or its separately requested conditional repeat."""

import argparse
import json
from pathlib import Path

from . import gain
from . import single_write as protocol
from . import single_write_derivation as derivation
from .gain_screen import validation_budget
from .single_write_results import pass_record, results
from .train import file_hash, run, write_json


def matrix(root, device="cuda", batch_size=32, *, init_seed, data_seed, screen_pass=None):
    protocol.check_seeds(init_seed, data_seed)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("expected positive evaluation batch size")
    repeat = (init_seed, data_seed) == protocol.REPEAT
    if repeat != (screen_pass is not None):
        raise ValueError("supply --screen-pass only and always for the 41/42 repeat")
    metadata = {
        "experiment": protocol.VERSION,
        "init_seed": init_seed,
        "data_seed": data_seed,
        "device": device,
        "eval_batch_size": batch_size,
        "calibration_sha256": gain.RECORD_SHA256,
        "derivation_sha256": derivation.RECORD_SHA256,
        "screen_pass_sha256": file_hash(screen_pass) if repeat else None,
        "confirmatory": False,
    }
    summary = root / protocol.SUMMARY
    root.mkdir(exist_ok=True, parents=True)
    if summary.exists():
        previous = json.loads(summary.read_text())
        if any(previous[k] != value for k, value in metadata.items()):
            raise ValueError("use a separate root for this single-write run")
    elif any(root.iterdir()):
        raise ValueError("use a fresh root for this single-write run")

    def report(status, **results):
        row = dict(metadata, status=status, **results)
        write_json(summary, row)
        return row

    report("checking")
    try:
        streams = protocol.Streams(init_seed, data_seed, screen_pass, device=device)
        receipt = streams.receipt()
        write_json(root / protocol.AUDIT, receipt)
        metadata["preflight"] = streams.preflight
        report("running")

        def launch(label, updates, *, validation_only=False):
            unit = label == "D0-unit"
            return run(
                root,
                "A-K",
                "D0" if unit else label,
                seed=init_seed,
                device=device,
                updates=updates,
                count=gain.COUNT,
                batch_size=batch_size,
                validation_only=validation_only,
                gain_audit=streams,
                unscaled=unit,
            )

        updates, attempts = validation_budget(root, launch)
        if updates is None:
            return report("stopped", reason="validation limit", validation=attempts)
        for label in (*protocol.ORIGINALS, *streams.candidates):
            launch(label, updates)
        checked = results(root, receipt, init_seed, streams.candidates, updates)
        final = report("complete", validation=attempts, **checked)
        if not repeat and final["comparison"]["passed"]:
            write_json(root / protocol.PASS, pass_record(final))
        return final
    except (Exception, KeyboardInterrupt) as exc:
        report("stopped", reason=str(exc) or type(exc).__name__)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--init-seed", type=int, required=True)
    parser.add_argument("--data-seed", type=int, required=True)
    parser.add_argument("--screen-pass", type=Path)
    args = parser.parse_args()
    pair = args.init_seed, args.data_seed
    if pair not in (protocol.SCREEN, protocol.REPEAT) or (pair == protocol.REPEAT) != (
        args.screen_pass is not None
    ):
        parser.error("use 31/32 without --screen-pass or 41/42 with --screen-pass")
    result = matrix(
        args.root,
        args.device,
        args.eval_batch,
        init_seed=args.init_seed,
        data_seed=args.data_seed,
        screen_pass=args.screen_pass,
    )
    print(json.dumps(result, allow_nan=False))
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
