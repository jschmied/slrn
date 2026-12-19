"""Private, zero-fit query-conditioned width check for stopped CG-K v2."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from slrn import at_shift
from slrn.train import file_hash, write_json

from . import cg_decoder as decoder
from . import cg_width_decision as decision
from . import cg_width_evidence as evidence
from . import cg_width_replay as replay

ARMS = (*decoder.PRIMARY, "M0")


def _inputs(root, read_path, decoder_path):
    prior, refs = decoder._prior(read_path)
    checked = evidence.verify(decoder_path, refs)
    if any(checked["scales"][a] != prior["scales"][a] for a in decoder.PRIMARY):
        raise ValueError("decoder scales changed")
    m = prior["245"]["M0"]
    raw = decoder._verified(read_path / m["rows_file"], m["rows_sha256"])
    refs["M0"] = [json.loads(line) for line in raw.splitlines()]
    source = decoder.previous.source
    report, audit = source.evidence(root)
    initial, trained, records, optimizers = source.models(root / "signal", report, audit)
    del optimizers
    decoder._replicate(prior, initial, trained, records)
    groups, saved = source.inputs(root / "signal", report, audit)
    for arm in ARMS:
        for row in refs[arm]:
            if decoder.previous._compare(row, saved[arm][row["case_id"]]):
                raise ValueError("prior prediction disagrees with v2")
    return initial, trained, records, groups, prior["scales"], refs


def _run(root, read_path, decoder_path, output, head):
    initial, trained, records, groups, scales, refs = _inputs(root, read_path, decoder_path)
    report = {
        "revision": head,
        "training_positions": 0,
        "environment": at_shift.environment(),
        "numpy": np.__version__,
        "decoder_sha256": evidence.REPORT,
        "read_path_sha256": decoder.REPORT,
        "signal_sha256": decoder.previous.source.REPORT,
        "template_lag": 192,
        "arms": {},
    }
    for arm in ARMS:
        print("Checking", arm, flush=True)
        rows, scores = replay.measure(
            trained[arm], groups, scales.get(arm), refs[arm], output / f"{arm}.f64"
        )
        report["arms"][arm] = {
            "state_sha256": records[arm]["state_sha256"],
            "scores": scores,
            "receipt": decoder._save(output / f"{arm}.jsonl", rows),
            "summary": decision.summarize(arm, rows),
        }
        write_json(output / "progress.json", report)
    decoder.previous._verify_states(initial, trained, records)
    if at_shift.source() != head:
        raise ValueError("source revision changed")
    report["decision"] = decision.decide({a: report["arms"][a]["summary"] for a in ARMS})
    write_json(output / "report.json", report)
    print("report SHA256", file_hash(output / "report.json"), flush=True)
    return report


def run(root, read_path, decoder_path, output):
    folders = [Path(p).resolve() for p in (root, read_path, decoder_path)]
    output = Path(output).resolve()
    if (
        len(set(folders)) != 3
        or not all(p.is_dir() for p in folders)
        or any(output.is_relative_to(p) for p in (*folders, Path(__file__).resolve().parents[1]))
    ):
        raise ValueError("expected three evidence roots and a separate private output")
    head = at_shift.source()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        return _run(*folders, output, head)
    except Exception as error:
        write_json(
            output / "stopped.json",
            {"revision": head, "error": str(error), "training_positions": 0},
        )
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ("--root", "--read-path", "--decoder-path", "--output"):
        parser.add_argument(flag, type=Path, required=True)
    run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
