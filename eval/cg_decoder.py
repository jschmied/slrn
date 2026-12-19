"""One private CPU review on the frozen primary CG-K v2 decoders."""

import argparse
import hashlib
import json
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from slrn import at_shift
from slrn.train import file_hash, write_json

from . import cg_decoder_decision as decision
from . import cg_decoder_geometry as geometry
from . import cg_decoder_replay as replay
from . import cg_read_path as previous

REPORT = "2d5ca984a237296fdc4f2ba6b8b2d320216977272c89f75d5866fa97db361620"
PRIMARY = ("C2-0", "Q4-0")


def _verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"changed evidence {path.name}")
    return data


def _prior(folder):
    report = json.loads(_verified(folder / "report.json", REPORT))
    current = report["245"]
    outcome = previous.decision.decide(
        *(
            {arm: d[key] for arm, d in current.items()}
            for key in ("summary", "geometry", "gradients")
        )
    )
    if (
        outcome != report["decision"]
        or outcome["decision"] != "review_decoder_or_saturation"
        or not outcome["flags"]["scale"]
        or report["environment"] != at_shift.environment()
        or report["signal_sha256"] != previous.source.REPORT
        or report["training_positions"] != 0
    ):
        raise ValueError("unexpected read-path result or host")
    references = {}
    for stage in ("initial", "245"):
        for arm in previous.MEMORY:
            m = report[stage][arm]
            if m["rows_file"] != f"{arm}-{stage}.jsonl":
                raise ValueError("unexpected row file")
            raw = _verified(folder / m["rows_file"], m["rows_sha256"])
            if stage == "245" and arm in PRIMARY:
                references[arm] = [json.loads(line) for line in raw.splitlines()]
    return report, references


def _replicate(report, initial, trained, records):
    previous._verify_states(initial, trained, records)
    medians = {arm: previous.calibration(model) for arm, model in initial.items()}
    if report["calibration_rms"] != medians or report["scales"] != previous._scales(medians):
        raise ValueError("calibration mismatch")
    for arm, rec in records.items():
        if (
            report["initial"][arm]["state_sha256"] != rec["initial_state_sha256"]
            or report["245"][arm]["state_sha256"] != rec["state_sha256"]
            or report["245"][arm]["checkpoint_sha256"] != rec["checkpoint_sha256"]
        ):
            raise ValueError("unmatched read-path states")
    for stage, models in (("initial", initial), ("245", trained)):
        for arm in PRIMARY:
            if previous.geometry.geometry(models[arm]) != report[stage][arm]["geometry"]:
                raise ValueError(f"unmatched original dictionaries {arm} {stage}")


def _save(path, rows):
    sha = hashlib.sha256()
    with path.open("xb") as f:
        for row in rows:
            line = json.dumps(row, allow_nan=False, separators=(",", ":")).encode() + b"\n"
            f.write(line)
            sha.update(line)
    if sha.hexdigest() != file_hash(path):
        raise ValueError("corrupt decoder output")
    return {"file": path.name, "sha256": sha.hexdigest(), "rows": len(rows)}


def _functional(model, groups, scales, polars, signal, prior, path):
    rows = []
    for cell, cases in groups.items():
        for batch in batched(cases, 16):
            fresh = replay.run_batch(model, batch, scales, polars)
            for case, row in zip(batch, fresh, strict=True):
                row["cell"] = cell
                if row["case_id"] != case.case_id or previous._compare(row, signal[case.case_id]):
                    raise ValueError("v2 prediction or pairing changed")
                rows.append(row)
    for row, old in zip(rows, prior, strict=True):
        if any(
            row[k] != old[k]
            for k in ("case_id", "cell", "lag", "query", "target_write", "target", "blocks")
        ) or any(row["scores"][k] != old["scores"][k] for k in ("native", "S")):
            raise ValueError("unmatched CPU history, native or S score")
    receipt = _save(path, rows)
    return {"receipt": receipt, "summary": decision.summarize(rows)}


def _run(root, folder, output, head):
    prior, references = _prior(folder)
    signal, audit = previous.source.evidence(root)
    initial, trained, records, optimizers = previous.source.models(root / "signal", signal, audit)
    del optimizers
    _replicate(prior, initial, trained, records)
    groups, saved = previous.source.inputs(root / "signal", signal, audit)
    refs = geometry.bases()
    report = {
        "revision": head,
        "training_positions": 0,
        "read_path_sha256": REPORT,
        "environment": at_shift.environment(),
        "numpy": np.__version__,
        "signal_sha256": previous.source.REPORT,
        "scales": prior["scales"],
        "geometry": {},
        "functional": {},
    }
    polars = {arm: [] for arm in PRIMARY}
    for stage, models in (("initial", initial), ("245", trained)):
        report["geometry"][stage] = {}
        for arm in PRIMARY:
            print("Checking", arm, stage, flush=True)
            model = models[arm]
            blocks = []
            for index, block in enumerate(model.blocks):
                try:
                    matrices, stats = geometry.factors(block.memory)
                except ValueError as exc:
                    raise ValueError(f"{arm} {stage} block {index} {exc}") from exc
                if stage == "245":
                    polars[arm].append(matrices.polar)
                probes = geometry.probe(model, index, matrices, refs)
                stats["lags"] = {}
                for lag, pairs in probes.items():
                    path = output / f"{arm}-{stage}-b{index}-lag{lag}.jsonl"
                    stats["lags"][lag] = {
                        "receipt": _save(path, pairs),
                        "summary": decision.classify([pair["accuracy"] for pair in pairs]),
                    }
                blocks.append(stats)
            report["geometry"][stage][arm] = blocks
            write_json(output / "progress.json", report)
    for arm in PRIMARY:
        report["functional"][arm] = _functional(
            trained[arm],
            groups,
            prior["scales"][arm],
            polars[arm],
            saved[arm],
            references[arm],
            output / f"{arm}-245.jsonl",
        )
        write_json(output / "progress.json", report)
    previous._verify_states(initial, trained, records)
    if at_shift.source() != head:
        raise ValueError("code revision changed")
    report["decision"] = decision.decide(
        {a: report["geometry"]["245"][a][0]["lags"]["192"]["summary"] for a in PRIMARY},
        {a: report["functional"][a]["summary"] for a in PRIMARY},
    )
    write_json(output / "report.json", report)
    print("report SHA256", file_hash(output / "report.json"), flush=True)
    return report


def run(root, read_path, output):
    root, folder, output = (Path(p).resolve() for p in (root, read_path, output))
    if (
        not root.is_dir()
        or not folder.is_dir()
        or any(
            output.is_relative_to(p) for p in (root, folder, Path(__file__).resolve().parents[1])
        )
    ):
        raise ValueError("use two existing evidence roots and a separate private output")
    head = at_shift.source()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        return _run(root, folder, output, head)
    except Exception as error:
        write_json(
            output / "stopped.json",
            {"revision": head, "error": str(error), "training_positions": 0},
        )
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("--root", "--read-path", "--output"):
        parser.add_argument(name, type=Path, required=True)
    run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
