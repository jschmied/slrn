"""One private CPU diagnostic on the original stopped CG-K v2 screen."""

import argparse
import hashlib
import json
import math
from itertools import batched
from pathlib import Path
from statistics import median

import torch

from slrn import at_shift
from slrn.cg_k_v2_run import MEMORY
from slrn.cg_k_v2_train import _state_hash
from slrn.train import file_hash, write_json

from . import cg_path_decision as decision
from . import cg_path_geometry as geometry
from . import cg_path_grad as grad
from . import cg_path_inputs as source
from . import cg_path_replay as replay
from .cg_path_vectors import calibration


def _compare(row, original):
    score = row["scores"]["native"]
    for field in ("margin", "nll"):
        if not math.isclose(score[field], original[field], abs_tol=0.001, rel_tol=0):
            raise ValueError(f"unmatched native {field}")
    for current, saved in zip(row["blocks"], original["blocks"], strict=True):
        for field in ("read_rms", "local_rms"):
            if not abs(current[field] - saved[field]) <= 1e-5 + 0.001 * abs(saved[field]):
                raise ValueError(f"unmatched native {field}")
    mismatch = score["prediction"] != original["prediction"]
    if mismatch and max(abs(score["margin"]), abs(original["margin"])) > 0.001:
        raise ValueError("unmatched native prediction outside tolerance")
    return mismatch


def _path_medians(rows):
    """Summarize mechanism traces independently of the score decision."""
    groups = {}
    for row in rows:
        cell = row["cell"]
        groups.setdefault(cell, []).append(row)
        if cell.startswith("far/"):
            band = "lt192" if row["lag"] < 192 else "ge192"
            groups.setdefault(f"{cell}/{band}", []).append(row)
    result = {}
    for name, group in groups.items():
        blocks = []
        for batch in zip(*(row["blocks"] for row in group), strict=True):
            block = {}
            for field in batch[0]:
                values = [b[field] for b in batch if b[field] is not None]
                block[field] = median(values) if values else None
                if len(values) != len(batch):
                    block[field + "_defined"] = len(values)
            blocks.append(block)
        result[name] = {"histories": len(group), "blocks": blocks}
    return result


def _measure(model, groups, scales, reference, path):
    rows = []
    sha = hashlib.sha256()
    mismatches = []
    with path.open("xb") as out:
        for cell, cases in groups.items():
            for batch in batched(cases, 16):
                result = replay.run_batch(model, batch, scales)
                for case, row in zip(batch, result, strict=True):
                    query = case.sample.queries[0]
                    if (
                        row["case_id"],
                        row["query"],
                        row["target_write"],
                        row["lag"],
                        row["target"],
                    ) != (
                        case.case_id,
                        query.position,
                        query.write_position,
                        query.position - query.write_position,
                        int(case.sample.targets[query.position]),
                    ):
                        raise ValueError("wrong first-query replay")
                    if reference is not None and _compare(row, reference[case.case_id]):
                        mismatches.append(case.case_id)
                    row["cell"] = cell
                    rows.append(row)
                    line = json.dumps(row, allow_nan=False, separators=(",", ":")).encode() + b"\n"
                    out.write(line)
                    sha.update(line)
    if sha.hexdigest() != file_hash(path):
        raise ValueError("corrupt read-path rows")
    return {
        "summary": decision.summarize(rows),
        "path_medians": _path_medians(rows),
        "prediction_disagreements": mismatches,
        "rows_sha256": sha.hexdigest(),
        "rows_file": path.name,
    }


def _scales(medians):
    if set(medians) != set(MEMORY) or any(
        len(pair) != 2 or not all(0 < x < math.inf for x in pair) for pair in medians.values()
    ):
        raise ValueError("invalid calibration medians")
    return {
        arm: [m / x for m, x in zip(medians["M0"], pair, strict=True)]
        for arm, pair in medians.items()
        if arm != "M0"
    }


def _verify_states(initial, trained, records):
    for arm in MEMORY:
        for model, field in [
            (initial[arm], "initial_state_sha256"),
            (trained[arm], "state_sha256"),
        ]:
            if (
                model.training
                or _state_hash(model) != records[arm][field]
                or any(p.grad is not None for p in model.parameters())
            ):
                raise ValueError("frozen state changed")


def _run(root, output, head):
    report, audit = source.evidence(root)
    folder = root / "signal"
    initial, trained, records, optimizers = source.models(folder, report, audit)
    _verify_states(initial, trained, records)
    updates = {
        arm: grad.updates(model, optimizers[arm], records[arm]["steps"][-1]["lr"])
        for arm, model in trained.items()
    }
    del optimizers
    groups, references = source.inputs(folder, report, audit)
    medians = {arm: calibration(m) for arm, m in initial.items()}
    scales = _scales(medians)
    result = {
        "revision": head,
        "v2_revision": source.SOURCE,
        "signal_sha256": source.REPORT,
        "environment": at_shift.environment(),
        "training_positions": 0,
        "calibration_rms": medians,
        "scales": scales,
        "initial": {},
        "245": {},
    }
    for arm in MEMORY:
        print("Checking", arm, flush=True)
        record = records[arm]
        for stage, model in [("initial", initial[arm]), ("245", trained[arm])]:
            fitted = stage == "245"
            data = _measure(
                model,
                groups,
                scales.get(arm) if fitted else None,
                references[arm] if fitted else None,
                output / f"{arm}-{stage}.jsonl",
            )
            data["state_sha256"] = _state_hash(model)
            data["geometry"] = geometry.geometry(model)
            data["gradients"] = {k: grad.gradients(model, cs[:8]) for k, cs in groups.items()}
            if fitted:
                data["checkpoint_sha256"] = record["checkpoint_sha256"]
                data["updates"] = updates[arm]
                data["derivative"] = geometry.derivative(model, groups["far/16"][0])
            result[stage][arm] = data
            write_json(output / "progress.json", result)
    _verify_states(initial, trained, records)
    if at_shift.source() != head:
        raise ValueError("code revision changed")
    result["decision"] = decision.decide(
        *(
            {arm: data[key] for arm, data in result["245"].items()}
            for key in ("summary", "geometry", "gradients")
        )
    )
    write_json(output / "report.json", result)
    print("report SHA256", file_hash(output / "report.json"), flush=True)
    return result


def run(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if (
        not root.is_dir()
        or output.is_relative_to(root)
        or output.is_relative_to(Path(__file__).resolve().parents[1])
    ):
        raise ValueError("use an existing v2 root and a separate private output")
    head = at_shift.source()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        return _run(root, output, head)
    except Exception as error:
        write_json(
            output / "stopped.json",
            {"revision": head, "error": str(error), "training_positions": 0},
        )
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True, help="read-only cg-k-v2 evidence root")
    p.add_argument("--output", type=Path, required=True, help="new private directory")
    args = p.parse_args(argv)
    run(args.root, args.output)


if __name__ == "__main__":
    main()
