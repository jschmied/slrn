"""Audit the read, residual branches and vocabulary head at frozen CG-K v2 update 245."""

import argparse
import math
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from data.synthetic import QUERY
from slrn import at_shift
from slrn.train import file_hash, write_json

from . import cg_alignment_decision as decision
from . import cg_alignment_evidence as evidence
from . import cg_alignment_path as path
from . import cg_alignment_swap as swap
from . import cg_width as width
from .cg_k_signal import _close
from .cg_path_replay import _native


def _check_prior(row, prior):
    if any(
        row[k] != prior[k] for k in ("case_id", "cell", "query", "target", "target_write", "lag")
    ):
        raise ValueError("unmatched first-query history")
    for mode, trace in row["modes"].items():
        current = trace["trace"]["paths"]["11"]
        saved = prior["scores"][mode]
        if current["prediction"] != saved["prediction"] or any(
            not math.isclose(current[k], saved[k], abs_tol=1e-4, rel_tol=0)
            for k in ("nll", "margin")
        ):
            raise ValueError(f"{mode} prior score mismatch")


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def _batch(model, cases, cell, scales):
    samples = [c.sample for c in cases]
    public = [s.public() for s in samples]
    inputs = {k: torch.stack([x[k] for x in public]) for k in public[0]}
    queries = inputs["kind"] == QUERY
    if not queries.any(1).all() or inputs["lag"].count_nonzero():
        raise ValueError("missing query or nonzero public lag")
    index = torch.arange(len(cases)), queries.long().argmax(1)
    if index[1].tolist() != [s.queries[0].position for s in samples]:
        raise ValueError("wrong first query")
    targets = torch.stack([s.targets for s in samples])[index]
    logits, traces, past = _native(model, inputs, index, True)
    local = traces[0].local[index]
    native = [tr.reads[index] for tr in traces]
    memory_off = model(**inputs, memory_off=True)[0][index]
    reads = {"native": native}
    if scales is not None:
        reads["S"] = [x * s for x, s in zip(native, scales, strict=True)]
    traces_by_mode, full, off = {}, {}, {}
    for mode, pair in reads.items():
        traces_by_mode[mode], full[mode], off[mode] = path.masks(model, local, past, pair, targets)
        _close(off[mode]["logits"], memory_off, "memory-off full forward")
    _close(full["native"]["logits"], logits, "native full forward")
    swaps = swap.run(model, inputs, local, past, full, off, scales) if cell == "far/1" else None
    rows = []
    for i, case in enumerate(cases):
        q = case.sample.queries[0]
        modes = {mode: {"trace": data[i]} for mode, data in traces_by_mode.items()}
        if swaps is not None:
            for mode, info in modes.items():
                info["swaps"] = swaps[mode][i]
        rows.append(
            {
                "case_id": case.case_id,
                "cell": cell,
                "query": q.position,
                "target": int(targets[i]),
                "target_write": q.write_position,
                "lag": q.lag,
                "modes": modes,
            }
        )
    return rows


def _run(root, read_path, decoder_path, width_path, output, head):
    initial, trained, records, groups, scales, refs = width._inputs(root, read_path, decoder_path)
    evidence.verify(width_path, refs, records)
    report = {
        "revision": head,
        "training_positions": 0,
        "environment": at_shift.environment(),
        "numpy": np.__version__,
        "width_sha256": evidence.REPORT,
        "decoder_sha256": width.evidence.REPORT,
        "read_path_sha256": width.decoder.REPORT,
        "signal_sha256": width.decoder.previous.source.REPORT,
        "scales": {k: scales[k] for k in width.decoder.PRIMARY},
        "arms": {},
    }
    for arm in width.ARMS:
        print("Checking", arm, flush=True)
        rows = []
        for cell, cases in groups.items():
            for batch in batched(cases, 16):
                rows.extend(_batch(trained[arm], batch, cell, scales.get(arm)))
        for row, ref in zip(rows, refs[arm], strict=True):
            _check_prior(row, ref)
        report["arms"][arm] = {
            "state_sha256": records[arm]["state_sha256"],
            "receipt": width.decoder._save(output / f"{arm}.jsonl", rows),
            "summary": decision.summarize(arm, rows),
        }
        write_json(output / "progress.json", report)
    width.decoder.previous._verify_states(initial, trained, records)
    if at_shift.source() != head:
        raise ValueError("source revision changed")
    report["decision"] = decision.decide({a: report["arms"][a]["summary"] for a in width.ARMS})
    write_json(output / "report.json", report)
    print("report SHA256", file_hash(output / "report.json"), flush=True)
    return report


def run(root, read_path, decoder_path, width_path, output):
    folders = [Path(p).resolve() for p in (root, read_path, decoder_path, width_path)]
    output = Path(output).resolve()
    if (
        len(set(folders)) != 4
        or not all(p.is_dir() for p in folders)
        or any(output.is_relative_to(p) for p in (*folders, Path(__file__).resolve().parents[1]))
    ):
        raise ValueError("expected four evidence roots and a separate private output")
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
    for flag in ("--root", "--read-path", "--decoder-path", "--width-path", "--output"):
        parser.add_argument(flag, type=Path, required=True)
    run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
