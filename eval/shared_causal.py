"""One private CPU diagnostic on the stopped shared retrieval checkpoints."""

import argparse
from itertools import batched
from pathlib import Path

import torch

from slrn import at_shift
from slrn.cg_k_train import _state_hash
from slrn.train import file_hash, write_json

from . import shared_causal_decision as decision
from . import shared_causal_evidence as evidence
from . import shared_causal_path as path
from .cg_decoder import _save
from .shared_signal_decision import ARMS


def _run(root, output, head):
    prior, audit = evidence.evidence(root)
    models, groups, refs = evidence.inputs(root, prior, audit)
    report = {
        "revision": head,
        "environment": at_shift.environment(),
        "signal_sha256": evidence.REPORT,
        "training_positions": 0,
        "xor": 85,
        "arms": {},
    }
    paired = {}
    for name in ARMS:
        print("Replaying", name, flush=True)
        rows = []
        for cell in decision.CELLS:
            for pairs in batched(zip(groups[cell], refs[name][cell], strict=True), 16):
                cases, saved = zip(*pairs, strict=True)
                rows.extend(path.batch(models[name], cases, saved))
        receipt = _save(output / f"{name}.jsonl", rows)
        report["arms"][name] = {
            "receipt": receipt,
            "state_sha256": prior["fits"][name]["state_sha256"],
        }
        paired[name] = rows
        write_json(output / "progress.json", report)

    outcome = decision.decide(paired)
    for name in ARMS:
        item = report["arms"][name]
        receipt = item["receipt"]
        if (
            _state_hash(models[name]) != item["state_sha256"]
            or file_hash(output / receipt["file"]) != receipt["sha256"]
        ):
            raise ValueError(f"{name} state or output changed")
    if evidence.evidence(root) != (prior, audit) or at_shift.source() != head:
        raise ValueError("evidence or source changed")
    report.update(outcome)
    write_json(output / "report.json", report)
    print(report["decision"], "report SHA256", file_hash(output / "report.json"), flush=True)
    return report


def run(root, output):
    root, output = Path(root), Path(output)
    if root.is_symlink() or output.is_symlink() or not root.is_dir():
        raise ValueError("expected original evidence and fresh private output")
    root, output = root.resolve(), output.resolve()
    if output.is_relative_to(root) or output.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("output must be outside evidence and checkout")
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
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.root, args.output)


if __name__ == "__main__":
    main()
