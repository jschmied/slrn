"""One frozen evaluation. No optimizer, amplification search or checkpoint writes."""

import json
import time
from pathlib import Path

import torch

from data import at_h2t_frozen as frozen
from data.at_h2t_crossed import cases, load_t0
from eval.at_h2t_crossed import crossed, decide
from eval.at_h2t_gain_near import near
from eval.at_h2t_screen import _forward, _inputs

from . import at_shift
from .at_h2t import SEED
from .at_h2t_crossed import MODELS, counts
from .at_h2t_frozen_run import _state
from .at_h2t_gain_run import Predictor
from .train import file_hash, prepare, write_json

PRIOR = Path(__file__).resolve().parents[1] / "docs/results/at-h2t-gain-2026-12-19"
PINS = {
    "summary": "2e178bbb28a8414aa1dc11f45235bc83470be296625f1d778fcfd5a85c1eeb63",
    "D0-L": "b006a56037589fc60a4c1c6ea481aad1d48606bce31914fd94358a66da4904e7",
    "D1-L-P1": "b5790b965bfc74366dfd88a3a4ac1df927f35f6fd85e5aba94087508cae5dbdd",
    "D1-L-P2": "4c404a33e922ed83c21a59bf97f9d298f85c58312d1a70651dcf2f277cdc337d",
    "M0": "9365225238607bb7d203b70f3201cdd1ae061f3d69b71452dd3e91526d4ccf0a",
}


def prior(name, check):
    return json.loads(frozen._read(PRIOR / f"{name}.json", PINS[name], check))


def check_near(name, result, check):
    expected = prior(name, check)["near"]["by_load"]
    for n, cell in expected.items():
        actual = result["by_load"][n]
        pairs = [(actual, cell)] + [
            (actual["by_offset"][k], v) for k, v in cell["by_offset"].items()
        ]
        for x, y in pairs:
            if any(
                x[key] != y[key]
                for key in ("count", "unity_correct", "amplified_correct", "gains", "losses")
            ):
                raise ValueError(f"{name} near replay mismatch at load {n}")


class Native:
    """One native T0 pass. Both slots of the existing paired near scorer see it."""

    def __init__(self):
        self.sequences = {"native": 0}

    def __call__(self, model, samples, values, check, parity):
        if model.training or values is not None or any(b.memory is not None for b in model.blocks):
            raise ValueError("expected native T0")
        fields, times = _inputs(samples, next(model.parameters()).device)
        scores = _forward(model, fields, times, check)
        self.sequences["native"] += len(samples)
        return scores, scores


@torch.inference_mode()
def measure(model, name, distant, close, summary, root, check):
    state = _state(model)
    if name != "T0" and state != prior("summary", check)["models"][name]["state_sha256"]:
        raise ValueError("previous model state mismatch")
    predict = Native() if name == "T0" else Predictor()
    p = root / f"{name}-crossed.jsonl"
    q = root / f"{name}-near.jsonl"
    result = crossed(model, name, distant, p, predict, check)
    regression = near(model, name, close, summary, q, predict, check)
    if name != "T0":
        check_near(name, regression, check)
    if predict.sequences != counts(name) or _state(model) != state:
        raise ValueError("pass count or state mismatch")
    return {
        "state_sha256": state,
        "sequences": dict(predict.sequences),
        "crossed": result,
        "crossed_sha256": file_hash(p),
        "near": regression,
        "near_sha256": file_hash(q),
    }


def run(matrix, root, deadline, attempt):
    check = at_shift.Budget(deadline)
    head = at_shift.source()
    receipt, registry = frozen._receipts(matrix, check)
    ref = prior("summary", check)
    if (
        ref["seen_sha256"] != registry["digests"]["seen"]
        or ref["near_sha256"] != registry["digests"]["near"]
        or ref["matrix_summary_sha256"] != receipt["summary_sha256"]
    ):
        raise ValueError("gain input mismatch")
    summary = json.loads(frozen._read(matrix / "summary.json", receipt["summary_sha256"], check))
    torch.set_num_threads(1)
    prepare(SEED, "cuda")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GB10":
        raise ValueError("expected one visible GB10")
    distant = cases("seen", registry, check)
    close = cases("near", registry, check)
    report = {
        "attempt": attempt,
        "commit": head,
        "matrix_commit": receipt["commit"],
        "matrix_report_sha256": frozen.REPORT_SHA256,
        "matrix_summary_sha256": receipt["summary_sha256"],
        "manifest_sha256": receipt["manifest_sha256"],
        "prior": PINS,
        "seen_sha256": ref["seen_sha256"],
        "near_sha256": ref["near_sha256"],
        "environment": at_shift.environment(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "models": {},
        "updates": 0,
        "charged_train_positions": 0,
        "cumulative_positions": receipt["cumulative_positions"],
        "forward_positions": 0,
        "passed": False,
    }
    remaining = sum(attempt["forecast"].values())
    for name in MODELS:
        check(remaining)
        print(name, flush=True)
        started = time.monotonic()
        model = (
            load_t0(matrix, receipt, check)
            if name == "T0"
            else frozen.load_model(matrix, receipt, name, check)
        ).cuda()
        torch.cuda.reset_peak_memory_stats()
        record = measure(model, name, distant, close, summary, root, check)
        torch.cuda.synchronize()
        del model
        record.update(
            seconds=time.monotonic() - started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            checkpoint_sha256=receipt["models"][name]["training"]["checkpoint_sha256"],
        )
        report["models"][name] = record
        report["forward_positions"] += 512 * sum(record["sequences"].values())
        write_json(root / "progress.json", report)
        remaining -= attempt["forecast"][name]
    if frozen.verify_root(matrix, check) != receipt or at_shift.source() != head:
        raise ValueError("inputs or source changed")
    check()
    report.update(
        passed=True, decision=decide(report["models"]), remaining_s=deadline - time.monotonic()
    )
    write_json(root / "candidate.json", report)
