"""Apply the same post-projection scalar in both blocks, at inference only."""

import hashlib
import json
import time
from collections import Counter

import torch

from data import at_h2t
from data import at_h2t_frozen as frozen
from eval.at_h2t_gain_near import near
from eval.at_h2t_gain_swap import swaps
from eval.at_h2t_screen import _forward

from . import at_shift
from .at_h2t import SEED
from .at_h2t_frozen_run import _grid, _state
from .at_h2t_gain import COUNTS, GAIN, MODELS, SWAPS_SHA256
from .train import digest, file_hash, prepare, write_json

SWAP_COUNTS = (256, 255, 2)


def _cases(matrix, receipt, registry, check):
    cells = _grid(frozen.select_cases(matrix, receipt, check))
    distant = [case for (n, _), group in cells.items() if n in (2, 4) for case in group]
    triples = [(c.sample.n_writes, c.sample.queries[0].lag, c.case_id) for c in distant]
    if digest(triples) != SWAPS_SHA256:
        raise ValueError("expected the prior ordered swap subset")
    close = []
    h = hashlib.sha256()
    for case in at_h2t.iter_cases("near"):
        check()
        if case.source != "near":
            raise ValueError("unexpected stream")
        at_h2t.update_digest(h, case)
        close.append(case)
    if len(close) != 8000 or h.hexdigest() != registry["digests"]["near"]:
        raise ValueError("near stream digest mismatch")
    return distant, close


class Predictor:
    def __init__(self):
        self.sequences = Counter()

    @torch.inference_mode()
    def __call__(self, model, samples, values, check, parity):
        if (
            model.training
            or len(model.blocks) != 2
            or any(hasattr(b, "read_gain") for b in model.blocks)
        ):
            raise ValueError("expected unmodified eval blocks")
        device = next(model.parameters()).device
        public = [s.public() for s in samples]
        if values is not None:
            for fields, value in zip(public, values, strict=True):
                fields["value"] = value
        fields = {k: torch.stack([x[k] for x in public]).to(device) for k in public[0]}
        times = torch.tensor([s.queries[0].position for s in samples], device=device)
        if parity:
            native = _forward(model, fields, times, check)
            self.sequences["native"] += len(samples)
        # Block.forward already multiplies the projected read before residual addition.
        # A plain scalar is temporary and never enters a checkpoint or a parameter.
        try:
            for block in model.blocks:
                block.read_gain = 1.0
            unity = _forward(model, fields, times, check)
            self.sequences["unity"] += len(samples)
            if parity and not torch.equal(native, unity):
                raise ValueError("unity gain changed query logits")
            for block in model.blocks:
                block.read_gain = float(GAIN)
            amplified = _forward(model, fields, times, check)
            self.sequences["amplified"] += len(samples)
            return unity, amplified
        finally:
            for block in model.blocks:
                if hasattr(block, "read_gain"):
                    del block.read_gain


@torch.inference_mode()
def _measure(model, name, distant, close, summary, root, check):
    state = _state(model)
    predict = Predictor()
    swap_path = root / f"{name}-swaps.jsonl"
    near_path = root / f"{name}-near.jsonl"
    results = swaps(model, distant, swap_path, predict, check)
    counts = results["overall"]
    if (counts["histories"], counts["effective"], counts["candidate_collisions"]) != SWAP_COUNTS:
        raise ValueError("unexpected frozen swap counts")
    regressions = near(model, name, close, summary, near_path, predict, check)
    if predict.sequences != COUNTS or _state(model) != state:
        raise ValueError("incorrect pass counts or changed model")
    check()
    return {
        "sequences": dict(predict.sequences),
        "state_sha256": state,
        "swaps": results,
        "swaps_sha256": file_hash(swap_path),
        "near": regressions,
        "near_sha256": file_hash(near_path),
    }


def run(matrix, root, deadline, attempt):
    check = at_shift.Budget(deadline)
    check()
    head = at_shift.source()
    receipt = frozen.verify_root(matrix, check)
    registry = json.loads(frozen._read(matrix / "streams.json", receipt["manifest_sha256"], check))
    summary = json.loads(frozen._read(matrix / "summary.json", receipt["summary_sha256"], check))
    torch.set_num_threads(1)
    prepare(SEED, "cuda")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GB10":
        raise ValueError("expected one visible GB10")
    distant, close = _cases(matrix, receipt, registry, check)
    report = {
        "attempt": attempt,
        "commit": head,
        "matrix_commit": receipt["commit"],
        "matrix_report_sha256": frozen.REPORT_SHA256,
        "matrix_summary_sha256": receipt["summary_sha256"],
        "manifest_sha256": receipt["manifest_sha256"],
        "swaps_sha256": SWAPS_SHA256,
        "seen_sha256": registry["digests"]["seen"],
        "near_sha256": registry["digests"]["near"],
        "environment": at_shift.environment(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "models": {},
        "gain": GAIN,
        "updates": 0,
        "charged_train_positions": 0,
        "cumulative_positions": receipt["cumulative_positions"],
        "forward_positions": 0,
        "passed": False,
    }
    for name in MODELS:
        print(name, flush=True)
        started = time.monotonic()
        model = frozen.load_model(matrix, receipt, name, check).cuda()
        torch.cuda.reset_peak_memory_stats()
        record = _measure(model, name, distant, close, summary, root, check)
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
    if frozen.verify_root(matrix, check) != receipt or at_shift.source() != head:
        raise ValueError("source or input receipt changed")
    check()
    report.update(passed=True, remaining_s=deadline - time.monotonic())
    write_json(root / "candidate.json", report)
