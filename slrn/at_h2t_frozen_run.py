"""Frozen H2-T worker. No optimizer, fitting, checkpoint writes or calibration."""

import hashlib
import json
import time

import torch

from data import at_h2t_frozen as inputs
from eval.at_h2t_endpoint import batch, group_norms

from . import at_shift
from .at_h2t import SEED
from .at_h2t_frozen import BATCH, CELLS, HISTORIES, MODELS, PER_CELL
from .train import file_hash, prepare, write_json


def _state(model):
    state = hashlib.sha256()
    for name, value in (*model.named_parameters(), *model.named_buffers()):
        state.update(name.encode())
        state.update(value.detach().cpu().contiguous().numpy())
    return state.hexdigest()


def _grid(cases):
    cells = {key: [] for key in CELLS}
    for case in cases:
        s = case.sample
        cells[s.n_writes, s.queries[0].lag].append(case)
    if len({c.case_id for c in cases}) != HISTORIES or any(
        len(v) != PER_CELL for v in cells.values()
    ):
        raise ValueError("invalid seen subset")
    return cells


def _measure(model, cells, path, check):
    before = _state(model)
    weights = group_norms(model)
    collisions = 0
    candidate_collisions = 0
    count = 0
    with path.open("x") as out:
        for (n, lag), histories in cells.items():
            for i in range(0, len(histories), BATCH):
                check()
                record = batch(model, histories[i : i + BATCH], weights)
                rows = record["rows"]
                collisions += sum(r["collision"] for r in rows)
                candidate_collisions += sum(r["candidate_collision"] for r in rows)
                count += len(rows)
                line = {"load": n, "lag": lag, **record}
                out.write(json.dumps(line, allow_nan=False, separators=(",", ":")) + "\n")
            out.flush()
    if _state(model) != before or any(p.grad is not None for p in model.parameters()):
        raise ValueError("endpoint state changed or gradients retained")
    check()
    return {
        "state_sha256": before,
        "sha256": file_hash(path),
        "histories": count,
        "swap_collisions": collisions,
        "candidate_collisions": candidate_collisions,
    }


def run(matrix, root, deadline, attempt):
    check = at_shift.Budget(deadline)
    check()
    head = at_shift.source()
    receipt = inputs.verify_root(matrix, check)
    if inputs.MODELS != MODELS:
        raise ValueError("diagnostic identities changed")
    torch.set_num_threads(1)
    prepare(SEED, "cuda")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GB10":
        raise ValueError("expected one visible GB10")
    cells = _grid(inputs.select_cases(matrix, receipt, check))
    report = {
        "attempt": attempt,
        "commit": head,
        "matrix_commit": receipt["commit"],
        "matrix_report_sha256": inputs.REPORT_SHA256,
        "manifest_sha256": receipt["manifest_sha256"],
        "seen_sha256": json.loads((matrix / "streams.json").read_bytes())["digests"]["seen"],
        "environment": at_shift.environment(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "models": {},
        "updates": 0,
        "charged_train_positions": 0,
        "cumulative_positions": receipt["cumulative_positions"],
        "forward_positions": 0,
        "backward_sequences": 0,
        "passed": False,
    }
    for name in MODELS:
        print(name, flush=True)
        started = time.monotonic()
        model = inputs.load_model(matrix, receipt, name, check).cuda()
        torch.cuda.reset_peak_memory_stats()
        record = _measure(model, cells, root / f"{name}.jsonl", check)
        torch.cuda.synchronize()
        del model
        record.update(
            seconds=time.monotonic() - started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            checkpoint_sha256=receipt["models"][name]["training"]["checkpoint_sha256"],
        )
        report["models"][name] = record
        report["forward_positions"] += 2 * record["histories"] * 512
        report["backward_sequences"] += record["histories"]
        write_json(root / "progress.json", report)
    if inputs.verify_root(matrix, check) != receipt or at_shift.source() != head:
        raise ValueError("source or input receipt changed")
    check()
    report.update(passed=True, remaining_s=deadline - time.monotonic())
    write_json(root / "candidate.json", report)
