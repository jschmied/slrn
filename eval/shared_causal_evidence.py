"""Read-only replay of the stopped shared retrieval study through update 245."""

import json
from hashlib import sha256
from pathlib import Path

import torch

from data import shared_retrieval as data
from data.manifests import fingerprint
from data.synthetic import WRITE
from slrn import at_shift, cg_k_train, shared_run
from slrn.cg_k_stage import signal_inputs
from slrn.checkpoint import ResumeState
from slrn.shared_model import SharedModel
from slrn.train import digest, prepare

from . import cg_k_signal, cg_path_inputs, shared_signal
from .shared_signal_decision import ARMS, CELLS, COUNT

REPORT = "6ddbce3dcca1794cb6bd0f078732ba437da4cc4d6ebe532fd285f146ec077d54"
SOURCE = "288a106c099d3619864c89122ed04897ce952587"
_FAR = ("far/1", "far/4", "far/16")


def evidence(root: Path):
    """Authenticate the original allocation, including the two passing stages."""
    folder = root / "signal"
    path = folder / "report.json"
    final = root / "final"
    if (
        root.is_symlink()
        or folder.is_symlink()
        or path.is_symlink()
        or not path.is_file()
        or final.exists()
        or final.is_symlink()
    ):
        raise ValueError("expected the original stopped shared study")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != REPORT:
        raise ValueError("wrong shared signal report")
    report = json.loads(raw)
    attempt = report["attempt"]
    if (
        attempt["stage"] != "signal"
        or report["passed"] is not False
        or report["decision"]["stop"] is not True
    ):
        raise ValueError("missing shared signal stop")
    # validate recomputes the decision and checks each file in the stage inventory.
    shared_run.validate(folder, report, attempt)
    prior = shared_run.prior(root, "signal", attempt["prior_sha256"])
    env = at_shift.environment()
    if any(report["environment"][key] != value for key, value in env.items()):
        raise ValueError("use the original shared study CPU host and environment")
    for stage, record in {**prior, "signal": report}.items():
        if (
            record["commit"] != SOURCE
            or record["environment"] != report["environment"]
            or record["archive"] != report["archive"]
        ):
            raise ValueError(f"{stage} source, environment or archive mismatch")
        # The dispatcher excludes the worker candidate from the inventory.
        candidate = {k: v for k, v in record.items() if k != "elapsed_s"}
        if (root / stage / "candidate.json").read_bytes() != (
            json.dumps(candidate, indent=2) + "\n"
        ).encode():
            raise ValueError(f"{stage} candidate mismatch")
    audit = shared_run._read(root / "preflight/audit.json")
    if (
        digest(audit) != shared_run.AUDIT
        or audit["train_sha256"] != report["archive"]["train_sha256"]
        or audit["ordered_ids_sha256"]["train"] != report["archive"]["ordered_train_ids_sha256"]
    ):
        raise ValueError("shared audit mismatch")
    return report, audit


def _model(folder, name, report, audit):
    prepare(61, "cpu")
    model = SharedModel(name).eval()
    attempt = report["attempt"]
    binding = {
        "namespace": shared_run.NAMESPACE,
        "commit": SOURCE,
        "audit_sha256": shared_run.AUDIT,
        "train_sha256": audit["train_sha256"],
        "ordered_ids_sha256": audit["ordered_ids_sha256"],
        "attempt_sha256": digest(attempt),
        "controls_sha256": attempt["prior_sha256"],
    }
    identity = {
        "binding": binding,
        "name": name,
        "variant": model.variant,
        "task": "A-K",
        "permutation": "P1",
        "seed": 61,
        "data_seed": 62,
        "device": "cuda:0",
        "initial_state_sha256": cg_k_train._state_hash(model),
        "parameters_trainable": sum(p.numel() for p in model.parameters()),
        "ordered_train_ids_sha256": audit["ordered_ids_sha256"]["train"],
        "training_hashes": audit["train_sha256"],
    }
    state = ResumeState("A-K", 62, 245)
    hashes = {int(k): v for k, v in audit["train_sha256"].items()}
    cg_k_train._check_files(folder, (245,))
    record, raw = cg_k_train._read_checkpoint(folder, identity, state, hashes, 1220, lambda: None)
    if any(record[k] != v for k, v in report["fits"][name].items()):
        raise ValueError(f"{name} checkpoint fit mismatch")
    cg_path_inputs._load(model, raw, record)
    if any(
        p.device.type != "cpu" or p.dtype != torch.float32 or not p.isfinite().all()
        for p in model.parameters()
    ):
        raise ValueError(f"expected finite FP32 CPU parameters for {name}")
    return model


def _history(case):
    s = case.sample
    q = s.queries[0]
    addresses = cg_k_signal._addresses(s)
    matches = ((s.kind == WRITE) & (s.key == s.key[q.position])).nonzero().flatten().tolist()
    if (
        case.intervention is not None
        or s.public()["lag"].any()
        or matches != [q.write_position]
        or (s.split == "far" and (q.load_at_query != s.n_writes or q.lag < 128))
    ):
        raise ValueError(f"invalid first-query history {case.case_id}")
    return {
        "case_id": case.case_id,
        "split": s.split,
        "n": s.n_writes,
        "query": q.position,
        "target_write": q.write_position,
        "lag": q.lag,
        "load": q.load_at_query,
        "target": int(s.targets[q.position]),
        "other_writes": addresses[1 : q.load_at_query],
    }


def _rows(path, name, receipt, histories, hashes):
    raw = path.read_bytes()
    if path.is_symlink() or sha256(raw).hexdigest() != receipt["rows_sha256"]:
        raise ValueError(f"{name} signal rows changed")
    lines = raw.splitlines()
    if len(lines) != receipt["rows"] or len(lines) != COUNT * len(CELLS):
        raise ValueError(f"{name} wrong signal row count")
    source = iter(lines)
    refs = {}
    for cell in CELLS:
        rows = []
        for expected in histories[cell]:
            row = json.loads(next(source))
            json.dumps(row, allow_nan=False)
            if row["name"] != name or any(row[k] != v for k, v in expected.items()):
                raise ValueError(f"{name} {cell} unmatched signal history")
            for score in (row["full"], row["read_only"]):
                if (
                    score["correct"] is not (score["prediction"] == row["target"])
                    or not 0 <= score["prediction"] < 256
                    or score["nll"] < 0
                    or (score["margin"] != 0 and score["correct"] is not (score["margin"] > 0))
                ):
                    raise ValueError(f"{name} {cell} invalid score")
            direct = row["read_only"]
            if (
                not 1 <= direct["rank"] <= 256
                or direct["strict_hit"] is not (direct["rank"] == 1)
                or direct["strict_hit"] is not (direct["margin"] > 0)
            ):
                raise ValueError(f"{name} {cell} invalid direct rank")
            rows.append(row)
        summary = shared_signal._summary(rows)
        summary["input_sha256"] = hashes[cell]
        if summary != receipt["cells"][cell]:
            raise ValueError(f"{name} {cell} signal summary or input mismatch")
        if cell in _FAR:
            refs[cell] = rows
    return refs


def inputs(root: Path, report, audit):
    """Replay the entire seed-82 validation stream and pair both arms before slicing."""
    folder = root / "signal"
    selected = signal_inputs(audit, lambda: None, cases=data.cases)
    groups = cg_k_signal._select(selected, lambda: None)
    if tuple(groups) != CELLS or any(len(group) != COUNT for group in groups.values()):
        raise ValueError("incomplete shared signal groups")
    histories = {cell: list(map(_history, group)) for cell, group in groups.items()}
    hashes = {
        cell: sha256(b"".join(map(fingerprint, group))).hexdigest()
        for cell, group in groups.items()
    }
    refs = {
        name: _rows(
            folder / name / "signal.jsonl", name, report["signals"][name], histories, hashes
        )
        for name in ARMS
    }
    models = {name: _model(folder / name, name, report, audit) for name in ARMS}
    return models, {cell: groups[cell] for cell in _FAR}, refs
