"""Read-only custody for the stopped CG-K v2 screen. No CUDA resume or RNG restore."""

import hashlib
import io
import json
from pathlib import Path

import torch

from data import cg_k_v2 as data
from data.manifests import fingerprint
from slrn import at_shift, checkpoint
from slrn import cg_k_v2_run as job
from slrn.cg_k_stage import signal_inputs
from slrn.cg_k_v2 import CGModel
from slrn.cg_k_v2_train import _state_hash
from slrn.train import digest, prepare
from slrn.training import checkpoint_paths

from . import cg_k_signal as signal
from .cg_k_v2_signal import decide

SOURCE = "2151c41cdb1268b43d870d0a9031a2b2fc23dcfa"
REPORT = "2ec62f0f040d3d26e269394be7b0526e814280a58a4f318d5c9dade09a30c051"


def evidence(root: Path):
    folder = root / "signal"
    if folder.is_symlink() or (root / "final").exists():
        raise ValueError("expected the original stopped screen")
    raw = (folder / "report.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != REPORT:
        raise ValueError("wrong v2 signal report")
    r = json.loads(raw)
    attempt = r["attempt"]
    if (
        attempt["stage"] != "signal"
        or r["passed"] is not False
        or r["decision"] != decide(r["signals"])
        or r["decision"]["stop"] is not True
    ):
        raise ValueError("missing v2 signal stop")
    job.validate(folder, r, attempt)
    records = job.prior(root, "signal", attempt["prior_sha256"])
    env = at_shift.environment()
    if any(r["environment"][k] != v for k, v in env.items()):
        raise ValueError("use the original v2 CPU host and environment")
    if any(
        x["commit"] != SOURCE or x["environment"] != r["environment"]
        for x in [r, *records.values()]
    ):
        raise ValueError("inconsistent v2 source or environment")
    audit = json.loads((root / "preflight" / "audit.json").read_bytes())
    if digest(audit) != job.AUDIT:
        raise ValueError("v2 audit mismatch")
    return r, audit


def _load(model, raw, record):
    # The bytes checked here are the bytes deserialized. Ignore saved CUDA RNG on CPU.
    if hashlib.sha256(raw).hexdigest() != record["checkpoint_sha256"]:
        raise ValueError("checkpoint changed")
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    state = checkpoint.ResumeState("A-K", 62, 245)
    if (
        saved["version"] != "v0.11"
        or checkpoint.ResumeState(**saved["state"]) != state
        or (saved["cursor"], saved["positions"]) != (state.cursor, state.positions)
        or saved["identity"] != checkpoint._identity(model, state)
    ):
        raise ValueError("wrong checkpoint identity or progress")
    checkpoint._check_progress(state, saved["optimizer"], saved["scheduler"])
    checkpoint._check_read_gains(saved, model)
    model.load_state_dict(saved["model"], strict=True)
    if _state_hash(model) != record["state_sha256"]:
        raise ValueError("restored tensor hash mismatch")
    return saved["optimizer"]


def models(folder, report, audit):
    """Match all four initial states before any scoring or reading training tensors."""
    initial, trained, records, optimizers = {}, {}, {}, {}
    for arm in job.MEMORY:
        _, meta = checkpoint_paths(folder / arm, 245)
        record = json.loads(meta.read_bytes())
        if (
            record["variant"] != "cg-k-v2/" + arm
            or record["binding"]["attempt_sha256"] != digest(report["attempt"])
            or record["training_hashes"] != audit["train_sha256"]
            or record["train_data_hash"] != audit["train_sha256"]["245"]
            or record["ordered_train_ids_sha256"] != audit["ordered_ids_sha256"]["train"]
            or any(record[k] != v for k, v in report["fits"][arm].items())
        ):
            raise ValueError(f"{arm} metadata mismatch")
        prepare(61, "cpu")
        model = CGModel(arm).eval()
        if _state_hash(model) != record["initial_state_sha256"]:
            raise ValueError(f"{arm} initial tensor hash mismatch")
        initial[arm] = model
        records[arm] = record
    for arm in job.MEMORY:
        weights, _ = checkpoint_paths(folder / arm, 245)
        trained[arm] = CGModel(arm).eval()
        optimizers[arm] = _load(trained[arm], weights.read_bytes(), records[arm])
    return initial, trained, records, optimizers


def _original(row, arm, case):
    s = case.sample
    q = s.queries[0]
    other = signal._addresses(s)[1] if q.load_at_query > 1 else None
    if (
        row["name"] != arm
        or row["case_id"] != case.case_id
        or (row["split"], row["n"]) != (s.split, s.n_writes)
        or (row["query"], row["target_write"], row["wrong_key_write"])
        != (q.position, q.write_position, other)
        or row["target"] != int(s.targets[q.position])
        or row["unity"]["correct"] != (row["unity"]["prediction"] == row["target"])
    ):
        raise ValueError("unmatched signal history or target")
    return row["unity"]


def inputs(folder, report, audit):
    groups = signal._select(signal_inputs(audit, lambda: None, cases=data.cases), lambda: None)
    scores = {}
    for arm in job.MEMORY:
        scores[arm] = {}
        with (folder / arm / "signal.jsonl").open("rb") as f:
            for cell, cases in groups.items():
                pairs = []
                for case in cases:
                    row = json.loads(next(f))
                    native = _original(row, arm, case)
                    scores[arm][case.case_id] = native
                    pairs.append((native, row["amplified"]))
                summary = signal._summary(pairs)
                summary["input_sha256"] = hashlib.sha256(
                    b"".join(map(fingerprint, cases))
                ).hexdigest()
                if summary != report["signals"][arm]["cells"][cell]:
                    raise ValueError("v2 signal summary mismatch")
            if f.read(1):
                raise ValueError("extra v2 signal rows")
    return groups, scores
