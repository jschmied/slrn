"""Read-only native D0 and M0 references from the 21/22 gain-screen root."""

import json
from io import BytesIO
from pathlib import Path

import torch

from slrn import checkpoint, gain
from slrn.cg_k_train import _state_hash
from slrn.model import ToyModel
from slrn.shared_train import _backbone
from slrn.train import digest, file_hash
from slrn.training import checkpoint_paths

from . import d0_inputs as source
from .functional_archive import _STATE, _progress

ARMS = ("D0", "M0")


def _restore(model, path, pin):
    # Authenticate the exact bytes passed to the restricted loader. Never
    # restore optimizer, scheduler or RNG state into the running process.
    raw = source._verified_bytes(path, pin)
    saved = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    name = model.variant
    if (
        saved["version"] != "v0.11"
        or saved["identity"] != ("A-K", name, "P1")
        or checkpoint.ResumeState(**saved["state"]) != _STATE
        or (saved["cursor"], saved["positions"]) != (_STATE.cursor, _STATE.positions)
        or "derivation_sha256" in saved
        or ("read_gain_record_sha256" in saved) != (name == "D0")
    ):
        raise ValueError(f"{name} invalid checkpoint identity, gain record or progress")
    _progress(saved, model)
    checkpoint._check_read_gains(saved, model)
    weights = saved["model"]
    if any(w.dtype != torch.float32 or not w.isfinite().all() for w in weights.values()):
        raise ValueError(f"{name} invalid FP32 weight")
    model.load_state_dict(weights, strict=True)


def _inspect(root, check, live=None):
    check()
    evidence = source.verify_receipts()
    source._verify_root(root, evidence)
    arms, models, cases = {}, {}, {}
    summary = {
        "revision": source.REVISION,
        "environment": evidence["environment"],
        "receipt_sha256": evidence["receipt_sha256"],
        "train_sha256": evidence["audit"]["train_sha256"]["977"],
        "arms": arms,
    }
    for name in ARMS:
        check()
        row = evidence["runs"][name]
        folder = root / source._run_id(name)
        output = folder / "0977-screening"
        weights, metadata = checkpoint_paths(folder, 977)
        paired = output / "paired.jsonl"
        report = json.loads(source._verified_bytes(output / "report.json", row["report_sha256"]))
        source._verify_report(name, report, row, evidence["audit"])
        batch = report["eval_batch_size"]
        source._check(f"{name} batch", batch, summary.setdefault("eval_batch_size", batch))
        source._check(f"{name} positions", report["train_positions"], _STATE.positions)
        source._check(f"{name} queries", report["train_queries"], 45923)
        source._check(f"{name} training queries", report["training"]["train_queries"], 45923)
        source._verify_json(
            metadata, dict(report["training"], checkpoint_sha256=row["checkpoint_sha256"])
        )

        # Reconstruct the original seed and calibrated buffers independently
        # of the live tensors, including on an exit check after device transfer.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.default_generator.manual_seed(21)
            model = ToyModel(name).float().eval().requires_grad_(False)
        gain.install(model, report)
        backbone = _backbone(model)
        source._check(f"{name} backbone", backbone, summary.setdefault("backbone_sha256", backbone))
        initial = _state_hash(model)
        check()
        if live is None:
            cases[name] = source._cases(paired, row["paired_sha256"])
            check()
            _restore(model, weights, row["checkpoint_sha256"])
        else:
            source._check(f"{paired} SHA-256", file_hash(paired), row["paired_sha256"])
            check()
            source._check(f"{weights} SHA-256", file_hash(weights), row["checkpoint_sha256"])
            model = live[name]
        if (
            type(model) is not ToyModel
            or (model.task, model.variant, model.permutation) != ("A-K", name, "P1")
            or any(m.training for m in model.modules())
            or any(p.requires_grad or p.dtype != torch.float32 for p in model.parameters())
            or any(block.memory.variant != name for block in model.blocks)
            or hasattr(model, "read_gain_record_sha256") != (name == "D0")
        ):
            raise ValueError(f"{name} expected frozen native model")
        gain.check(model, report)
        models[name] = model
        arms[name] = {
            "variant": name,
            "run_id": report["run_id"],
            "gain_bits": report["gain_bits"],
            "read_gain_record_sha256": getattr(model, "read_gain_record_sha256", None),
            "initial_state_sha256": initial,
            "state_sha256": _state_hash(model),
            **{
                k: row[k]
                for k in ("config_hash", "report_sha256", "paired_sha256", "checkpoint_sha256")
            },
        }
    if live is None:
        source._match("M0", cases["D0"], cases["M0"])
    check()
    return summary, models


def load(root: Path, check) -> tuple[dict, dict[str, ToyModel]]:
    """Return original gained D0 and ungained M0, frozen on CPU."""
    summary, models = _inspect(root, check)
    recheck(root, summary, models, check)
    return summary, models


def recheck(root: Path, summary, models, check):
    """Rebind live states and raw files to the receipt without decoding checkpoints again."""
    if set(models) != set(ARMS):
        raise ValueError("expected exactly D0 and M0")
    current, _ = _inspect(root, check, models)
    source._check("archive or model state", digest(current), digest(summary))
