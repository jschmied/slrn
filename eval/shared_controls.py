"""Read-only v2 attention checkpoint custody and fresh seed-82 control gates."""

import json
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from slrn import cg_k_v2_run as v2

_REPORTS = {
    "preflight": "55dbe1c9b9220d7a6b7b4ced138f3b6b35cb62e49c3e340617aa802be9c8d27b",
    "controls": "12607b3974ca1cb89d0c124db4d854951c068a6753b33025e2214c7d49b02d7f",
    "signal": "2ec62f0f040d3d26e269394be7b0526e814280a58a4f318d5c9dade09a30c051",
}
_MILESTONES = (245, 971, 1220)
_DEVICE = "cuda"
_COUNT = 1000


def _environment():
    import torch

    from slrn import at_shift

    if torch.cuda.device_count() != 1:
        raise ValueError("expected one visible v2 device")
    return dict(
        at_shift.environment(), cuda=torch.version.cuda, device=torch.cuda.get_device_name()
    )


def _chain(root, check):
    """Authenticate all three inventories, including the deliberate signal stop."""
    from slrn.train import digest

    from .cg_k_v2_signal import decide
    from .cg_path_inputs import SOURCE

    check()
    if root.is_symlink() or (root / "final").exists() or (root / "final").is_symlink():
        raise ValueError("expected the original stopped v2 archive")
    env = _environment()
    reports = {}
    prior = None
    for stage, pin in _REPORTS.items():
        check()
        folder = root / stage
        report = folder / "report.json"
        if folder.is_symlink() or report.is_symlink() or not report.is_file():
            raise ValueError(f"invalid v2 {stage} path")
        raw = report.read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError(f"wrong v2 {stage} report")
        r = json.loads(raw)
        attempt = r["attempt"]
        if (
            attempt["stage"] != stage
            or attempt["prior_sha256"] != prior
            or r["passed"] is not (stage != "signal")
            or r["commit"] != SOURCE
            or r["environment"] != env
        ):
            raise ValueError("v2 chain, source or environment mismatch")
        v2.validate(folder, r, attempt)
        # The dispatcher excludes its worker candidate from the inventory
        # and adds only elapsed_s when promoting that file to report.json.
        candidate = {k: v for k, v in r.items() if k != "elapsed_s"}
        if (folder / "candidate.json").read_bytes() != (
            json.dumps(candidate, indent=2) + "\n"
        ).encode():
            raise ValueError("v2 candidate mismatch")
        reports[stage] = r
        prior = pin
    signal = reports["signal"]
    if signal["decision"] != decide(signal["signals"]) or signal["decision"]["stop"] is not True:
        raise ValueError("missing v2 weak-signal stop")
    audit = json.loads((root / "preflight" / "audit.json").read_bytes())
    if digest(audit) != v2.AUDIT:
        raise ValueError("v2 audit mismatch")
    check()
    return reports["controls"], audit


def _load(model, payload, state, record):
    """Decode only authenticated bytes. Never restore optimizer or RNG state."""
    import torch

    from slrn import checkpoint
    from slrn.cg_k_train import _state_hash

    saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if (
        saved["version"] != "v0.11"
        or checkpoint.ResumeState(**saved["state"]) != state
        or (saved["cursor"], saved["positions"]) != (state.cursor, state.positions)
        or saved["identity"] != checkpoint._identity(model, state)
    ):
        raise ValueError("v2 checkpoint identity or progress mismatch")
    checkpoint._check_progress(state, saved["optimizer"], saved["scheduler"])
    checkpoint._check_read_gains(saved, model)
    weights = saved["model"]
    if any(w.dtype != torch.float32 or not w.isfinite().all() for w in weights.values()):
        raise ValueError("expected finite FP32 control weights")
    model.load_state_dict(weights, strict=True)
    if _state_hash(model) != record["state_sha256"]:
        raise ValueError("v2 control tensor hash mismatch")


def _arm(root, name, report, audit, check):
    import torch

    from slrn.cg_k_train import _json, _read_checkpoint, _state_hash
    from slrn.cg_k_v2 import NAMESPACE, CGModel
    from slrn.checkpoint import ResumeState
    from slrn.train import digest
    from slrn.training import checkpoint_paths

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(61)
        model = CGModel(name, check=check).eval().requires_grad_(False)
    hashes = audit["train_sha256"]
    binding = {
        "namespace": NAMESPACE,
        "commit": report["commit"],
        "audit_sha256": v2.AUDIT,
        "train_sha256": hashes,
        "ordered_ids_sha256": audit["ordered_ids_sha256"],
        "attempt_sha256": digest(report["attempt"]),
    }
    identity = {
        "name": name,
        "variant": f"{NAMESPACE}/{name}",
        "task": "A-K",
        "permutation": "P1",
        "seed": 61,
        "data_seed": 62,
        "device": "cuda:0",
        "binding": binding,
        "initial_state_sha256": _state_hash(model),
        "parameters_trainable": sum(p.numel() for p in model.parameters()),
        "ordered_train_ids_sha256": audit["ordered_ids_sha256"]["train"],
        "training_hashes": hashes,
    }
    folder = root / "controls" / name
    prefixes = {int(k): v for k, v in hashes.items()}
    milestones = {}
    previous, steps, parent = 0, [], None
    for target in _MILESTONES:
        check()
        state = ResumeState("A-K", 62, target)
        weights, meta = checkpoint_paths(folder, target)
        record, payload = _read_checkpoint(folder, identity, state, prefixes, 1220, check)
        expected = dict(
            identity, start=previous, target=target, reserved_positions=(target - previous) * 4096
        )
        files = report["files"]
        # Bind the actual buffers used below back to the pinned inventory,
        # even if a file changed after the initial walk.
        if (
            sha256(_json(record)).hexdigest() != files[f"{name}/{meta.name}"]
            or record["checkpoint_sha256"] != files[f"{name}/{weights.name}"]
            or record["started_sha256"] != sha256(_json(expected)).hexdigest()
            or record.get("parent_checkpoint_sha256") != parent
            or len(record["steps"]) != target
            or record["steps"][:previous] != steps
            or record["train_sequences"] != state.cursor
        ):
            raise ValueError("v2 checkpoint inventory, reservation or parent mismatch")
        _load(model, payload, state, record)
        previous, steps, parent = target, record["steps"], record["checkpoint_sha256"]
        milestones[str(target)] = {
            "checkpoint_sha256": parent,
            "state_sha256": record["state_sha256"],
        }
    if any(record[k] != v for k, v in report["fits"][name].items()):
        raise ValueError("v2 control fit mismatch")
    return model, milestones


def _check_audit(audit, original):
    from slrn.shared_model import NAMESPACE

    from .frozen import recipes

    expected = {
        "validation" if r["phase"] == "validation" else r["name"]: r
        for r in recipes("A-K", 82, _COUNT)
    }
    if (
        audit["namespace"] != NAMESPACE
        or audit["data_seed"] != 82
        or audit["prior_receipt_sha256"]["62"] != v2.AUDIT
        or {k: v["recipe"] for k, v in audit["manifests"].items()} != expected
    ):
        raise ValueError("wrong shared evaluation audit")
    if (
        audit["train_sha256"] != original["train_sha256"]
        or audit["ordered_ids_sha256"]["train"] != original["ordered_ids_sha256"]["train"]
    ):
        raise ValueError("shared training stream differs from v2")


def _verified(root, check, audit=None):
    report, original = _chain(root, check)
    if audit is not None:
        _check_audit(audit, original)
    models, milestones = {}, {}
    for name in v2.CONTROLS:
        models[name], milestones[name] = _arm(root, name, report, original, check)
    summary = {
        "commit": report["commit"],
        "environment": report["environment"],
        "reports": dict(_REPORTS),
        "audit_sha256": v2.AUDIT,
        "train_sha256": original["train_sha256"],
        "ordered_train_ids_sha256": original["ordered_ids_sha256"]["train"],
        "milestones": milestones,
    }
    return summary, models


def verify_archive(root, check):
    """Verify all control milestones on CPU and return only JSON commitments."""
    root = Path(root)
    summary, _ = _verified(root, check)
    _chain(root, check)
    return summary


def rescore(root, folder, audit, check):
    """Keep archived model identities. Lock both fresh validations before screening."""
    from data.shared_retrieval import cases
    from slrn.cg_k_stage import check_streams
    from slrn.cg_k_train import _state_hash
    from slrn.cg_k_v2 import NAMESPACE

    from .cg_k_controls import _run

    root, folder = Path(root), Path(folder)
    if not isinstance(audit, dict):
        raise TypeError("expected a shared audit dictionary")
    if folder.resolve().is_relative_to(root.resolve()):
        raise ValueError("control outputs must be outside the v2 archive")
    summary, models = _verified(root, check, audit)
    try:
        for model in models.values():
            model.to(_DEVICE)
        result = _run(
            models, folder, check, partial(cases, check=check), _COUNT, namespace=NAMESPACE, seed=82
        )
        check_streams(result, audit)
        for name, model in models.items():
            if _state_hash(model) != summary["milestones"][name]["1220"]["state_sha256"]:
                raise ValueError("frozen control changed during scoring")
        return dict(result, archive=summary)
    finally:
        _chain(root, check)
