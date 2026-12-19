"""Read-only custody of the completed 21/22 fits.

Pass the original gain-screen root with gain-{audit,summary}.json and
<arm>_ak-read-gain-v1_init21_data22/{checkpoint-0977.{pt,json},0977-screening/}.
Published pins come from the repository, never from that root.
"""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch

from data.synthetic import _events
from slrn import checkpoint, gain
from slrn.cg_k_preflight import _compare
from slrn.cg_k_train import _state_hash
from slrn.config import resolve_config
from slrn.functional_model import NAMESPACE, FunctionalModel
from slrn.model import ToyModel
from slrn.shared_train import _backbone
from slrn.train import digest, file_hash
from slrn.training import checkpoint_paths

from . import d0_inputs as source

ARMS = ("T0", "T1", "M0")
_STATE = checkpoint.ResumeState("A-K", 22, 977)


def _report(name, path, evidence):
    row, audit = evidence["runs"][name], evidence["audit"]
    options = source._options(name, audit)
    cfg = resolve_config("A-K", name, "P1", 21, "screening") | options
    env = evidence["environment"]
    config_hash = digest([cfg, env, evidence["original_code"]])
    source._check(f"{name} config_hash", config_hash, row["config_hash"])
    report = json.loads(source._verified_bytes(path, row["report_sha256"]))
    expected = dict(
        **options,
        **env,
        run_id=source._run_id(name),
        status="complete",
        revision=source.REVISION,
        git_commit=source.REVISION,
        dirty=False,
        task="A-K",
        variant=name,
        permutation="P1",
        seed=21,
        optimizer_updates=977,
        evaluation_phase="screening",
        eval_count=1000,
        load_policy="full_load",
        train_data_hash=audit["train_sha256"]["977"],
        dataset_manifest=digest(audit["manifests"]),
        config_hash=config_hash,
        checkpoint_sha256=row["checkpoint_sha256"],
        paired_sha256=row["paired_sha256"],
        train_queries=45923,
        train_positions=_STATE.positions,
    )
    for key, value in expected.items():
        source._check(f"{name} report {key}", report[key], value)
    source._check(f"{name} raw config", digest(report["config"]), digest(cfg))
    if row["gain_bits"] or report["read_gains"] is not None or report["gain_static_bytes"]:
        raise ValueError(f"{name} unexpected gain")
    training = report["training"]
    for key, value in {
        "task": "A-K",
        "seed": 22,
        "updates": 977,
        "train_sequences": _STATE.cursor,
        "positions": _STATE.positions,
        "train_queries": 45923,
        "config_hash": config_hash,
        "train_data_hash": expected["train_data_hash"],
    }.items():
        source._check(f"{name} training {key}", training[key], value)
    ev = report["evaluation"]
    source._check(f"{name} manifests", digest(ev["manifests"]), expected["dataset_manifest"])
    source._check(f"{name} paired file", ev["paired_file"], "paired.jsonl")
    if type(report["eval_batch_size"]) is not int or report["eval_batch_size"] < 1:
        raise ValueError(f"{name} invalid batch size")
    # T0 had no intervention. T1 replayed intact local attention without memory.
    if name == "M0":
        source._verify_report(name, report, row, audit)
    elif (
        ev["leakage_ok"] is not True
        or ev["memory_off"]
        or len(ev["leakage_checks"]) != (3 if name == "T1" else 0)
        or any(c["max_abs"] != 0 or c["memory_off"] for c in ev["leakage_checks"])
        or ev["gain_diagnostics"]
        != {"read_local_rms": [], "nonquery_reads_zero": None, "target_only": None}
    ):
        raise ValueError(f"{name} unexpected attention diagnostics")
    return report


def _cases(name, path, pin, check):
    if name == "M0":
        return source._cases(path, pin)
    # Attention rows have no target-only loss. Match their ordered questions
    # to the fully validated M0 rows after authenticating the whole stream.
    cases, checksum = {}, sha256()
    with path.open("rb") as stream:
        for i, line in enumerate(stream):
            if i % 1024 == 0:
                check()
            checksum.update(line)
            row = json.loads(line)
            if (row["name"], row["split"], row["n"]) == ("A1", "far", 16):
                case = row["case_id"]
                if case in cases:
                    raise ValueError(f"{name} duplicate A1 case")
                cases[case] = row
    source._check(f"{path} SHA-256", checksum.hexdigest(), pin)
    source._check(f"{name} A1 count", len(cases), 1000)
    return cases


def _progress(saved, model):
    opt, schedule = saved["optimizer"], saved["scheduler"]
    checkpoint._check_progress(_STATE, opt, schedule)
    params = list(model.parameters())
    group = {
        "params": list(range(len(params))),
        "initial_lr": 3e-4,
        "lr": 3e-4,
        "weight_decay": 0.1,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "amsgrad": False,
        "maximize": False,
        "foreach": False,
        "capturable": False,
        "differentiable": False,
        "fused": None,
        "decoupled_weight_decay": True,
    }
    if opt["param_groups"] != [group] or set(opt["state"]) != set(group["params"]):
        raise ValueError("invalid AdamW group or parameter order")
    if (
        schedule["base_lrs"] != [3e-4]
        or schedule["_last_lr"] != [3e-4]
        or schedule["_step_count"] != 978
        or schedule["lr_lambdas"] != [None]
    ):
        raise ValueError("invalid scheduler metadata")
    for i, p in enumerate(params):
        slot = opt["state"][i]
        step = slot["step"]
        if set(slot) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("unexpected AdamW state")
        if step.ndim or step.dtype != torch.float32 or step.item() != 977:
            raise ValueError("invalid AdamW step")
        for key in ("exp_avg", "exp_avg_sq"):
            x = slot[key]
            if (
                x.shape != p.shape
                or x.dtype != torch.float32
                or not x.isfinite().all()
                or (key == "exp_avg_sq" and (x < 0).any())
            ):
                raise ValueError(f"invalid AdamW {key}")


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def _parity(native, adapter):
    # Two writes make even the dense parallel prefix exact. Cross the local
    # window, then reuse both caches for a second query.
    sample = _events(132, {0: (1, 0), 2: (17, 255)}, {128: 0, 131: 2}, "fixture")
    for off in (False, True):
        left = right = None
        for span in (slice(130), slice(130, None)):
            fields = {k: v[None, span] for k, v in sample.public().items()}
            original = native(**fields, cache=left, memory_off=off)
            adapted = adapter(**fields, cache=right, memory_off=off)
            if not original[0].isfinite().all():
                raise ValueError("nonfinite native logits")
            _compare(adapted, original, tolerance=0)
            left, right = original[1], adapted[1]
            if any(c.memory_off is not off for c in right):
                raise ValueError("cache memory_off mismatch")


def _restore(name, payload, check):
    saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if (
        saved["version"] != "v0.11"
        or saved["identity"] != ("A-K", name, "P1")
        or checkpoint.ResumeState(**saved["state"]) != _STATE
        or (saved["cursor"], saved["positions"]) != (_STATE.cursor, _STATE.positions)
        or "derivation_sha256" in saved
        or "read_gain_record_sha256" in saved
    ):
        raise ValueError(f"{name} invalid native identity or progress")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(21)
        native = ToyModel(name).eval().requires_grad_(False)
        torch.default_generator.manual_seed(21)
        adapter = FunctionalModel(name, check=check).eval().requires_grad_(False)
    if (adapter.name, adapter.variant, adapter.task, adapter.permutation) != (
        name,
        f"{NAMESPACE}/{name}",
        "A-K",
        "P1",
    ):
        raise ValueError("invalid functional adapter identity")
    initial = _state_hash(native)
    source._check(f"{name} initialization", _state_hash(adapter), initial)
    backbone = _backbone(native)
    _progress(saved, native)
    weights = saved["model"]
    if any(w.dtype != torch.float32 or not w.isfinite().all() for w in weights.values()):
        raise ValueError(f"{name} invalid FP32 weight")
    options = gain.settings(name, init_seed=21, data_seed=22)
    for model in (native, adapter):
        checkpoint._check_read_gains(saved, model)
        model.load_state_dict(weights, strict=True)
        gain.check(model, options)
    trained = _state_hash(native)
    _parity(native, adapter)
    source._check(f"{name} trained state", _state_hash(adapter), trained)
    return (
        adapter,
        backbone,
        {
            "variant": name,
            "adapter_variant": adapter.variant,
            "initial_state_sha256": initial,
            "state_sha256": trained,
            "native_parity": True,
        },
    )


def load(root: Path, check) -> tuple[dict, dict[str, FunctionalModel]]:
    """Authenticate and load frozen CPU adapters. Never restore optimizer or RNG state."""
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
        path, paired = output / "report.json", output / "paired.jsonl"
        weights, metadata = checkpoint_paths(folder, 977)
        report = _report(name, path, evidence)
        size = report["eval_batch_size"]
        source._check(f"{name} batch", size, summary.setdefault("eval_batch_size", size))
        record = dict(report["training"], checkpoint_sha256=row["checkpoint_sha256"])
        source._verify_json(metadata, record)
        cases[name] = _cases(name, paired, row["paired_sha256"], check)
        check()
        payload = source._verified_bytes(weights, row["checkpoint_sha256"])
        models[name], backbone, arm = _restore(name, payload, check)
        source._check(f"{name} backbone", backbone, summary.setdefault("backbone_sha256", backbone))
        arm["run_id"] = report["run_id"]
        arms[name] = arm | {
            k: row[k]
            for k in ("config_hash", "report_sha256", "paired_sha256", "checkpoint_sha256")
        }
    for name in ("T0", "T1"):
        source._match(name, cases["M0"], cases[name])
    recheck(root, summary, models, check)
    return summary, models


def recheck(root, summary, models, check):
    """Repeat custody checks without deserializing a second set of models."""
    check()
    evidence = source.verify_receipts()
    source._verify_root(root, evidence)
    for name in ARMS:
        check()
        folder = root / source._run_id(name)
        output = folder / "0977-screening"
        arm = summary["arms"][name]
        weights, metadata = checkpoint_paths(folder, 977)
        report = _report(name, output / "report.json", evidence)
        source._verify_json(
            metadata, dict(report["training"], checkpoint_sha256=arm["checkpoint_sha256"])
        )
        source._check(f"{name} checkpoint SHA-256", file_hash(weights), arm["checkpoint_sha256"])
        check()
        source._check(
            f"{name} paired.jsonl SHA-256", file_hash(output / "paired.jsonl"), arm["paired_sha256"]
        )
        source._check(f"{name} exit state", _state_hash(models[name]), arm["state_sha256"])


def verify(root: Path, check) -> dict:
    return load(root, check)[0]
