"""One reproducible G2a run. Use python -m slrn.screening for the full matrix."""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.manifests import iter_cases
from data.synthetic import OFFSETS
from eval import frozen
from eval.screen import evaluate
from eval.state_memory import cache_bytes

from . import budget, filters
from .config import resolve_config
from .model import ToyModel
from .training import checkpoint_paths, train

BUDGETS = {
    "smoke": budget.SMOKE_UPDATES,
    "screening": budget.SCREENING_UPDATES,
    "escalation": budget.ESCALATION_UPDATES,
}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def revision():
    root = Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    try:
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        return None, None


def run_id(task, variant, permutation, seed):
    label = f"{variant}-{permutation}" if variant == "D1-L" else variant
    return f"{label}_{task.replace('-', '')}_s{seed}_v011"


def prepare(seed, device):
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


@torch.inference_mode()
def model_fields(model, cfg):
    """Measure live cache bytes for one length-512 sequence, excluding allocator overhead."""
    v = model.variant
    mem = cfg["memory"]
    n_params = sum(p.numel() for p in model.parameters())
    device = next(model.parameters()).device
    case = next(
        iter_cases(model.task, seed=cfg.get("data_seed", cfg["seed"]), phase="validation", count=1)
    )
    inputs = {k: x[None].to(device) for k, x in case.sample.public().items()}
    _, cache = model(**inputs)
    state_blocks, attention_blocks = cache_bytes(cache, 1)
    states = sum(state_blocks)
    kv = sum(c.kv.keys.nbytes + c.kv.values.nbytes for c in cache)
    expected = 0 if v.startswith("T") else len(model.blocks) * 1024
    if expected != states:
        raise ValueError("unexpected recurrent state size")
    phase = v.startswith("D1")
    write = (
        None
        if v.startswith("T")
        else ("outer_product" if v.startswith("M") else mem["vector_write"])
    )
    fields = {
        "feature_interface": "direct_shared_key_value",
        "parameters_total": n_params,
        "parameters_active": n_params - (model.offset.weight.numel() if model.task == "A-K" else 0),
        "static_buffer_bytes": sum(x.nbytes for x in model.buffers()),
        "state_bytes_per_block": state_blocks,
        "kv_and_position_bytes_per_block": attention_blocks,
        "cache_bytes_per_sequence": states + sum(attention_blocks),
        "state_bytes_expected": expected,
        "state_bytes_measured": states,
        "kv_bytes": kv,
        "decay": mem["decay"],
        "write_formula": write,
        "read_formula": mem["readout"],
        "phase_alignment": v == "D1-relative",
        "lag_decoder": mem["lag_decoder"],
        "phase_permutation_factor": model.permutation if phase else None,
        "phase_permutation_indices": filters.PERMUTATIONS[model.permutation] if phase else None,
        "frequency_permutation_seed": mem["frequency_permutation_seed"] if phase else None,
        "public_offsets": OFFSETS if model.task == "A-T" else None,
    }
    if v.endswith("-L"):
        gram, penalty = filters.ridge_system(filters.basis(v, model.permutation))
        fields.update(
            lag_ridge_lambda=float(penalty),
            lag_condition_number=float(np.linalg.cond(gram + penalty * np.eye(len(gram)))),
        )
    if v == "L16-L":
        fields.update(legendre_order=16, legendre_window=512, legendre_payload_channels=16)
    return fields


def completed(path, identity, records):
    """Only reuse a complete result for this exact run with intact paired evidence."""
    report = checkpoint_report(path, identity, records)
    if not report:
        return None
    evaluation = report["evaluation"]
    paired = path.parent / evaluation["paired_file"]
    if not paired.is_file() or file_hash(paired) != report["paired_sha256"]:
        return None
    return report


def checkpoint_report(path, identity, records):
    """Check identity and weights. The caller must also verify paired rows and checksum."""
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    if any(report.get(k) != v for k, v in identity.items()) or report["status"] != "complete":
        raise ValueError(f"incompatible report at {path}")
    evaluation = report["evaluation"]
    frozen.verify(records, evaluation["manifests"])
    weights, metadata = checkpoint_paths(path.parent.parent, identity["optimizer_updates"])
    if not weights.is_file() or not metadata.is_file():
        return None
    record = json.loads(metadata.read_text())
    if (
        record != dict(report["training"], checkpoint_sha256=report["checkpoint_sha256"])
        or file_hash(weights) != report["checkpoint_sha256"]
    ):
        raise ValueError(f"checkpoint mismatch at {path}")
    return report


def run(
    root,
    task,
    variant,
    permutation="P1",
    *,
    seed=11,
    updates=budget.SCREENING_UPDATES,
    device="cuda",
    count=1000,
    batch_size=32,
    validation_only=False,
    gain_audit=None,
    unscaled=False,
):
    if count < 1 or batch_size < 1:
        raise ValueError("evaluation count and batch size must be positive")
    from . import single_write

    amended = isinstance(gain_audit, single_write.Streams)
    cfg = (
        gain_audit.config(task, variant, permutation, seed)
        if amended
        else resolve_config(task, variant, permutation, seed, "screening")
    )
    label = run_id(task, variant, permutation, seed)
    options = {}
    data_seed = seed
    if gain_audit is not None:
        from data.gain_audit import AuditedStreams

        from . import gain

        if not isinstance(gain_audit, AuditedStreams):
            raise ValueError("expected a live A-K stream audit")
        gain_audit = gain_audit.receipt()
        if str(updates) not in gain_audit["train_sha256"]:
            raise ValueError("missing audited training prefix")

        if (task, count, permutation) != ("A-K", gain.COUNT, "P1"):
            raise ValueError("unexpected A-K gain screen configuration")
        data_seed = gain_audit["data_seed"]
        protocol = single_write if amended else gain
        options = protocol.settings(variant, unscaled=unscaled, init_seed=seed, data_seed=data_seed)
        if gain_audit["calibration_input_sha256"] != gain.load_record()["input_sha256"]:
            raise ValueError("calibration history digest mismatch")
        options["audit_sha256"] = digest(gain_audit)
        cfg.update(options)
        arm = "D0-unit" if unscaled else variant
        label = f"{arm}_{protocol.VERSION}_init{seed}_data{data_seed}"
    elif unscaled:
        raise ValueError("the unscaled comparison requires the gain screen audit")
    directory = Path(root) / label
    validation_only = validation_only or updates == budget.SMOKE_UPDATES
    phase = "validation" if validation_only else "screening"
    output = directory / f"{updates:04d}-{phase}"
    output.mkdir(parents=True, exist_ok=True)
    if gain_audit is None:
        records = frozen.expected(task, seed, count, validation_only)
    else:
        records = gain_audit["manifests"]
        if validation_only:
            records = {"validation": records["validation"]}
    commit, dirty = revision()
    # The target update is excluded. Smoke, screening and escalation share a training prefix.
    env = {
        "device": device,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "precision": "fp32",
    }
    source = Path(__file__).resolve().parents[1]
    code = {
        str(p.relative_to(source)): file_hash(p)
        for package in ("slrn", "data", "eval")
        for p in (source / package).glob("*.py")
    }
    config_hash = digest([cfg, env, code])
    identity = dict(
        run_id=label,
        task=task,
        variant=variant,
        permutation=permutation,
        seed=seed,
        optimizer_updates=updates,
        eval_count=count,
        eval_batch_size=batch_size,
        config_hash=config_hash,
        dataset_manifest=digest(records),
        evaluation_phase=phase,
        **options,
        **env,
    )
    path = output / "report.json"
    previous = completed(path, identity, records)
    if previous:
        return path
    prepare(seed, device)
    model = ToyModel(variant, task, permutation).to(device)
    if options:
        gain.install(model, options)
    print(f"{label} through update {updates} ({phase})", flush=True)
    stats = train(model, directory, seed=data_seed, updates=updates, config_hash=config_hash)
    if options:
        gain.check(model, options)
        if stats["train_data_hash"] != gain_audit["train_sha256"][str(updates)]:
            raise ValueError("training history digest mismatch")
    model.eval()
    fields = model_fields(model, cfg)
    start = perf_counter()
    evaluation = evaluate(
        model,
        output,
        seed=data_seed,
        count=count,
        smoke=validation_only,
        batch_size=batch_size,
        gain_diagnostics=bool(options),
    )
    eval_seconds = perf_counter() - start
    frozen.verify(records, evaluation["manifests"])
    if evaluation["leakage_ok"] is False:
        raise ValueError(f"intervention leakage in {label}")
    paired = output / evaluation["paired_file"]
    manifests = evaluation["manifests"]
    _, checkpoint = checkpoint_paths(directory, updates)
    report = dict(
        **identity,
        **fields,
        stage="A",
        status="complete",
        config=cfg,
        revision=commit,
        git_commit=commit,
        dirty=dirty,
        precision_status="not_reached",
        decision="pending",
        checkpoint_sha256=json.loads(checkpoint.read_text())["checkpoint_sha256"],
        load_policy="full_load",
        load_at_query_counts=evaluation["load_at_query_counts"],
        capacity_curve=evaluation["capacity_curve"],
        validation_query_nll=evaluation["validation_query_nll"],
        spacing_manifest_hash=manifests.get("AT-Spacing", {}).get("sha256"),
        heldout_manifest_hash=manifests.get("AT1-holdout", {}).get("sha256"),
        train_positions=stats["positions"],
        train_queries=stats["train_queries"],
        train_wall_s=stats["wall_seconds"],
        positions_per_s=stats["positions_per_s"],
        queries_per_s=stats["queries_per_s"],
        train_data_hash=stats["train_data_hash"],
        final_loss=stats["final_loss"],
        max_grad_norm=stats["max_grad_norm"],
        evaluation_wall_s=eval_seconds,
        training=stats,
        evaluation=evaluation,
        paired_sha256=file_hash(paired),
        performance={
            "peak_allocated_bytes": stats["peak_allocated_bytes"],
            "kv_bytes": fields["kv_bytes"],
            "state_bytes": fields["state_bytes_measured"],
        },
    )
    write_json(path, report)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--task", required=True, choices=frozen.GROUPS)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--permutation", choices=("P1", "P2"), default="P1")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--budget", choices=BUDGETS, default="screening")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--eval-batch", type=int, default=32)
    args = parser.parse_args()
    print(
        run(
            args.root,
            args.task,
            args.variant,
            args.permutation,
            seed=args.seed,
            updates=BUDGETS[args.budget],
            device=args.device,
            batch_size=args.eval_batch,
        )
    )


if __name__ == "__main__":
    main()
