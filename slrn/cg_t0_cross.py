"""One externally guarded, inference-only GB10 job on two pinned T0 checkpoints."""

import argparse
import hashlib
import json
import math
import time
from io import BytesIO
from pathlib import Path

# Keys are the original data seeds, distinct from initialization.
FITS = {11: "pilot-s11", 52: "cg-s51"}
CHECKPOINTS = {
    11: ("a1be7f00036f0f1f7ed8bc45c2f87f099968cc30bb58b9ec03cf856fbe06cf47", 977, "T0"),
    52: ("fda1ed5645eda295b65248070796494ea2b3a62fadc6ed86dcc26f5e5c83d6df", 971, "cg-k-v1/T0"),
}
STREAMS = {
    11: "7699af627b67c221f77566010bc3a2c4bf031e3a903ad5a57072a5934a34f3e8",
    52: "06c2affd5c8b282986df12d003c844baea19b59a4e5f7a16fe1db2d1c0b71526",
}


def load(path, seed):
    import torch

    from .model import ToyModel

    expected, steps, variant = CHECKPOINTS[seed]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("unrecognized T0 checkpoint")
    saved = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if (
        saved["version"] != "v0.11"
        or saved["identity"] != ("A-K", variant, "P1")
        or saved["state"] != {"task": "A-K", "seed": seed, "updates": steps}
        or saved["cursor"] != 8 * steps
        or saved["positions"] != 4096 * steps
    ):
        raise ValueError("wrong checkpoint identity or progress")
    if any(v.dtype != torch.float32 or not v.isfinite().all() for v in saved["model"].values()):
        raise ValueError("expected finite FP32 weights")
    # Identical native T0 evaluation for both fits. Never restore optimizer or RNG.
    model = ToyModel("T0", "A-K", "P1")
    model.load_state_dict(saved["model"], strict=True)
    return model.eval().requires_grad_(False)


def validation(seed, check):
    from data.manifests import fingerprint, iter_cases

    h = hashlib.sha256()
    cases = []
    for case in iter_cases("A-K", seed=seed, phase="validation", count=1000):
        check()
        h.update(fingerprint(case))
        cases.append(case)
    if h.hexdigest() != STREAMS[seed] or len({c.case_id for c in cases}) != 16000:
        raise ValueError("validation stream mismatch")
    return cases


def _write(path, obj):
    with path.open("x") as f:
        print(json.dumps(obj, allow_nan=False, indent=2), file=f)


def evaluate(root, models, check):
    from eval.cg_t0_cross import FOCUS, score, summarize

    from .train import file_hash

    focus = {}
    results = {}
    for fit, seed in [(11, 11), (52, 52), (11, 52), (52, 11)]:
        check()
        diagonal = fit == seed
        if diagonal:
            cases = validation(seed, check)
            focus[seed] = [c for c in cases if c.sample.n_writes in FOCUS]
        else:
            cases = focus[seed]
        name = f"{FITS[fit]}-data{seed}"
        path = root / (name + ".jsonl")
        with path.open("x") as f:
            for row in score(models[fit], cases, check):
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)
        check()
        with path.open() as f:
            cells = summarize(map(json.loads, f), seed if diagonal else None)
        results[name] = {"cells": cells, "sha256": file_hash(path), "sequences": len(cases)}
        _write(root / (name + ".json"), results[name])
        print(name, "verified", flush=True)
        del cases
    if sum(v["sequences"] for v in results.values()) != 44000:
        raise ValueError("unexpected sequence count")
    return results


def main(argv=None):
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("pilot", "controls", "root"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--dispatcher-id", required=True)
    p.add_argument("--remaining-seconds", type=float, required=True)
    args = p.parse_args(argv)
    remaining = args.remaining_seconds
    if not args.dispatcher_id.strip() or not math.isfinite(remaining) or remaining < 630:
        raise ValueError("missing or insufficient allocation")
    limit = min(1200, remaining) - 30

    def check():
        if time.monotonic() - start >= limit:
            raise TimeoutError("deadline reached")

    root = args.root.resolve()
    paths = {11: args.pilot.resolve(strict=True), 52: args.controls.resolve(strict=True)}
    if root.is_relative_to(Path(__file__).resolve().parents[1]) or any(
        root.is_relative_to(path.parent) for path in paths.values()
    ):
        raise ValueError("expected a separate evidence directory")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    attempt = {
        "dispatcher": args.dispatcher_id,
        "limit_s": limit,
        "cleanup_s": 30,
        "checkpoints": CHECKPOINTS,
        "validation_sha256": STREAMS,
        "charged_train_positions": 0,
    }
    _write(root / "attempt.json", attempt)
    try:
        import torch

        from .train import prepare, revision

        commit, dirty = revision()
        if dirty or not commit:
            raise ValueError("expected clean checkout")
        prepare(51, "cuda")
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GB10":
            raise ValueError("expected a single GB10")
        check()
        models = {seed: load(path, seed).cuda() for seed, path in paths.items()}
        results = evaluate(root, models, check)
        torch.cuda.synchronize()
        report = {
            "attempt": attempt,
            "commit": commit,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
            "results": results,
            "forward_positions": 44000 * 512,
            "elapsed_s": time.monotonic() - start,
            "passed": True,
        }
        _write(root / "candidate.json", report)
        check()
        (root / "candidate.json").rename(root / "report.json")
    except BaseException as exc:
        _write(
            root / "interrupted.json",
            {"error": type(exc).__name__, "elapsed_s": time.monotonic() - start},
        )
        raise


if __name__ == "__main__":
    main()
