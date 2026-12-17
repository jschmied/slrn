"""G1/7.2 GPU preflight: CUDA vs CPU parity and training throughput per configuration.

Run alone on the GPU: python -m eval.gpu_preflight --output preflight.json
Parity: one fixed training batch, FP32 with TF32 off, CPU logits vs CUDA logits.
Throughput: AdamW with the v0.11 settings, gradient clipping, batch 8 x 512 positions.
"""

import argparse
import json
import platform
import time

import math

import torch

from data.manifests import training_samples
from slrn.budget import BATCH_SEQUENCES, GRAD_CLIP, PEAK_LR, WEIGHT_DECAY
from slrn.model import ToyModel, configurations, query_loss

PARITY_MAX_ABS = 1e-4  # FP32 with TF32 off; observed 1.4-1.8e-6


class PreflightError(RuntimeError):
    pass


def check_parity(p):
    """Stop on any numerical error before throughput is measured (plan 7.2)."""
    if not (p["finite_cpu"] and p["finite_gpu"]):
        raise PreflightError(f"nonfinite logits: {p}")
    if not p["max_abs"] <= PARITY_MAX_ABS or p["argmax_equal_scored"] != p["scored"]:
        raise PreflightError(f"CUDA vs CPU parity missed: {p}")


def check_training(t):
    values = (t["final_loss"], t["max_grad_norm"], t["updates_per_s"])
    if not all(math.isfinite(v) for v in values) or not t["finite_weights"]:
        raise PreflightError(f"nonfinite training result: {t}")


def batch(task, seed, start):
    samples = list(training_samples(task, seed=seed, count=start + BATCH_SEQUENCES))[start:]
    inputs = {k: torch.stack([s.public()[k] for s in samples]) for k in ("kind", "key", "value", "lag")}
    return inputs, torch.stack([s.targets for s in samples])


def parity(task, variant, perm, seed):
    torch.manual_seed(seed)
    cpu = ToyModel(variant, task, perm).eval()
    gpu = ToyModel(variant, task, perm).eval()
    gpu.load_state_dict(cpu.state_dict())
    gpu = gpu.cuda()
    inputs, targets = batch(task, seed, 0)
    with torch.no_grad():
        a, _ = cpu(**inputs)
        b, _ = gpu(**{k: v.cuda() for k, v in inputs.items()})
    b = b.cpu()
    scored = targets != -100
    diff = (a - b).abs()
    return {
        "max_abs": float(diff.max()),
        "max_abs_scored": float(diff[scored].max()),
        "rel_l2": float(diff.norm() / a.norm()),
        "argmax_equal_scored": int((a.argmax(-1) == b.argmax(-1))[scored].sum()),
        "scored": int(scored.sum()),
        "finite_cpu": bool(torch.isfinite(a).all()),
        "finite_gpu": bool(torch.isfinite(b).all()),
    }


def throughput(task, variant, perm, seed, warm, steps):
    torch.manual_seed(seed)
    model = ToyModel(variant, task, perm).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=WEIGHT_DECAY)
    data = [batch(task, seed, i * BATCH_SEQUENCES) for i in range(4)]
    data = [({k: v.cuda() for k, v in x.items()}, y.cuda()) for x, y in data]
    torch.cuda.reset_peak_memory_stats()
    norms = []
    for i in range(warm + steps):
        if i == warm:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        x, y = data[i % len(data)]
        logits, _ = model(**x)
        loss = query_loss(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP).detach())
        opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    # Checks run after timing so no host sync enters the measured loop.
    with torch.no_grad():
        final_loss = float(query_loss(model(**data[0][0])[0], data[0][1]))
        finite_weights = all(bool(torch.isfinite(p).all()) for p in model.parameters())
    max_norm = float(torch.stack(norms).max())
    positions = steps * BATCH_SEQUENCES * 512
    return {
        "updates_per_s": steps / dt,
        "positions_per_s": positions / dt,
        "peak_mem_mib": torch.cuda.max_memory_allocated() / 2**20,
        "final_loss": final_loss,
        "max_grad_norm": max_norm,
        "finite_weights": finite_weights,
        "screening_minutes_977": 977 / (steps / dt) / 60,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()
    if args.warm < 0 or args.steps < 1:
        ap.error("need --warm >= 0 and --steps >= 1")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "python": platform.python_version(),
        "rows": [],
    }
    for task in ("A-K", "A-T"):
        for variant, perm in configurations(task):
            row = {"task": task, "variant": variant, "permutation": perm}
            row["parity"] = parity(task, variant, perm, args.seed)
            check_parity(row["parity"])
            row["throughput"] = throughput(task, variant, perm, args.seed, args.warm, args.steps)
            check_training(row["throughput"])
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
