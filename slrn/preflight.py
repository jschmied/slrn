"""CPU-only G1 check. Run python -m slrn.preflight --config configs/toy_AT.yaml."""

import argparse
import hashlib
import json
import platform
import subprocess

import numpy as np
import scipy
import torch

from data.manifests import check_sample
from data.synthetic import generate_ak, generate_at

from .config import load_config
from .model import ToyModel, query_loss


def _revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


@torch.no_grad()
def check(cfg):
    """Evaluate one fixed example. Storage bytes exclude allocator metadata and pooling."""
    task = cfg["task"]
    seed = cfg["seed"]
    torch.manual_seed(seed)
    model = ToyModel(cfg["variant"], task, cfg["permutation"]).eval()
    x = generate_at(4, seed=seed) if task == "A-T" else generate_ak(16, seed=seed)
    check_sample(x)
    inputs = {k: v[None] for k, v in x.public().items()}
    digest = hashlib.sha256()
    for field in inputs.values():
        digest.update(field.numpy().astype("<i8", copy=False).tobytes())
    logits, cache = model(**inputs)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite reference output")
    states = [c.state for c in cache if c.state is not None]
    kv = [v for c in cache for v in (c.kv.keys, c.kv.values, c.kv.positions)]
    return {
        "config": cfg,
        "revision": _revision(),
        "python": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": str(torch.__version__),
        "torch_cuda_build": torch.version.cuda,
        "device": str(logits.device),
        "public_sha256": digest.hexdigest(),
        "fixture_loss": float(query_loss(logits, x.targets[None])),
        "natural_parameters": sum(p.numel() for p in model.parameters()),
        "inactive_offset_parameters": model.offset.weight.numel() if task == "A-K" else 0,
        "static_buffer_bytes": sum(b.nbytes for b in model.buffers()),
        "state_bytes_per_block": [v.nbytes for v in states],
        "state_storage_bytes_per_block": [v.untyped_storage().nbytes() for v in states],
        "kv_and_position_storage_bytes": sum(v.untyped_storage().nbytes() for v in kv),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--variant")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--phase", choices=("screening", "confirmation"))
    parser.add_argument("--permutation", choices=("P1", "P2"))
    args = parser.parse_args()
    cfg = load_config(
        args.config,
        variant=args.variant,
        seed=args.seed,
        permutation=args.permutation,
        phase=args.phase,
    )
    with torch.device("cpu"):
        print(json.dumps(check(cfg), allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
