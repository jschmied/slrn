"""G1 on the GPU: persistent per-sequence inference memory after a full context-512 prompt.

Run alone on the GPU: python -m eval.state_memory --output state_memory.json
For each configuration: prefill a batch of sequences on CUDA, keep the returned cache, and report
(a) the tensor bytes per sequence of each block's recurrent state and of the attention KV cache with
positions, and (b) the allocator's view: memory still allocated while the cache is held, minus the same
measurement after the cache is freed, divided by the batch. (b) includes allocator rounding; (a) is the
logical size the plan budgets (1024 B of state per block).
"""

import argparse
import json
import subprocess

import torch

from data.manifests import training_samples
from slrn.model import ToyModel, configurations


def cache_bytes(cache, batch):
    state = [c.state.nbytes // batch if c.state is not None else 0 for c in cache]
    kv = [sum(t.nbytes for t in (c.kv.keys, c.kv.values, c.kv.positions)) // batch for c in cache]
    return state, kv


@torch.no_grad()
def measure(task, variant, perm, seed, batch):
    torch.manual_seed(seed)
    model = ToyModel(variant, task, perm).cuda().eval()
    samples = list(training_samples(task, seed=seed, count=batch))
    inputs = {k: torch.stack([s.public()[k] for s in samples]).cuda() for k in ("kind", "key", "value", "lag")}
    torch.cuda.synchronize()
    logits, cache = model(**inputs)
    del logits
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated()
    state, kv = cache_bytes(cache, batch)
    del cache
    torch.cuda.synchronize()
    freed = torch.cuda.memory_allocated()
    return {
        "state_bytes_per_block": state,
        "kv_and_position_bytes_per_block": kv,
        "logical_bytes_per_sequence": sum(state) + sum(kv),
        "allocator_bytes_per_sequence": (held - freed) / batch,
        "batch": batch,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    if args.batch < 1:
        ap.error("--batch must be >= 1")
    out = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "revision": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "dirty": bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                     capture_output=True, text=True).stdout.strip()),
        "seed": args.seed,
        "batch": args.batch,
        "context": 512,
        "rows": [],
    }
    for task in ("A-K", "A-T"):
        for variant, perm in configurations(task):
            row = {"task": task, "variant": variant, "permutation": perm}
            row.update(measure(task, variant, perm, args.seed, args.batch))
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
