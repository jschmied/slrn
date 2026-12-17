"""Bounded FP32 reference stress test. No optimizer or data stream."""

import json

import torch

from slrn.matrix_state import rmsnorm_fixed
from slrn.spectral_state import make_memory


@torch.no_grad()
def stress(variant, steps=32768, seed=11):
    torch.manual_seed(seed)
    memory = make_memory(variant)
    # Reuse a short deterministic cycle. Include skipped writes and repeated keys.
    k = torch.rand(256, 256) * 2 - 1
    v = torch.rand_like(k) * 2 - 1
    writes = memory.write(k, v, torch.arange(256) % 4 != 0)
    state = memory.initial(1)
    peak = torch.zeros(())
    for i in range(steps):
        state = memory.advance(state) + writes[i % len(writes)]
        peak = torch.maximum(peak, state.norm())  # retains any NaN
    if not torch.isfinite(peak):
        raise FloatingPointError(variant)
    result = {
        "variant": variant,
        "steps": steps,
        "peak_state": float(peak),
        "final_state": float(state.norm()),
        "peak_write": float(writes.flatten(1).norm(dim=1).max()),
    }
    if getattr(memory, "W_gate", None) is not None:
        q = rmsnorm_fixed(k[::4])
        ell = torch.zeros(len(q), 3)
        if variant.endswith("-L"):
            d = torch.arange(1, len(q) + 1).float()
            ell = torch.stack(
                (torch.ones_like(d), d / 512, d.log1p() / torch.log(torch.tensor(513.0))), 1
            )
        p = memory.W_gate(torch.cat((q, ell), -1)).softmax(-1)
        if not torch.isfinite(p).all():
            raise FloatingPointError("gate")
        result["gate_max"] = float(p.max())
        result["fraction_max_ge_099"] = float((p.amax(-1) >= 0.99).float().mean())
    return result


if __name__ == "__main__":
    for name in ("A0", "D0", "D1", "D0-L", "D1-L", "L16-L", "M0", "M0-d"):
        print(json.dumps(stress(name), allow_nan=False))
