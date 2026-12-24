"""Low-rank bottleneck foldback bridge f_theta (h_28 -> block-10 slot 44) and safetensors seal/reload."""

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from ..bench import require
from ..stage0 import sha
from ..stage2_slot_patch.inference import same
from .protocol import BRIDGE_PARAMS_1536, BRIDGE_RANK

EXPECTED_KEYS = frozenset({"ln.weight", "ln.bias", "down.weight", "down.bias", "up.weight", "b_out"})


class FoldbackBridge(nn.Module):
    """Frozen-spec rank-r bottleneck MLP: W_up(GELU(W_down(LayerNorm(x)))) + b_out (FP32 master weights)."""

    def __init__(self, dim, rank=BRIDGE_RANK, mu_target=None):
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        self.ln = nn.LayerNorm(self.dim, dtype=torch.float32)
        self.down = nn.Linear(self.dim, self.rank, bias=True, dtype=torch.float32)
        self.up = nn.Linear(self.rank, self.dim, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.up.weight)
        init_b = (
            torch.zeros(self.dim, dtype=torch.float32)
            if mu_target is None
            else mu_target.detach().to(dtype=torch.float32).clone()
        )
        self.b_out = nn.Parameter(init_b)

    def forward(self, x):
        h = self.ln(x.float())
        return self.up(F.gelu(self.down(h))) + self.b_out

    def param_count(self):
        return int(sum(p.numel() for p in self.parameters()))


def save_bridge_atomic(path, state_dict):
    """Atomically save FP32 bridge state_dict to safetensors and return its SHA256."""
    path = Path(path)
    require(set(state_dict.keys()) == EXPECTED_KEYS, "bridge state_dict keys drift")
    clean = {}
    for k, v in state_dict.items():
        t = v.detach().cpu().to(dtype=torch.float32).contiguous()
        require(bool(torch.isfinite(t).all()), f"nonfinite bridge param {k}")
        clean[k] = t
    tmp = path.with_name(path.name + ".tmp")
    save_file(clean, str(tmp))
    os.replace(tmp, path)
    return sha(path)


def load_bridge_verified(path, dim, rank, device, *, expected_state=None, expected_sha=None):
    """Reload bridge from safetensors, verify schema/finite/SHA256 and optional bytewise state equality."""
    path = Path(path)
    disk_sha = sha(path)
    if expected_sha is not None:
        require(disk_sha == expected_sha, f"bridge safetensors sha drift: {disk_sha}")
    sd = load_file(str(path), device="cpu")
    require(set(sd.keys()) == EXPECTED_KEYS, "reloaded bridge keys drift")
    for k, v in sd.items():
        require(v.dtype == torch.float32 and bool(torch.isfinite(v).all()), f"bad reloaded param {k}")
    if expected_state is not None:
        for k in EXPECTED_KEYS:
            require(
                same(sd[k], expected_state[k].detach().cpu().to(torch.float32)),
                f"reloaded bridge byte mismatch on {k}",
            )
    mod = FoldbackBridge(dim, rank=rank).to(device=device)
    mod.load_state_dict({k: v.to(device=device) for k, v in sd.items()}, strict=True)
    if dim == 1536 and rank == BRIDGE_RANK:
        require(mod.param_count() == BRIDGE_PARAMS_1536, "bridge param count drift")
    mod.eval().requires_grad_(False)
    return mod, disk_sha
