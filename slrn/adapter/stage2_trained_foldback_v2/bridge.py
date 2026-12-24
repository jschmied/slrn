"""Dual-tap full-rank linear + rank-256 residual MLP bridge, centered FP64 ridge init, and safetensors seal."""

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from ..bench import require
from ..stage0 import sha
from ..stage2_slot_patch.inference import same
from .protocol import BRIDGE_DROPOUT, BRIDGE_PARAMS_1536, BRIDGE_RANK

EXPECTED_KEYS = frozenset(
    {
        "ln_early.weight",
        "ln_early.bias",
        "ln_late.weight",
        "ln_late.bias",
        "lin.weight",
        "down.weight",
        "down.bias",
        "up.weight",
        "b_out",
    }
)


class DualTapFoldbackBridge(nn.Module):
    """W_lin(Drop(u)) + W_up(Drop(GELU(W_down(u)))) + b_out on u = concat(LN_26(h_26), LN_28(h_28))."""

    def __init__(self, dim, rank=BRIDGE_RANK, dropout=BRIDGE_DROPOUT):
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        self.dropout_p = float(dropout)
        self.ln_early = nn.LayerNorm(self.dim, dtype=torch.float32)
        self.ln_late = nn.LayerNorm(self.dim, dtype=torch.float32)
        self.drop = nn.Dropout(p=self.dropout_p)
        self.lin = nn.Linear(2 * self.dim, self.dim, bias=False, dtype=torch.float32)
        self.down = nn.Linear(2 * self.dim, self.rank, bias=True, dtype=torch.float32)
        self.up = nn.Linear(self.rank, self.dim, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.up.weight)
        self.b_out = nn.Parameter(torch.zeros(self.dim, dtype=torch.float32))

    def encode_dual(self, h_early, h_late):
        return torch.cat([self.ln_early(h_early.float()), self.ln_late(h_late.float())], dim=-1)

    def forward(self, h_early, h_late):
        u = self.encode_dual(h_early, h_late)
        return self.lin(self.drop(u)) + self.up(self.drop(F.gelu(self.down(u)))) + self.b_out

    def set_ridge_weights(self, w_lin, b_out):
        """Load centered ridge solution into W_lin and b_out while zeroing W_up."""
        require(
            w_lin.shape == (self.dim, 2 * self.dim)
            and b_out.shape == (self.dim,)
            and bool(torch.isfinite(w_lin).all())
            and bool(torch.isfinite(b_out).all()),
            "invalid ridge weights",
        )
        with torch.no_grad():
            self.lin.weight.copy_(w_lin.to(device=self.lin.weight.device, dtype=torch.float32))
            self.b_out.copy_(b_out.to(device=self.b_out.device, dtype=torch.float32))
            self.up.weight.zero_()

    def param_count(self):
        return int(sum(p.numel() for p in self.parameters()))


def encode_dual_init_fp64(h_early, h_late, *, eps=1e-5):
    """Compute initial dual-tap ridge features in true FP64 (unit scale, zero bias, same eps)."""
    e64 = h_early.detach().to(device="cpu", dtype=torch.float64)
    l64 = h_late.detach().to(device="cpu", dtype=torch.float64)
    require(
        e64.ndim == 2
        and l64.ndim == 2
        and e64.shape == l64.shape
        and bool(torch.isfinite(e64).all())
        and bool(torch.isfinite(l64).all()),
        "invalid dual-tap FP64 init inputs",
    )
    dim = e64.shape[-1]
    ones = torch.ones(dim, dtype=torch.float64)
    zeros = torch.zeros(dim, dtype=torch.float64)
    u_early = F.layer_norm(e64, (dim,), weight=ones, bias=zeros, eps=float(eps))
    u_late = F.layer_norm(l64, (dim,), weight=ones, bias=zeros, eps=float(eps))
    out = torch.cat([u_early, u_late], dim=-1)
    require(out.dtype == torch.float64 and bool(torch.isfinite(out).all()), "nonfinite FP64 dual init")
    return out


def fit_centered_ridge_fp64(u_train, y_train, lam):
    """Closed-form train-only centered FP64 ridge regression with unpenalized intercept."""
    lam_f = float(lam)
    require(lam_f > 0.0, f"ridge lambda must be positive, got {lam_f}")
    u64 = u_train.detach().to(device="cpu", dtype=torch.float64)
    y64 = y_train.detach().to(device="cpu", dtype=torch.float64)
    require(
        u64.ndim == 2
        and y64.ndim == 2
        and u64.shape[0] == y64.shape[0]
        and u64.shape[0] >= 2
        and bool(torch.isfinite(u64).all())
        and bool(torch.isfinite(y64).all()),
        "invalid centered ridge inputs",
    )
    u_bar = u64.mean(dim=0)
    y_bar = y64.mean(dim=0)
    uc = u64 - u_bar
    yc = y64 - y_bar
    gram = uc.T @ uc
    gram.diagonal().add_(lam_f)
    rhs = uc.T @ yc
    w_t = torch.linalg.solve(gram, rhs)
    b_ridge = y_bar - u_bar @ w_t
    w_lin = w_t.T.contiguous().to(dtype=torch.float32)
    b_out = b_ridge.contiguous().to(dtype=torch.float32)
    require(
        bool(torch.isfinite(w_lin).all()) and bool(torch.isfinite(b_out).all()),
        f"nonfinite ridge solution for lam={lam_f}",
    )
    return w_lin, b_out


def save_bridge_atomic(path, state_dict):
    """Atomically save FP32 dual-tap bridge state_dict to safetensors and return its SHA256."""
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


def load_bridge_verified(
    path,
    dim,
    rank,
    device,
    *,
    dropout=BRIDGE_DROPOUT,
    expected_state=None,
    expected_sha=None,
):
    """Reload dual-tap bridge from safetensors, verify schema/finite/SHA256 and optional bytewise equality."""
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
    mod = DualTapFoldbackBridge(dim, rank=rank, dropout=dropout).to(device=device)
    mod.load_state_dict({k: v.to(device=device) for k, v in sd.items()}, strict=True)
    if dim == 1536 and rank == BRIDGE_RANK:
        require(mod.param_count() == BRIDGE_PARAMS_1536, "bridge param count drift")
    mod.eval().requires_grad_(False)
    return mod, disk_sha
