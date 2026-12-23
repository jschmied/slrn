"""LoRA-initialized identity-skip activation reconstruction adapters and V1 CE baseline."""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from ..bench import require
from ..stage2_h2.bridge import Relative
from .protocol import FIT_SEED, KV_RANK, RATIO, RES_RANK


def _xavier(shape, gen, device):
    cpu = torch.empty(shape, device="cpu", dtype=torch.float32)
    return nn.init.xavier_uniform_(cpu, generator=gen).to(device)


class ResidualRecon(nn.Module):
    """Identity-skip rank-r residual adapter: h_hat = h + b + B(A(h - mu))."""

    def __init__(self, dim, rank=RES_RANK, seed=FIT_SEED, mu=None, device="cpu"):
        super().__init__()
        require(dim > 0 and rank > 0, "invalid residual adapter shape")
        self.dim = dim
        self.rank = rank
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.A = nn.Parameter(_xavier((rank, dim), gen, device))
        self.B = nn.Parameter(torch.zeros((dim, rank), device=device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros((dim,), device=device, dtype=torch.float32))
        buf = torch.zeros((dim,), device=device, dtype=torch.float32) if mu is None else mu.float().to(device)
        require(buf.shape == (dim,) and torch.isfinite(buf).all(), "invalid residual mu")
        self.register_buffer("mu", buf.detach().clone())

    def forward(self, h):
        x = h.float()
        delta = F.linear(F.linear(x - self.mu, self.A), self.B) + self.b
        return x + delta


class KVRecon(nn.Module):
    """Per-layer identity-skip rank-r adapter on concatenated pre-RoPE [k_l, v_l]."""

    def __init__(self, num_layers, kv_dim, rank=KV_RANK, seed=FIT_SEED, mu=None, device="cpu"):
        super().__init__()
        width = 2 * kv_dim
        require(num_layers > 0 and kv_dim > 0 and rank > 0, "invalid kv adapter shape")
        self.num_layers = num_layers
        self.kv_dim = kv_dim
        self.width = width
        self.rank = rank
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a_slices = [_xavier((rank, width), gen, "cpu") for _ in range(num_layers)]
        self.A = nn.Parameter(torch.stack(a_slices, dim=0).to(device))
        self.B = nn.Parameter(
            torch.zeros((num_layers, width, rank), device=device, dtype=torch.float32)
        )
        self.b = nn.Parameter(
            torch.zeros((num_layers, width), device=device, dtype=torch.float32)
        )
        buf = (
            torch.zeros((num_layers, width), device=device, dtype=torch.float32)
            if mu is None
            else mu.float().to(device)
        )
        require(buf.shape == (num_layers, width) and torch.isfinite(buf).all(), "invalid kv mu")
        self.register_buffer("mu", buf.detach().clone())

    def forward(self, kv):
        x = kv.float()
        centered = x - self.mu
        hidden = torch.einsum("blw,lrw->blr", centered, self.A)
        delta = torch.einsum("blr,lwr->blw", hidden, self.B) + self.b
        return x + delta


def recon_loss(pred, target):
    """Vocabulary-agnostic normalized MSE + cosine distance (zero lm_head CE)."""
    p = pred.float()
    t = target.float()
    mse = (p - t).square().sum(dim=-1) / t.square().sum(dim=-1).clamp_min(1e-12)
    cos = 1.0 - F.cosine_similarity(p, t, dim=-1, eps=1e-12)
    return (mse + cos).mean()


def verify_zero_init(module, sample):
    with torch.no_grad():
        out = module(sample)
    require(torch.equal(out, sample.float()), "adapter zero-init violated")


def fresh_ce_baseline(model):
    bridge = Relative(model, RATIO)
    require(
        list(bridge.parameters()) == [bridge.weight]
        and bridge.weight.dtype == torch.float32
        and bridge.weight.requires_grad,
        "fresh ce baseline drift",
    )
    return bridge


def param_count(module):
    return int(sum(p.numel() for p in module.parameters()))


def state_pin(module):
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        h.update(name.encode("utf-8"))
        arr = tensor.detach().float().contiguous().cpu().numpy()
        h.update(arr.tobytes())
    return h.hexdigest()
