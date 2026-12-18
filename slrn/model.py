"""Two-block FP32 toy reference. The forward interface contains only public fields."""

import math
import re
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import KV, Attention
from .scan_ref import scan
from .spectral_state import SINGLE_WRITE_VARIANTS, make_memory

WRITE, QUERY = 1, 2
KEY_MODELS = ("T0", "T1", "A0", "D0", "D1", "M0", "M0-d")
TIME_MODELS = ("T0", "T1", "A0", "D0", "D0-L", "D1-L", "L16-L", "M0", "M0-d")


def configurations(task: str, *, phase: str = "screening"):
    """D1-P2 is an A-K robustness check only during confirmation."""
    if phase not in ("screening", "confirmation"):
        raise ValueError(phase)
    if task not in ("A-K", "A-T"):
        raise ValueError(task)
    for variant in KEY_MODELS if task == "A-K" else TIME_MODELS:
        yield variant, "P1"
        if variant == "D1-L" or (variant == "D1" and phase == "confirmation"):
            yield variant, "P2"


def query_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Average over scored queries within each sequence before averaging sequences."""
    counts = (targets != -100).sum(1)
    if (counts == 0).any():
        raise ValueError("each sequence must contain a scored query")
    loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    return (loss.sum(1) / counts).mean()


@dataclass
class Features:
    keys: Tensor
    values: Tensor
    queries: Tensor
    ell: Tensor
    lag: Tensor


def features(stage, keys, values, u, write, query, lag):
    """The B adapter may see only post-attention context at each token."""
    zero = torch.zeros_like(lag)
    if stage == "B":
        keys = values = u
    elif stage not in ("A-K", "A-T"):
        raise ValueError(stage)
    public = torch.where(query, lag, zero) if stage == "A-T" else zero
    delta = public.float()
    ell = torch.stack(((public > 0).float(), delta / 512, delta.log1p() / math.log(513)), -1)
    return Features(
        keys * write[..., None], values * write[..., None], keys * query[..., None], ell, public
    )


@dataclass
class Cache:
    kv: KV
    state: Tensor | None
    memory_off: bool


@dataclass
class Trace:
    """Opt-in offline diagnostics. No trace participates in the next forward."""

    writes: Tensor
    states: Tensor
    features: Features
    local: Tensor
    reads: Tensor


class Block(nn.Module):
    def __init__(self, window, *, query_shift=False):
        super().__init__()
        self.query_shift = query_shift
        self.attention = Attention(window)
        self.norm = nn.RMSNorm(256, eps=1e-6)
        self.ff_norm = nn.RMSNorm(256, eps=1e-6)
        self.up = nn.Linear(256, 2 * 768, bias=False)
        self.down = nn.Linear(768, 256, bias=False)
        self.memory = None

    def forward(self, x, f, write, query, valid, reset, past, traces, memory_off):
        attended, kv = self.attention(
            self.norm(x),
            valid,
            reset,
            past.kv if past else None,
            query_lag=f.lag if self.query_shift else None,
        )
        local = x + attended
        state = None
        if self.memory is not None:
            m = self.memory
            initial = past.state if past else m.initial(x.size(0))
            # Only project actual WRITE events. Decay still runs at every valid position.
            writes = initial.new_zeros(*write.shape, *m.state_shape)
            if write.any():
                payload = m.write(f.keys[write], f.values[write], write[write])
                writes[write] = payload.to(writes.dtype)
            # Even with FP32 inputs, autocast would round the L16-L transition matmul.
            with torch.autocast(initial.device.type, enabled=False):
                states = scan(m.advance, initial, writes, valid, reset)
            state = states[:, -1].clone()
            read = torch.zeros_like(local)
            if not memory_off and query.any():
                output = m.read(states[query], f.queries[query], f.ell[query], f.lag[query])
                if hasattr(self, "read_gain"):
                    output = output.float() * self.read_gain
                read[query] = output.to(read.dtype)
            if traces is not None:
                traces.append(Trace(writes, states, f, local, read))
            local = local + read
        a, b = self.up(self.ff_norm(local)).chunk(2, -1)
        return local + self.down(F.silu(a) * b), Cache(kv, state, memory_off)


class ToyModel(nn.Module):
    def __init__(
        self,
        variant: str,
        task: str = "A-K",
        permutation: str = "P1",
        *,
        query_shift: bool = False,
    ):
        super().__init__()
        if type(query_shift) is not bool:
            raise TypeError("query_shift must be a bool")
        if query_shift and (task != "A-T" or variant not in ("T0", "T1")):
            raise ValueError("query_shift requires an A-T T0 or T1 control")
        variants = {"A-K": KEY_MODELS, "A-T": TIME_MODELS}[task]
        if task == "A-K" and permutation == "P1":
            variants += SINGLE_WRITE_VARIANTS
        if variant not in variants or permutation not in ("P1", "P2"):
            raise ValueError((variant, task, permutation))
        self.task = task
        self.variant = variant
        self.permutation = permutation
        self.key = nn.Embedding(4096, 256)
        self.value = nn.Embedding(256, 256)
        self.kind = nn.Embedding(3, 256)
        self.fields = nn.Linear(512, 256, bias=False)
        self.offset = nn.Linear(3, 256, bias=False)
        self.blocks = nn.ModuleList(
            Block(None if variant == "T0" else 32, query_shift=query_shift) for _ in range(2)
        )
        self.head = nn.Sequential(nn.RMSNorm(256, eps=1e-6), nn.Linear(256, 256, bias=False))
        # Initialize shared components first so memory dimensions cannot perturb their seeds.
        if variant not in ("T0", "T1"):
            for block in self.blocks:
                block.memory = make_memory(variant, permutation)
        if task == "A-K" and variant in ("A0", "D0", "D1", *SINGLE_WRITE_VARIANTS):
            self.read_gain_record_sha256 = None
            for block in self.blocks:
                block.register_buffer("read_gain", torch.ones((), dtype=torch.float32))

    def set_read_gains(self, gains: tuple[float, float], record_sha256: str) -> None:
        """Install the caller's verified calibration before training or checkpoint restore."""
        if not hasattr(self, "read_gain_record_sha256"):
            raise ValueError("read gains require an A-K spectral model")
        if type(record_sha256) is not str or not re.fullmatch(r"[0-9a-fA-F]{64}", record_sha256):
            raise ValueError("expected a hexadecimal read gain record SHA-256")
        if type(gains) is not tuple or len(gains) != 2 or any(type(g) is not float for g in gains):
            raise ValueError("expected a pair of Python float read gains")
        # Validate both rounded values before changing either block.
        rounded = torch.tensor(gains, dtype=torch.float32, device="cpu").tolist()
        if not all(math.isfinite(g) and g > 0 for g in rounded):
            raise ValueError("read gains must be positive and finite in FP32")
        for block, gain in zip(self.blocks, rounded, strict=True):
            block.read_gain.fill_(gain)
        self.read_gain_record_sha256 = record_sha256.lower()

    def forward(
        self,
        kind,
        key,
        value,
        lag,
        *,
        valid=None,
        reset=None,
        cache=None,
        traces=None,
        memory_off=False,
    ):
        """Return scores and cache. For the memory-off control, replay from token zero.

        Keep all writes and transitions, suppressing the read in every block.
        A prior read could otherwise reach a later query via block two's KV.
        """
        if cache is not None and any(c.memory_off != memory_off for c in cache):
            raise ValueError("changing memory_off requires a fresh replay from position zero")
        if (
            kind.ndim != 2
            or not kind.size(1)
            or any(t.shape != kind.shape for t in (key, value, lag))
        ):
            raise ValueError("expected matching nonempty [batch, time] event fields")
        valid = torch.ones_like(kind, dtype=torch.bool) if valid is None else valid
        reset = torch.zeros_like(valid) if reset is None else reset
        query = (kind == QUERY) & valid
        write = (kind == WRITE) & valid
        if self.task == "A-T" and ((lag[query] < 1) | (lag[query] > 511)).any():
            raise ValueError("A-T requires a public query offset in 1..511")
        k = self.key(key.masked_fill(~(write | query), 0))
        v = self.value(value.masked_fill(~write, 0))
        f = features(self.task, k, v, None, write, query, lag)
        x = self.kind(kind.masked_fill(~valid, 0))
        x = x + self.fields(torch.cat((f.keys + f.queries, f.values), dim=-1)) + self.offset(f.ell)
        next_cache = []
        for i, block in enumerate(self.blocks):
            x, saved = block(
                x, f, write, query, valid, reset, cache[i] if cache else None, traces, memory_off
            )
            next_cache.append(saved)
        return self.head(x).masked_fill(~valid[..., None], 0), next_cache
