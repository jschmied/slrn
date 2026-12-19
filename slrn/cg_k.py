"""CG-K A-K models. Seed the caller's torch RNG before constructing each arm."""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import scan_ref
from .matrix_state import MatrixState, rmsnorm_fixed
from .model import QUERY, WRITE, Cache, ToyModel, Trace
from .spectral_state import SpectralState

NAMESPACE = "cg-k-v1"
CG_ARMS = ("C2-0", "C2-theta", "Q4-0", "Q4-theta", "R4-0")
ARMS = (*CG_ARMS, "D0", "M0-d", "M0", "T0", "T1")
Check = Callable[[], None]


def _noop():
    pass


@dataclass(frozen=True)
class KeyTrace:
    """Active rows in boolean indexing order. Block is zero-based, event is WRITE or QUERY.

    raw is the post-tanh tensor [events,16,channels,width]. Its .grad is
    retained when connected to a backward pass. fallback omits the last axis.
    """

    block: int
    event: int
    raw: Tensor
    fallback: Tensor


@dataclass(frozen=True)
class _Run:
    check: Check = _noop
    key_traces: list[KeyTrace] | None = None
    dense: bool = False


# Keep the pilot forward and memory method signatures. Never retain a graph on
# the model or let a nested/failed forward change the next call's diagnostics.
_DEFAULT_RUN = _Run()
_run = ContextVar("cg_k_run", default=_DEFAULT_RUN)


def safe_unit(raw: Tensor) -> tuple[Tensor, Tensor]:
    """Normalize each channel, including a finite backward path at exact zero."""
    norm = torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
    small = norm < 1e-6
    identity = torch.zeros_like(raw)
    identity[..., 0] = 1
    return torch.where(small, identity, raw / norm.masked_fill(small, 1)), small.squeeze(-1)


def _product(a: Tensor, b: Tensor) -> Tensor:
    if a.size(-1) == 2:
        s, x = a.unbind(-1)
        t, u = b.unbind(-1)
        return torch.stack((s * t - x * u, s * u + x * t), -1)
    s, x, y, z = a.unbind(-1)
    t, u, v, w = b.unbind(-1)
    return torch.stack(
        (
            s * t - x * u - y * v - z * w,
            s * u + x * t + y * w - z * v,
            s * v - x * w + y * t + z * u,
            s * w + x * v - y * u + z * t,
        ),
        -1,
    )


def _reflect(x: Tensor, unit: Tensor) -> Tensor:
    # Self-inverse. Antipodal keys necessarily give the same reflection.
    return x - 2 * unit * (unit * x).sum(-1, keepdim=True)


class CGMemory(SpectralState):
    """Reuse the pilot factors, gate, decoder and fixed P1 coefficient setup."""

    def __init__(self, name: str, block: int = 0):
        if name not in CG_ARMS:
            raise ValueError(name)
        super().__init__("D1" if name.endswith("-theta") else "D0", "P1")
        self.variant = name
        self.block = block
        self.state_shape = (16, 8, 2) if name.startswith("C2") else (16, 4, 4)

    def _project(self, normalized: Tensor, event: int | None):
        raw = super()._key_factor(normalized).unflatten(-1, self.state_shape)
        unit, fallback = safe_unit(raw)
        traces = _run.get().key_traces
        if traces is not None and event is not None:
            if raw.requires_grad:
                raw.retain_grad()
            traces.append(KeyTrace(self.block, event, raw, fallback))
        return raw, unit, fallback

    def project_key(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project public embeddings before normalization. Does not append traces."""
        return self._project(rmsnorm_fixed(x), None)

    def _key_factor(self, normalized: Tensor) -> Tensor:
        """Pilot read interface, returning the flattened unit query."""
        return self._project(normalized, QUERY)[1].flatten(-3)

    def write(self, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
        unit = self._project(rmsnorm_fixed(k), WRITE)[1]
        value = self.U_v2(self.U_v1(rmsnorm_fixed(v))).tanh().unflatten(-1, self.state_shape) / 16
        bound = _reflect(value, unit) if self.variant == "R4-0" else _product(value, unit)
        return bound.masked_fill(~mask[..., None, None, None], 0)

    def advance(self, state: Tensor) -> Tensor:
        # Fixed-i left multiplication rotates (1,i) and (j,k) identically.
        pairs = state.reshape(*state.shape[:-3], 16, 8, 2)
        return super().advance(pairs).reshape_as(state)

    def match(self, state: Tensor, unit: Tensor) -> Tensor:
        """Unbind with an already normalized, state-shaped query, before gating."""
        if self.variant == "R4-0":
            return _reflect(state, unit)
        return _product(state, torch.cat((unit[..., :1], -unit[..., 1:]), -1))

    def _matched(self, state: Tensor, key: Tensor, lag: Tensor) -> Tensor:
        return self.match(state, key.unflatten(-1, self.state_shape))


def _prefix(initial, writes, step, check):
    """Reduce adjacent pairs, then recover the intervening prefixes in parallel."""
    check()
    factor = step.to(writes.dtype)
    length = writes.size(1)
    if length == 1:
        return initial * factor + writes
    even, odd = writes[:, ::2], writes[:, 1::2]
    pairs = even[:, : length // 2] * factor + odd
    ends = _prefix(initial, pairs, step.square(), check)
    incoming = torch.cat((initial, ends), 1)[:, : even.size(1)]
    starts = incoming * factor + even
    paired = torch.stack((starts[:, : length // 2], ends), 2).flatten(1, 2)
    return torch.cat((paired, starts[:, -1:]), 1) if length % 2 else paired


def dense_scan(memory, initial: Tensor, writes: Tensor, *, check: Check = _noop) -> Tensor:
    """Inclusive scan for unpadded single documents, with an optional incoming state.

    Only the fixed coefficients are powered in double precision to avoid
    accumulating rounding error at long lags. All states stay FP32.
    """
    if writes.size(1) == 0:
        raise ValueError("empty scan")
    a = memory.a_row if isinstance(memory, MatrixState) else memory.a
    initial = initial[:, None]
    if memory.variant.endswith("-theta"):
        step = a.double() * torch.complex(memory.theta.cos().double(), memory.theta.sin().double())

        def pairs(x):
            return torch.view_as_complex(x.reshape(*x.shape[:2], 16, 8, 2))

        states = _prefix(pairs(initial), pairs(writes), step[:, None], check)
        return torch.view_as_real(states).reshape_as(writes)
    # Both matrix rows and unrotated modes scale 16 real coordinates at once.
    states = _prefix(initial.flatten(3), writes.flatten(3), a.double()[:, None], check)
    return states.reshape_as(writes)


class _MemoryBlock(nn.Module):
    """Preserve native module names, residual order, sparse projections and cache."""

    def __init__(self, base, memory):
        super().__init__()
        self.attention, self.norm, self.ff_norm = base.attention, base.norm, base.ff_norm
        self.up, self.down = base.up, base.down
        self.memory = memory

    def _scale_read(self, output):
        if not hasattr(self, "read_gain"):
            return output
        if self.training or self.read_gain not in (1.0, 256.0):
            raise ValueError("only fixed evaluation replays may scale reads")
        return output * self.read_gain

    def forward(self, x, f, write, query, valid, reset, past, traces, memory_off):
        run = _run.get()
        run.check()
        attended, kv = self.attention(self.norm(x), valid, reset, past.kv if past else None)
        local = x + attended
        m = self.memory
        initial = past.state if past else m.initial(x.size(0))
        writes = initial.new_zeros(*write.shape, *m.state_shape)
        if write.any():
            writes[write] = m.write(f.keys[write], f.values[write], write[write])
        if run.dense and writes.size(1) > 1:
            states = dense_scan(m, initial, writes, check=run.check)
        else:
            states = scan_ref.scan(m.advance, initial, writes, valid, reset)
        run.check()
        read = torch.zeros_like(local)
        if not memory_off and query.any():
            output = m.read(states[query], f.queries[query], f.ell[query], f.lag[query])
            read[query] = self._scale_read(output)
        if traces is not None:
            traces.append(Trace(writes, states, f, local, read))
        local = local + read
        a, b = self.up(self.ff_norm(local)).chunk(2, -1)
        return local + self.down(F.silu(a) * b), Cache(kv, states[:, -1].clone(), memory_off)


class CGModel(ToyModel):
    """A-K only. Re-seed with 51 before each construction for matched initialization."""

    def __init__(self, name: str, *, check: Check = _noop):
        check()
        if name not in ARMS:
            raise ValueError(name)
        # T1 constructs the full local backbone without spending any memory RNG.
        super().__init__("T1" if name in CG_ARMS else name, "A-K", "P1")
        self.name = name
        self.variant = f"{NAMESPACE}/{name}"
        self.check = check
        if name == "D0":
            # Drop the pilot's calibration interface and unity buffers.
            del self.read_gain_record_sha256
        if name not in ("T0", "T1"):
            self.blocks = nn.ModuleList(
                _MemoryBlock(block, CGMemory(name, i) if name in CG_ARMS else block.memory)
                for i, block in enumerate(self.blocks)
            )
        check()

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
        key_traces: list[KeyTrace] | None = None,
        check: Check | None = None,
    ):
        check = self.check if check is None else check
        check()
        token = _run.set(_Run(check, key_traces, valid is None and reset is None))
        try:
            with torch.autocast(kind.device.type, enabled=False):
                result = super().forward(
                    kind,
                    key,
                    value,
                    lag,
                    valid=valid,
                    reset=reset,
                    cache=cache,
                    traces=traces,
                    memory_off=memory_off,
                )
            check()
            return result
        finally:
            _run.reset(token)
