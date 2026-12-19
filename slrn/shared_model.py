"""One undamped public A-K matrix and one projected read for two local blocks."""

import torch
from torch import nn
from torch.nn import functional as F

from .cg_k import Check, _noop
from .cg_k_v2 import CGModel
from .matrix_state import MatrixState, linear
from .model import QUERY, WRITE, Cache, Trace, features

NAMESPACE = "ak-shared-32x12-v1"
ARMS = ("S32", "M0", "T0", "T1")


def _guard_key(module, inputs, output):
    # Both arms call W_key only for active events. Leave native M0's
    # normalization and parameter/buffer registration entirely unchanged.
    norm = output.detach().norm(dim=-1)
    if not (norm.isfinite() & (norm >= 1e-6)).all():
        raise ValueError("nonfinite projected key or key norm below floor")


def _prefix(values, reset, check):
    """Inclusive segmented sum over packed events, including incoming state at slot 0.

    Combine adjacent intervals, then fill the skipped prefixes. A reset in
    the right interval discards the entire left sum, without cancellation.
    """
    check()
    if values.size(1) == 1:
        return values
    left, right = values[:, ::2], values[:, 1::2]
    n = right.size(1)
    clear = reset[:, 1::2]
    pairs = left[:, :n].masked_fill(clear, 0) + right
    ends = _prefix(pairs, reset[:, : 2 * n : 2] | clear, check)
    prior = ends[:, : left.size(1) - 1].masked_fill(reset[:, 2::2], 0)
    starts = torch.cat((left[:, :1], prior + left[:, 1:]), dim=1)
    paired = torch.stack((starts[:, :n], ends), dim=2).flatten(1, 2)
    return torch.cat((paired, starts[:, n:]), dim=1) if values.size(1) % 2 else paired


class SharedMemory(MatrixState):
    """Reuse M0's normalization, outer product, contraction and output map."""

    state_shape = (32, 12)

    def __init__(self):
        # Construct only K, V, O in order. MatrixState.__init__ would draw
        # three extra 16-wide projections and install a decay buffer.
        nn.Module.__init__(self)
        self.variant = "S32"
        self.W_key = linear(256, 32)
        self.W_value = linear(256, 12)
        self.W_out = linear(12, 256)
        self.W_key.register_forward_hook(_guard_key)

    def advance(self, state):
        return state

    def forward(self, f, write, query, reset, initial, memory_off, trace, check):
        # Only writes and valid resets change the matrix. Index the packed
        # prefixes directly at queries and chunk ends unless tracing.
        slots = (write | reset).cumsum(1)
        batch = len(write)
        width = int(slots[:, -1].max()) + 1
        packed = self.W_key.weight.new_zeros(batch, width, *self.state_shape)
        if initial is not None:
            packed[:, 0] = initial
        active = write.nonzero(as_tuple=True)
        write_slots = active[0], slots[active]
        if len(active[0]):
            packed[write_slots] = self.write(f.keys[active], f.values[active], write[active])
        clear = reset.new_zeros(batch, width)
        rows, times = reset.nonzero(as_tuple=True)
        clear[rows, slots[rows, times]] = True
        states = _prefix(packed, clear[..., None, None], check)
        batch_ids = torch.arange(batch, device=write.device)
        last = states[batch_ids, slots[:, -1]]
        reads = torch.zeros_like(f.queries)
        if not memory_off:
            rows, times = query.nonzero(as_tuple=True)
            if len(rows):
                reads[rows, times] = self.read(
                    states[rows, slots[rows, times]],
                    f.queries[rows, times],
                    f.ell[rows, times],
                    f.lag[rows, times],
                )
        writes = history = None
        if trace:
            history = states[batch_ids[:, None], slots]
            writes = torch.zeros_like(history)
            writes[active] = packed[write_slots]
        return (writes, history, reads), last


class _SharedBlock(nn.Module):
    """Keep the original block argument prefix so target-only write hooks still apply."""

    def __init__(self, base):
        super().__init__()
        self.attention, self.norm, self.ff_norm = base.attention, base.norm, base.ff_norm
        self.up, self.down = base.up, base.down
        self.memory = None

    def forward(
        self, x, f, write, query, valid, reset, past, traces, memory_off, memory, shared, check
    ):
        check()
        attended, kv = self.attention(self.norm(x), valid, reset, past.kv if past else None)
        local = x + attended
        last = None
        if shared is None:
            shared, last = memory(
                f,
                write,
                query,
                valid & reset,
                past.state if past else None,
                memory_off,
                traces is not None,
                check,
                **({"read_gain": self.read_gain} if hasattr(self, "read_gain") else {}),
            )
        writes, states, reads = shared
        if traces is not None:
            traces.append(Trace(writes, states, f, local, reads))
        local = local + reads
        a, b = self.up(self.ff_norm(local)).chunk(2, -1)
        return local + self.down(F.silu(a) * b), Cache(kv, last, memory_off), shared


class SharedModel(CGModel):
    """Use the native v2 arms, constructing S32 from the same T1 backbone."""

    def __init__(self, name: str, *, check: Check = _noop):
        if name not in ARMS:
            raise ValueError(name)
        super().__init__("T1" if name == "S32" else name, check=check)
        self.name = name
        self.variant = f"{NAMESPACE}/{name}"
        if name == "S32":
            self.memory = SharedMemory()
            self.blocks = nn.ModuleList(_SharedBlock(block) for block in self.blocks)
        elif name == "M0":
            for block in self.blocks:
                block.memory.W_key.register_forward_hook(_guard_key)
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
        key_traces=None,
        check=None,
    ):
        if self.name != "S32":
            return super().forward(
                kind,
                key,
                value,
                lag,
                valid=valid,
                reset=reset,
                cache=cache,
                traces=traces,
                memory_off=memory_off,
                key_traces=key_traces,
                check=check,
            )
        check = self.check if check is None else check
        check()
        if (
            kind.ndim != 2
            or not kind.numel()
            or any(t.shape != kind.shape for t in (key, value, lag))
        ):
            raise ValueError("expected nonempty matching [batch,time] fields")
        valid = torch.ones_like(kind, dtype=torch.bool) if valid is None else valid
        reset = torch.zeros_like(valid) if reset is None else reset
        if any(m.shape != kind.shape or m.dtype != torch.bool for m in (valid, reset)):
            raise ValueError("invalid valid/reset masks")
        if cache is not None:
            if len(cache) != 2 or any(c.memory_off != memory_off for c in cache):
                raise ValueError("expected two cache entries with unchanged memory_off")
            state = cache[0].state
            if (
                state is None
                or state.shape != (len(kind), *self.memory.state_shape)
                or state.dtype != torch.float32
                or state.device != kind.device
                or cache[1].state is not None
            ):
                raise ValueError("expected one FP32 shared matrix in cache[0]")
        with torch.autocast(kind.device.type, enabled=False):
            write, query = (kind == WRITE) & valid, (kind == QUERY) & valid
            k = self.key(key.masked_fill(~(write | query), 0))
            v = torch.zeros_like(k)
            v[write] = self.value(value[write])
            f = features("A-K", k, v, None, write, query, lag)
            x = self.kind(kind.masked_fill(~valid, 0))
            x = (
                x
                + self.fields(torch.cat((f.keys + f.queries, f.values), dim=-1))
                + self.offset(f.ell)
            )
            shared, saved = None, []
            for i, block in enumerate(self.blocks):
                x, entry, shared = block(
                    x,
                    f,
                    write,
                    query,
                    valid,
                    reset,
                    cache[i] if cache else None,
                    traces,
                    memory_off,
                    self.memory,
                    shared,
                    check,
                )
                saved.append(entry)
            logits = self.head(x).masked_fill(~valid[..., None], 0)
        check()
        return logits, saved
