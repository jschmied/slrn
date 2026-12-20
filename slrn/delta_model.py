"""Two independent M0 matrices with a learned scalar delta rule per write."""

import torch
from torch import nn

from .c2_gain import NAMESPACE
from .cg_k import CGModel, _noop, _run
from .matrix_state import MatrixState, linear, rmsnorm_fixed
from .shared_model import _SharedBlock


def _delta(state, key, value, beta, *, prediction_scale=1.0):
    prediction = (key.unsqueeze(-2) @ state).squeeze(-2)
    if prediction_scale != 1.0:
        prediction = prediction * prediction_scale
    return (beta * key).unsqueeze(-1) * (value - prediction).unsqueeze(-2)


class _DeltaMatrix(MatrixState):
    """Preserve the audited M0 implementation and its native initialization."""

    def __init__(self, *, state_shape):
        if state_shape == MatrixState.state_shape:
            super().__init__("M0")
            return
        nn.Module.__init__(self)
        self.state_shape = state_shape
        self.variant = "M0"
        keys, values = state_shape
        self.W_key = linear(256, keys)
        self.W_value = linear(256, values)
        self.W_out = linear(values, 256)
        self.register_buffer("a_row", torch.ones(keys, dtype=torch.float32), persistent=False)


class DeltaMemory(_DeltaMatrix):
    prediction_scale = 1.0  # Full subtraction unless the experiment explicitly changes it.

    def __init__(self, *, state_shape=MatrixState.state_shape):
        super().__init__(state_shape=state_shape)
        self.variant = "Delta"
        # Spend no random draws between the two native M0 initializations.
        self.W_beta = nn.utils.skip_init(
            nn.Linear, 256, 1, bias=False, device=self.W_key.weight.device, dtype=torch.float32
        )
        nn.init.zeros_(self.W_beta.weight)

    def _project(self, k, v):
        key = self._key(k)
        value = self.W_value(rmsnorm_fixed(v)).tanh() / 4
        beta = self.W_beta(rmsnorm_fixed(k)).sigmoid()
        return key, value, beta

    def write(self, k, v, mask, *, state=None):
        """Return the additive correction, defaulting to a write into empty memory."""
        key, value, beta = self._project(k, v)
        if state is None:
            state = key.new_zeros(*key.shape[:-1], *self.state_shape)
        return _delta(state, key, value, beta, prediction_scale=self.prediction_scale).masked_fill(
            ~mask[..., None, None], 0
        )

    def forward(self, f, write, query, reset, initial, memory_off, trace, check, *, read_gain=None):
        # Slot zero is the incoming matrix. A simultaneous reset and write
        # occupies one slot, with reset applied before computing the error.
        slots = (write | reset).cumsum(1)
        batch = len(write)
        width = int(slots[:, -1].max())
        state = self.initial(batch) if initial is None else initial
        active = write.nonzero(as_tuple=True)
        index = slots[active] - 1, active[0]
        sizes = (*self.state_shape, 1)
        packed = state.new_zeros(width, batch, sum(sizes))
        if len(active[0]):
            packed[index] = torch.cat(self._project(f.keys[active], f.values[active]), -1)
        # Only actual writes retain a learned fraction of the incoming state.
        # Padding and reset-only slots have unit retention, independent of beta.
        retention = None
        if hasattr(self, "alpha_logit") and len(active[0]):
            alpha = state.new_ones(width, batch, 1, 1)
            alpha[index] = self.alpha_logit.sigmoid()
            retention = alpha.unbind()
        clear = None
        if not _run.get().dense:
            clear = reset.new_zeros(width, batch, 1, 1)
            rows, times = reset.nonzero(as_tuple=True)
            clear[slots[rows, times] - 1, rows] = True

        # Padded slots have zero key and beta. No token loop, device scalar
        # extraction or data-dependent indexing inside the recurrence.
        states, updates = [state], []
        for i, factors in enumerate(packed.unbind()):
            if clear is not None:
                state = state.masked_fill(clear[i], 0)
            update = _delta(
                state, *factors.split(sizes, -1), prediction_scale=self.prediction_scale
            )
            # Prediction above always uses the state before write-time decay.
            if retention is not None:
                state = retention[i] * state
            state = state + update
            if trace or not memory_off:
                states.append(state)
            if trace:
                updates.append(update)
        check()
        reads = torch.zeros_like(f.queries)
        writes = history = None
        if trace or not memory_off:
            prefixes = torch.stack(states)
        if not memory_off:
            rows, times = query.nonzero(as_tuple=True)
            if len(rows):
                output = self.read(
                    prefixes[slots[rows, times], rows],
                    f.queries[rows, times],
                    f.ell[rows, times],
                    f.lag[rows, times],
                )
                if read_gain is not None:
                    output = output.float() * read_gain
                reads[rows, times] = output
        if trace:
            history = prefixes[slots, torch.arange(batch, device=write.device)[:, None]]
            writes = torch.zeros_like(history)
            if updates:
                writes[active] = torch.stack(updates)[index]
        return (writes, history, reads), state


class _DeltaBlock(_SharedBlock):
    def __init__(self, base, memory=DeltaMemory):
        super().__init__(base)
        self.memory = memory()

    def forward(self, x, f, write, query, valid, reset, past, traces, memory_off):
        # Reuse the local block, always computing a fresh read for this block.
        x, cache, _ = super().forward(
            x,
            f,
            write,
            query,
            valid,
            reset,
            past,
            traces,
            memory_off,
            self.memory,
            None,
            _run.get().check,
        )
        return x, cache


class DeltaModel(CGModel):
    """Use the native CG-K public interface and construct M0 projections in order."""

    def __init__(self, name, *, check=_noop):
        if name != "Delta":
            raise ValueError("expected Delta")
        super().__init__("T1", check=check)
        self.name = name
        self.variant = f"{NAMESPACE}/{name}"
        self.blocks = nn.ModuleList(_DeltaBlock(block) for block in self.blocks)
        check()
