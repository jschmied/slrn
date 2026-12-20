"""Frozen full-load A-K intervention. All writes precede all reads."""

from contextlib import contextmanager
from types import SimpleNamespace

import torch

from slrn.delta_model import _delta
from slrn.split_run import MODES
from slrn.sweep_model import SweepDelta


def _banks(memory, key, value, beta, reset=None):
    """Packed factors [writes, batch, channels]. No prefix tensor is needed."""
    full = add = half = memory.initial(key.shape[1])
    for i, (k, v, b) in enumerate(zip(key, value, beta, strict=True)):
        if reset is not None:
            clear = reset[i, :, None, None]
            full, add, half = (s.masked_fill(clear, 0) for s in (full, add, half))
        full = full + _delta(full, k, v, b)
        add = add + (b * k).unsqueeze(-1) * v.unsqueeze(-2)
        half = half + _delta(half, k, v, b, prediction_scale=0.5)
    return {
        "full": full,
        "add": add,
        "half": half,
        "left": torch.cat((add[:, :, :8], full[:, :, 8:]), -1),
        "right": torch.cat((full[:, :, :8], add[:, :, 8:]), -1),
    }


class _Replay:
    """One block, one batch. Cache original and edited states separately."""

    def __init__(self, memory, load):
        self.memory = memory
        self.original = memory.forward
        self.load = load
        self.states = []
        self.calls = 0

    def __call__(
        self, f, write, query, reset, initial, memory_off, trace, check, *, read_gain=None
    ):
        if initial is not None or memory_off:
            # Native padding check and shared memory-off controls.
            return self.original(
                f, write, query, reset, initial, memory_off, trace, check, read_gain=read_gain
            )
        if trace or read_gain is None or reset.any() or self.calls >= 2 * len(MODES):
            raise ValueError("unexpected frozen split invocation")
        check()
        mode, side = divmod(self.calls, 2)
        self.calls += 1
        if mode == 0:
            if not ((write.sum(1) == self.load) & (query.sum(1) == 8)).all():
                raise ValueError("invalid split load")
            active = write.nonzero(as_tuple=True)
            selected = query.nonzero(as_tuple=True)
            if not (
                active[1].reshape(len(write), -1)[:, -1] < selected[1].reshape(len(write), -1)[:, 0]
            ).all():
                raise ValueError("split requires every write before every query")
            k, v, b = self.memory._project(f.keys[active], f.values[active])

            def pack(x):
                return x.reshape(len(write), self.load, -1).transpose(0, 1).contiguous()

            states = _banks(self.memory, pack(k), pack(v), pack(b))
            q = self.memory._key(f.queries[selected])
            self.states.append((states, q, selected))
        states, q, selected = self.states[side]
        state = states[MODES[mode]]
        raw = (q.unsqueeze(1) @ state[selected[0]]).squeeze(1)
        reads = torch.zeros_like(f.queries)
        reads[selected] = self.memory.W_out(raw).float() * read_gain
        return (None, None, reads), state


@contextmanager
def splice(model, load):
    """The caller scores each mode in order on one fixed input/edit pair."""
    if not torch.is_inference_mode_enabled() or model.training or len(model.blocks) != 2:
        raise ValueError("frozen split requires inference mode")
    replacements = []
    try:
        for block in model.blocks:
            m = block.memory
            if (
                type(m) is not SweepDelta
                or "forward" in vars(m)
                or m.prediction_scale != 1.0
                or hasattr(m, "alpha_logit")
                or m.state_shape not in ((32, 16), (64, 16))
            ):
                raise ValueError("unexpected split memory")
            replacement = _Replay(m, load)
            m.forward = replacement
            replacements.append(replacement)
        yield
        if any(r.calls != 2 * len(MODES) for r in replacements):
            raise ValueError("incomplete split replay")
    finally:
        for r in replacements:
            del r.memory.forward


@torch.inference_mode()
def parity(memory, check):
    """Compare splices to an independent serial update, including repeated keys."""
    device = memory.W_key.weight.device
    x = torch.linspace(-1, 1, 256, device=device).expand(2, 5, 256).clone()
    x[:, 3] = x[:, 3].roll(81, -1)
    write = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], device=device, dtype=torch.bool)
    reset = torch.zeros_like(write)
    reset[0, 2] = True
    f = SimpleNamespace(keys=x, values=x, queries=x)
    _, native = memory(f, write, torch.zeros_like(write), reset, None, True, False, check)
    k, v, b = memory._project(x[write], x[write])

    def packed(y):
        z = y.new_zeros(*write.shape, y.shape[-1])
        z[write] = y
        return z.transpose(0, 1)

    factors = tuple(map(packed, (k, v, b)))
    scales = {
        "full": [1.0] * 16,
        "add": [0.0] * 16,
        "half": [0.5] * 16,
        "left": [0.0] * 8 + [1.0] * 8,
        "right": [1.0] * 8 + [0.0] * 8,
    }
    serial = {name: memory.initial(2) for name in MODES}
    for i in range(5):
        check()
        states = _banks(memory, *(p[: i + 1] for p in factors), reset.T[: i + 1])
        key, val, gate = memory._project(x[:, i], x[:, i])
        for name, scale in scales.items():
            prev = serial[name].masked_fill(reset[:, i, None, None], 0)
            pred = (prev * key[:, :, None]).sum(1)
            err = val - pred * val.new_tensor(scale)
            update = gate[:, :, None] * key[:, :, None] * err[:, None, :]
            serial[name] = prev + update.masked_fill(~write[:, i, None, None], 0)
            torch.testing.assert_close(states[name], serial[name], atol=1e-6, rtol=1e-5)
        if i in (0, 2) and any(not torch.equal(z[0], states["full"][0]) for z in states.values()):
            raise ValueError("first-write mismatch")
        if i == 1 and torch.equal(states["full"], states["add"]):
            raise ValueError("repeated-key intervention inactive")
    torch.testing.assert_close(states["full"], native, atol=1e-6, rtol=1e-5)
    return True
