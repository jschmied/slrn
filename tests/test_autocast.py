"""BF16 projections must leave the recurrent computation in FP32."""

import pytest
import torch

from slrn.model import ToyModel, configurations
from slrn.scan_ref import scan


@pytest.mark.parametrize(
    "task,variant,permutation",
    [(task, v, p) for task in ("A-K", "A-T") for v, p in configurations(task)],
)
def test_bf16_autocast_with_fp32_state(task, variant, permutation):
    torch.manual_seed(11)
    model = ToyModel(variant, task, permutation)
    kind = torch.tensor([[1, 0, 1, 0, 2]])
    keys = torch.tensor([[7, 0, 5, 0, 7]])
    values = torch.tensor([[13, 0, 42, 0, 0]])
    lag = torch.tensor([[0, 0, 0, 0, 4]])
    traces = []
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, cache = model(kind, keys, values, lag, traces=traces)
    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()
    logits[0, -1].float().square().sum().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name

    if variant in ("T0", "T1"):
        assert not traces and all(c.state is None for c in cache)
        return
    valid = torch.ones_like(kind, dtype=torch.bool)
    for block, trace, saved in zip(model.blocks, traces, cache, strict=True):
        assert trace.writes.dtype == trace.states.dtype == saved.state.dtype == torch.float32
        assert trace.reads.dtype == trace.local.dtype == torch.float32
        assert trace.reads[0, -1].abs().max() > 0
        # A rounded transition can hide behind a subsequent FP32 addition.
        memory = block.memory
        reference = scan(memory.advance, memory.initial(1), trace.writes, valid, ~valid)
        assert torch.equal(trace.states, reference)
        assert torch.equal(saved.state, reference[:, -1])
