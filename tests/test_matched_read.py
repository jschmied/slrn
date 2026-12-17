"""Check the query-key interaction before any rank reduction."""

import pytest
import torch
from torch.nn import functional as F

from slrn.spectral_state import make_memory


@pytest.mark.parametrize("bipolar", [True, False])
@torch.no_grad()
def test_single_write_with_decay_and_tied_key(bipolar):
    torch.manual_seed(7)
    memory = make_memory("D0")
    memory.W_gate.weight.zero_()
    # A single active input selects a column with deterministic signed logits.
    q = torch.ones(1, 256)
    signs = torch.arange(256) % 2 * 2 - 1
    value_signs = torch.arange(256) % 5 < 3
    value_signs = value_signs.float() * 2 - 1
    for first, second, sign in (
        (memory.U_k1, memory.U_k2, signs),
        (memory.U_v1, memory.U_v2, value_signs),
    ):
        first.weight.zero_()
        first.weight[0, 0] = 1
        second.weight.zero_()
        second.weight[:, 0] = sign * (32 if bipolar else torch.linspace(0.1, 1, 256))

    used = []
    for layer in (memory.U_k1, memory.U_k2):
        layer.register_forward_hook(lambda module, inputs, output: used.append(module.weight))
    state = memory.write(q[:, None], q[:, None], torch.ones(1, 1, dtype=torch.bool))[:, 0]
    for _ in range(13):
        state = memory.advance(state)
    result = memory.unprojected(state, q, torch.zeros(1, 3), torch.zeros(1, dtype=torch.long))
    assert len(used) == 4
    assert used[0] is used[2] is memory.U_k1.weight
    assert used[1] is used[3] is memory.U_k2.weight

    if bipolar:
        recovered = value_signs.float()
    else:
        amplitude = torch.tanh(torch.linspace(0.1, 1, 256) / (1 + 1e-6) ** 0.5)
        recovered = (signs * amplitude).square() * value_signs * amplitude
    expected = memory.a.repeat_interleave(16).pow(13) * recovered / 16
    torch.testing.assert_close(result[0] * 16, expected, rtol=2e-6, atol=1e-8)


@pytest.mark.parametrize("variant", ["A0", "D0", "D1", "D1-U", "D1-T-noalign"])
@torch.no_grad()
def test_each_query_masks_all_coordinates_before_projection(variant):
    torch.manual_seed(13)
    memory = make_memory(variant)
    q = torch.randn(2, 256)
    ell = torch.tensor([[1.0, 0.25, 0.78], [1.0, 0.375, 0.84]])
    lag = torch.tensor([128, 192])
    state = torch.ones(2, 16, 8, 2)
    x = F.rms_norm(q, (256,), eps=1e-6)
    key = torch.tanh(x @ memory.U_k1.weight.T @ memory.U_k2.weight.T)
    assert (key[0] != key[1]).all()
    if variant == "D1-U":
        expected = key / 16
    else:
        logits = torch.cat((x, ell), -1) @ memory.W_gate.weight.T
        expected = key * logits.softmax(-1).repeat_interleave(16, dim=-1)

    inputs = []
    memory.W_read_a.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    result = memory.read(state, q, ell, lag)
    torch.testing.assert_close(inputs[0], expected)
    torch.testing.assert_close(
        result, expected @ memory.W_read_a.weight.T @ memory.W_read_b.weight.T
    )

    # In A-K there is no public lag. A hypothetical private lag must have no effect.
    zeros = torch.zeros_like(ell)
    assert torch.equal(memory.read(state, q, zeros, lag), memory.read(state, q, zeros, lag.flip(0)))


@torch.no_grad()
def test_uniform_ablation_retains_d1_dynamics_and_projections():
    torch.manual_seed(47)
    reference = make_memory("D1", "P2")
    reference.W_gate.weight.zero_()
    torch.manual_seed(47)
    uniform = make_memory("D1-U", "P2")
    state = torch.randn_like(reference.initial(2))
    q = torch.randn(2, 256)
    args = (q, torch.zeros(2, 3), torch.zeros(2, dtype=torch.long))
    assert torch.equal(uniform.advance(state), reference.advance(state))
    assert torch.equal(uniform.read(state, *args), reference.read(state, *args))
