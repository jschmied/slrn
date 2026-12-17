"""Outer-product retrieval, row damping and the random-key estimate in §2.5."""

import math

import pytest
import torch
from torch.nn import functional as F

from slrn.spectral_state import make_memory


def _coordinate_memory():
    memory = make_memory("M0")
    with torch.no_grad():
        memory.W_key.weight.copy_(torch.eye(16, 256))
        memory.W_value.weight.copy_(torch.eye(16, 256))
    return memory


@pytest.mark.parametrize("pairs", [2, 16])
@torch.no_grad()
def test_orthogonal_keys_retrieve_exact_associations(pairs):
    memory = _coordinate_memory()
    keys = torch.eye(pairs, 256)
    values = torch.randn(pairs, 256, generator=torch.Generator().manual_seed(46))
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
    expected = normalized[:, :16].tanh() / 4
    indices = torch.arange(pairs)
    for order in (indices, indices.roll(1)):
        writes = memory.write(
            keys[None], values[order][None], torch.ones(1, pairs, dtype=torch.bool)
        )
        state = writes.sum(1).expand(pairs, -1, -1)
        args = (state, keys, torch.zeros(pairs, 3), torch.zeros(pairs, dtype=torch.long))
        assert torch.equal(memory.unprojected(*args), expected[order])
        assert torch.equal(memory.read(*args), expected[order] @ memory.W_out.weight.T)


@torch.no_grad()
def test_random_key_read_is_sum_of_dot_product_weighted_values():
    torch.manual_seed(29)
    memory = make_memory("M0")
    k, v = torch.randn(2, 3, 11, 256)
    mask = torch.rand(3, 11) > 0.25
    mask[:, 0] = True
    keys = F.normalize(F.rms_norm(k, (256,), eps=1e-6) @ memory.W_key.weight.T, dim=-1, eps=1e-6)
    values = torch.tanh(F.rms_norm(v, (256,), eps=1e-6) @ memory.W_value.weight.T) / 4
    weights = (keys[:, :1] * keys).sum(-1) * mask
    expected = (values * weights.unsqueeze(-1)).sum(1)

    writes = memory.write(k, v, mask)
    assert writes[~mask].count_nonzero() == 0
    assert (writes.flatten(2).norm(dim=-1) <= 1).all()
    result = memory.unprojected(
        writes.sum(1), k[:, 0], torch.randn(3, 3), torch.tensor([8, 24, 31])
    )
    torch.testing.assert_close(result, expected, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("pairs", [4, 8, 16, 32])
@torch.no_grad()
def test_random_isotropic_key_rms_crosstalk(pairs):
    # Identity projections preserve independent isotropic key directions.
    # Bipolar values give equal signal energy in each independent trial.
    memory = _coordinate_memory()
    rng = torch.Generator().manual_seed(196 + pairs)
    trials = 1024
    keys = torch.randn(trials, pairs, 16, generator=rng)
    signs = torch.randint(0, 2, keys.shape, generator=rng).float() * 2 - 1
    k, v = F.pad(keys, (0, 240)), F.pad(signs, (0, 240))
    writes = memory.write(k, v, torch.ones(trials, pairs, dtype=torch.bool))
    result = memory.unprojected(
        writes.sum(1), k[:, 0], torch.zeros(trials, 3), torch.zeros(trials, dtype=torch.long)
    )
    signal = signs[:, 0] * (math.tanh(1 / math.sqrt(1 / 16 + 1e-6)) / 4)
    ratio = (result - signal).norm() / signal.norm()
    assert ratio.item() == pytest.approx(math.sqrt((pairs - 1) / 16), rel=0.05)


@torch.no_grad()
def test_matrix_controls_differ_only_in_row_decay():
    torch.manual_seed(11)
    plain = make_memory("M0")
    torch.manual_seed(11)
    damped = make_memory("M0-d")
    for name, param in plain.named_parameters():
        assert torch.equal(param, damped.get_parameter(name))
    assert torch.equal(plain.initial(2), damped.initial(2))
    k, v = torch.randn(2, 2, 5, 256)
    mask = torch.tensor([[True, True, False, False, True], [False, True, True, False, False]])
    writes = plain.write(k, v, mask)
    assert torch.equal(writes, damped.write(k, v, mask))
    previous = torch.randn_like(plain.initial(2))
    vector = make_memory("D0")
    expected = vector.advance(previous.reshape(2, 16, 8, 2)).reshape_as(previous)
    assert torch.equal(damped.advance(previous), expected)
    damped.a_row.fill_(1)
    state = previous
    for write in writes.unbind(1):
        reference = state + write
        assert torch.equal(plain.advance(state) + write, reference)
        state = damped.advance(state) + write
        assert torch.equal(state, reference)
