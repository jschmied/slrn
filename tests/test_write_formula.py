"""Section 2.4 writes, checked independently of the read and recurrence."""

import math

import pytest
import torch

from slrn.spectral_state import make_memory


@pytest.mark.parametrize("variant", ["A0", "D0", "D1", "D0-L", "D1-L", "L16-L"])
@torch.no_grad()
def test_bounded_write(variant):
    torch.manual_seed(17)
    memory = make_memory(variant)
    width = 16 if variant == "L16-L" else 256
    k, v = torch.randn(2, 2, 4, 256)
    k[0, 0] *= 1e-4  # make the fixed RMS epsilon observable
    mask = torch.tensor([[True, False, True, True], [False, True, False, True]])

    def factor(x, first, second):
        assert first.weight.shape == (32, 256)
        assert second.weight.shape == (width, 32)
        assert first.bias is second.bias is None
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        return torch.tanh((normalized @ first.weight.T) @ second.weight.T)

    a = factor(k, memory.U_k1, memory.U_k2)
    b = factor(v, memory.U_v1, memory.U_v2)
    expected = (a + b) / 32 if variant == "A0" else a * b / math.sqrt(width)
    if variant == "L16-L":
        expected = memory.b_d[:, None] * expected.unsqueeze(-2)
    else:
        expected = expected.reshape(2, 4, 16, 8, 2)

    writes = memory.write(k, v, mask)
    assert torch.equal(writes[mask], expected[mask])
    assert writes[~mask].count_nonzero() == 0
    assert (writes.flatten(2).norm(dim=-1) <= 1).all()


def test_shared_initialization_and_bit_identical_multiplicative_writes():
    k, v = torch.randn(2, 2, 512, 256, generator=torch.Generator().manual_seed(41))
    mask = torch.arange(512).expand(2, -1) % 3 == 0
    torch.manual_seed(11)
    reference = make_memory("D0")
    expected = reference.write(k, v, mask)
    for variant in ("A0", "D1", "D0-L", "D1-L", "D1-T-phase", "D1-T-noalign", "D1-U"):
        torch.manual_seed(11)
        memory = make_memory(variant, "P2")
        for name, weight in memory.named_parameters():
            assert torch.equal(weight, reference.get_parameter(name))
        if variant != "A0":
            assert torch.equal(memory.write(k, v, mask), expected)
