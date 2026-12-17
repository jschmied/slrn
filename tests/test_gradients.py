import pytest
import torch

from slrn.model import ToyModel
from slrn.scan_ref import scan
from slrn.spectral_state import make_memory


@pytest.mark.parametrize("variant", ["A0", "D0", "D1", "D0-L", "D1-L", "L16-L", "M0", "M0-d"])
def test_directional_gradients(variant):
    torch.manual_seed(11)
    m = make_memory(variant).double()
    x, directions = torch.randn(2, 3, 1, 4, 256, dtype=torch.float64)
    valid = torch.ones(1, 4, dtype=torch.bool)
    write = torch.tensor([[True, False, True, False]])

    def output(coefficients):
        k, v, q = x + directions * coefficients.view(3, 1, 1, 1)
        writes = m.write(k, v, write)
        state = scan(m.advance, m.initial(1), writes, valid, ~valid)[:, -1]
        return m.read(state, q[:, -1], k.new_zeros(1, 3), torch.tensor([3]))

    offsets = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(output, (offsets,), rtol=1e-3, atol=1e-5, fast_mode=True)


def test_fp32_backward_through_attention_and_scan():
    torch.manual_seed(11)
    model = ToyModel("D1-L", "A-T")
    events = torch.tensor([[1, 0, 2]])
    logits, _ = model(events, events, events, events)
    logits[0, -1].square().sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().max() > 0, name
