import pytest
import torch

from eval.stability import stress
from slrn.model import ToyModel

VARIANTS = ("A0", "D0", "D1", "D0-L", "D1-L", "L16-L", "M0", "M0-d")


@pytest.mark.parametrize("variant", VARIANTS)
@torch.no_grad()
def test_one_commit_per_valid_position(variant):
    torch.manual_seed(11)
    model = ToyModel(variant, "A-T" if variant.endswith("-L") else "A-K")
    kind = torch.tensor([[1, 0, 2, 1, 1, 2]])
    valid = torch.tensor([[True, True, True, False, True, True]])
    reset = torch.tensor([[False, False, False, True, True, False]])
    traces = []
    _, cache = model(kind, kind, kind + 1, kind, valid=valid, reset=reset, traces=traces)
    for block, tr, saved in zip(model.blocks, traces, cache, strict=True):
        m = block.memory
        w = tr.writes[:, 0]
        assert w.norm() > 0
        second = tr.writes[:, 4]
        torch.testing.assert_close(second, w, atol=1e-7, rtol=1e-6)
        assert not tr.writes[:, [1, 2, 3, 5]].any()
        once = m.advance(w)
        twice = m.advance(once)
        torch.testing.assert_close(
            tr.states,
            torch.stack((w, once, twice, twice, second, m.advance(second)), dim=1),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(saved.state, m.advance(second), atol=0, rtol=0)
        assert saved.state.dtype == torch.float32
        assert saved.state.numel() * saved.state.element_size() == 1024
        assert saved.state.untyped_storage().nbytes() == 1024


@pytest.mark.parametrize("variant", VARIANTS)
def test_bounded_long_recurrence(variant):
    stats = stress(variant)
    assert 0 < stats["peak_write"] <= 1.000001
    assert 0 < stats["final_state"] <= stats["peak_state"]
    if not variant.startswith("M"):
        # A saturated softmax is a regression for this fixed seed and input cycle.
        assert stats["fraction_max_ge_099"] == 0, stats
