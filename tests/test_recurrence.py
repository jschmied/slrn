"""One-step temporal operators, their unrolled responses and state budgets."""

import numpy as np
import pytest
import torch

from slrn import filters
from slrn.spectral_state import make_memory


@pytest.mark.parametrize(
    "variant",
    [
        "A0",
        "D0",
        "D1",
        "D0-L",
        "D1-L",
        "D1-U",
        "D1-T-phase",
        "D1-T-noalign",
        "L16-L",
        "M0",
        "M0-d",
    ],
)
def test_dynamic_state_budget_and_independent_initialization(variant):
    memory = make_memory(variant)
    state = memory.initial(3)
    shape = (16, 16) if variant in ("L16-L", "M0", "M0-d") else (16, 8, 2)
    assert state.shape == (3, *shape)
    assert state.device == next(memory.parameters()).device
    assert state.dtype == torch.float32
    assert state.untyped_storage().nbytes() == 3 * 1024
    assert state.count_nonzero() == 0
    state[1].fill_(1)
    advanced = memory.advance(state)
    assert advanced[[0, 2]].count_nonzero() == 0
    assert memory.initial(3).count_nonzero() == 0
    assert memory.double().initial(1).dtype == torch.float64


@pytest.mark.parametrize("permutation", ["P1", "P2"])
def test_undamped_rotation_preserves_every_pair_over_1000_steps(permutation):
    memory = make_memory("D1", permutation)
    memory.a.fill_(1)
    state = torch.randn(2, 16, 8, 2, generator=torch.Generator().manual_seed(202))
    initial = state.norm(dim=-1)
    for _ in range(1000):
        state = memory.advance(state)
    torch.testing.assert_close(state.norm(dim=-1), initial, rtol=1e-3, atol=0)


def test_half_life_curve_in_fp32():
    memory = make_memory("D0")
    half_lives = torch.logspace(2, 12, 16, base=2, dtype=torch.float64)
    assert memory.a.dtype == torch.float32
    assert (memory.a < 1).all()
    state = torch.ones_like(memory.initial(1))
    for step in range(1, 4097):
        state = memory.advance(state)
        if step in (1, 4, 16, 64, 256, 1024, 4096):
            expected = 2 ** (-step / half_lives)
            active = expected > 1e-5
            actual = state[0, active].double()
            torch.testing.assert_close(
                actual, expected[active, None, None].expand_as(actual), rtol=1e-4, atol=0
            )


@pytest.mark.parametrize("plain, rotating", [("D0", "D1"), ("D0-L", "D1-L")])
@torch.no_grad()
def test_zero_theta_parity_including_decoder(monkeypatch, plain, rotating):
    # Change only the physical frequency grid, before the ridge solve.
    real = make_memory(plain)
    monkeypatch.setattr(filters, "mode_angles", lambda permutation: np.zeros(16))
    zero = make_memory(rotating)
    zero.load_state_dict(real.state_dict(), strict=True)
    assert real.state_shape == zero.state_shape
    assert real.W_gate.weight.shape == zero.W_gate.weight.shape == (16, 259)
    if plain == "D0-L":
        assert zero.ridge[..., 1].count_nonzero() == 0
        assert torch.equal(zero.ridge, real.ridge)
    q = torch.randn(3, 256)
    ell, lag = torch.randn(3, 3), torch.tensor([8, 176, 511])
    state = torch.randn_like(real.initial(3))
    assert torch.equal(zero.advance(state), real.advance(state))
    assert torch.equal(zero.read(state, q, ell, lag), real.read(state, q, ell, lag))
    mask = torch.randn_like(state)
    torch.testing.assert_close(zero.aligned(state * mask, lag), zero.aligned(state, lag) * mask)


def test_legendre_fp32_impulse_and_static_costs():
    memory = make_memory("L16-L")
    spectral = make_memory("D1-L")
    assert memory.U_k2.out_features == memory.U_v2.out_features == 16
    assert sum(p.numel() for p in memory.parameters()) == 37936
    assert sum(p.numel() for p in spectral.parameters()) == 37936 + 15360
    assert sum(b.nbytes for b in memory.buffers()) == 1088 + 512 * 16 * 4
    assert spectral.ridge.nbytes == 512 * 16 * 2 * 4

    A, b = filters.ldn()
    assert np.max(np.abs(np.linalg.eigvals(A))) < 1
    torch.testing.assert_close(memory.b_d.norm(), torch.tensor(1.0))
    state = memory.b_d[:, None].expand(16, 16).unsqueeze(0)
    for _ in range(512):
        expected = torch.tensor(b, dtype=torch.float32)[:, None].expand(16, 16)
        torch.testing.assert_close(state[0], expected, atol=2e-6, rtol=2e-5)
        state = memory.advance(state)
        b = A @ b


@torch.no_grad()
def test_legendre_padding_and_reset_in_mixed_batch():
    from slrn.scan_ref import scan

    memory = make_memory("L16-L")
    valid = torch.tensor([[True, True, False, False], [True, True, True, True]])
    reset = torch.tensor([[False] * 4, [False, False, True, False]])
    write = torch.tensor([[True, False, False, False], [True, False, True, False]])
    k, v = torch.randn(2, 2, 4, 256)
    writes = memory.write(k, v, write)
    states = scan(memory.advance, memory.initial(2), writes, valid, reset)
    assert torch.equal(states[0, 3], states[0, 1])
    assert torch.equal(states[1, 2], writes[1, 2])
    torch.testing.assert_close(states[1, 3], memory.A_d @ writes[1, 2])
