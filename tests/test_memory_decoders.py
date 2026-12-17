"""Public-offset reads against sums of individual analytical impulse responses."""

import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from slrn import filters
from slrn.spectral_state import make_memory


def _offsets(lag):
    delta = lag.float()
    return torch.stack((torch.ones_like(delta), delta / 512, delta.log1p() / math.log(513)), -1)


def _evolve(memory, writes):
    """Inject known impulses, keyed by distance back from the final position."""
    state = memory.initial(len(next(iter(writes.values()))))
    for age in range(max(writes), -1, -1):
        state = memory.advance(state)
        if age in writes:
            state = state + writes[age]
    return state


def _basis(memory, permutation, ages):
    a = torch.from_numpy(filters.decays())
    theta = torch.from_numpy(filters.angles(permutation)).reshape(16, 8)
    if memory.variant == "D0-L":
        theta = torch.zeros_like(theta)
    d = ages[..., None, None]
    return a[:, None] ** d * torch.exp(1j * theta * d)


def _coefficients(variant, permutation, lag):
    table = torch.from_numpy(filters.ridge_table(variant, permutation))
    return table[lag].reshape(-1, 16, 8)


@pytest.mark.parametrize("permutation", ["P1", "P2"])
@pytest.mark.parametrize("variant", ["D0-L", "D1-L"])
@torch.no_grad()
def test_ridge_conjugation_before_unbinding_for_complex_writes(variant, permutation):
    torch.manual_seed(19)
    memory = make_memory(variant, permutation)
    lag = torch.tensor([128, 144, 176, 208])
    writes = {d: torch.randn(4, 16, 8, 2) for d in (1, 17, 143, 144, 145, 208)}
    state = _evolve(memory, writes)
    c = _coefficients(variant, permutation, lag)
    signal = sum(
        _basis(memory, permutation, torch.tensor(d)) * torch.view_as_complex(w.double())
        for d, w in writes.items()
    )
    expected = c.conj() * signal
    actual = torch.view_as_complex(memory.aligned(state, lag)).to(torch.complex128)
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)
    if variant == "D1-L":
        theta = torch.from_numpy(filters.angles(permutation)).reshape(16, 8)
        extra = torch.exp(-1j * lag[:, None, None] * theta)
        assert not torch.allclose(actual, c * signal)
        assert not torch.allclose(actual, expected * extra)

    q = torch.randn(4, 256)
    x = F.rms_norm(q, (256,), eps=1e-6)
    key = torch.tanh(x @ memory.U_k1.weight.T @ memory.U_k2.weight.T)
    ell = _offsets(lag)
    gate = (torch.cat((x, ell), -1) @ memory.W_gate.weight.T).softmax(-1)
    weighted = torch.view_as_real(expected).flatten(1).float() * key * gate.repeat_interleave(16, 1)
    torch.testing.assert_close(
        memory.unprojected(state, q, ell, lag), weighted, rtol=4e-5, atol=5e-6
    )


@pytest.mark.parametrize("variant,permutation", [("D0-L", "P1"), ("D1-L", "P1"), ("D1-L", "P2")])
@torch.no_grad()
def test_uniform_gate_filter_at_target_neighbors_and_young_lags(variant, permutation):
    memory = make_memory(variant, permutation)
    memory.W_gate.weight.zero_()
    # Saturate the tied mask at +1 to observe the scalar filter response.
    memory.U_k1.weight.fill_(1)
    memory.U_k2.weight.fill_(1)
    ages = torch.tensor([0, 1, 7, 31, 175, 176, 177])
    lag = torch.full_like(ages, 176)
    state = memory.initial(len(ages))
    for age in range(177, -1, -1):
        state = memory.advance(state)
        state[ages == age, ..., 0] += 1
    q = torch.ones(len(ages), 256)
    weighted = memory.unprojected(state, q, _offsets(lag), lag)
    h = torch.view_as_complex(weighted.reshape(-1, 16, 8, 2)).sum(1)
    expected = (
        _coefficients(variant, permutation, lag).conj() * _basis(memory, permutation, ages)
    ).mean(1)
    torch.testing.assert_close(h.to(torch.complex128), expected, rtol=3e-5, atol=3e-6)


@pytest.mark.parametrize("permutation", ["P1", "P2"])
@torch.no_grad()
def test_plain_phase_alignment_and_relative_phase(permutation):
    phase = make_memory("D1-T-phase", permutation)
    noalign = make_memory("D1-T-noalign", permutation)
    real = make_memory("D0")
    theta = torch.from_numpy(filters.angles(permutation)).reshape(16, 8)
    rng = torch.Generator().manual_seed(84)
    first, second = torch.randn(2, 3, 16, 8, 2, generator=rng)
    lag = torch.tensor([8, 144, 224])
    single = {int(d): first * (lag == d)[:, None, None, None] for d in lag}
    # Check individual coordinates at the physical write bound, then use
    # larger impulses for the complex relative-phase comparison.
    bounded = {d: F.normalize(w.flatten(1), dim=1).reshape_as(w) for d, w in single.items()}
    aligned = phase.aligned(_evolve(phase, bounded), lag)
    torch.testing.assert_close(aligned, _evolve(real, bounded), rtol=3e-5, atol=1e-5)

    state = _evolve(phase, single)
    on_target = torch.view_as_complex(phase.aligned(state, lag))
    torch.testing.assert_close(
        on_target, torch.view_as_complex(_evolve(real, single)), rtol=3e-5, atol=1e-5
    )
    assert torch.equal(noalign.aligned(state, lag), state)

    wrong = lag + 1
    shifted = torch.view_as_complex(phase.aligned(state, wrong))
    expected = torch.view_as_complex(first.double()) * _basis(phase, permutation, lag)
    expected *= torch.exp(-1j * theta * wrong[:, None, None])
    torch.testing.assert_close(shifted.to(torch.complex128), expected, rtol=3e-5, atol=1e-5)
    assert not torch.allclose(shifted, on_target)

    both = _evolve(phase, {**single, 3: second})
    expected = torch.view_as_complex(first.double()) * _basis(
        phase, permutation, lag
    ) + torch.view_as_complex(second.double()) * _basis(phase, permutation, torch.tensor(3))
    expected *= torch.exp(-1j * theta * lag[:, None, None])
    actual = torch.view_as_complex(phase.aligned(both, lag))
    torch.testing.assert_close(actual.to(torch.complex128), expected, rtol=3e-5, atol=1e-5)
    phase.theta.zero_()
    assert torch.equal(phase.aligned(both, lag), both)


@pytest.mark.parametrize("ages", [(176,), (1, 31, 144, 176, 208, 385)])
@torch.no_grad()
def test_legendre_single_and_multiple_writes_against_analytical_sum(ages):
    torch.manual_seed(23)
    memory = make_memory("L16-L")
    lag = torch.tensor([176, 144, 208]) if len(ages) > 1 else torch.tensor([176])
    ell = _offsets(lag)
    batch = len(lag)
    q = torch.randn(batch, 256)  # the same TIME feature at every write and query
    k = q[:, None].expand(batch, 512, 256)
    values = torch.randn_like(k)
    mask = torch.zeros(batch, 512, dtype=torch.bool)
    positions = [511 - d for d in ages]
    mask[:, positions] = True
    writes = memory.write(k, values, mask)
    assert writes[~mask].count_nonzero() == 0  # includes the query at t=511
    state = memory.initial(batch)
    for write in writes.unbind(1):
        state = memory.advance(state) + write

    normalized = F.rms_norm(q, (256,), eps=1e-6)
    a = torch.tanh(normalized @ memory.U_k1.weight.T @ memory.U_k2.weight.T)
    value = F.rms_norm(values[:, positions], (256,), eps=1e-6)
    b = torch.tanh(value @ memory.U_v1.weight.T @ memory.U_v2.weight.T)
    payload = a[:, None] * b / 4
    A, impulse = filters.ldn()
    basis = np.stack([np.linalg.matrix_power(A, d) @ impulse for d in ages])
    expected = torch.from_numpy(basis.T) @ payload.double()
    torch.testing.assert_close(state.double(), expected, rtol=3e-5, atol=5e-7)

    c = torch.from_numpy(filters.ridge_table("L16-L"))[lag]
    gate = (torch.cat((normalized, ell), -1) @ memory.W_gate.weight.T).softmax(-1)
    weighted = expected * c[..., None] * a[:, None, :] * gate[..., None]
    result = memory.unprojected(state, q, ell, lag)
    torch.testing.assert_close(result, weighted.flatten(1).float(), rtol=5e-5, atol=1e-7)
    projected = weighted.flatten(1).float() @ memory.W_read_a.weight.T @ memory.W_read_b.weight.T
    torch.testing.assert_close(memory.read(state, q, ell, lag), projected, rtol=5e-5, atol=1e-7)
