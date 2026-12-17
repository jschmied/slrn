"""Normal equations, coefficient layout and analytical complex reads."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from eval.filters import responses
from slrn import filters


@pytest.mark.parametrize(
    "variant,perm",
    [
        ("D0-L", "P1"),
        ("D1-L", "P1"),
        ("D1-L", "P2"),
        ("L16-L", "P1"),
    ],
)
def test_normal_equations_and_entire_rms_table(variant, perm):
    grid = filters.basis(variant, perm)
    gram, penalty = filters.ridge_system(grid)
    raw = filters.solve_ridge(grid)
    assert grid.shape == (16, 512)
    assert raw.dtype == grid.dtype == (np.float64 if variant == "L16-L" else np.complex128)
    assert_allclose(gram, grid @ grid.conj().T)
    assert_allclose(penalty, 1e-3 * np.linalg.norm(grid) ** 2 / 16, rtol=2e-15)
    system = gram + penalty * np.eye(16)
    assert_allclose(system @ raw.T, grid, atol=2e-13, rtol=0)
    # Check the residual in the original tap objective independently.
    residual = grid.conj().T @ raw.T - np.eye(512)
    assert_allclose(grid @ residual, -penalty * raw.T, atol=3e-13, rtol=0)

    table = filters.ridge_table(variant, perm)
    assert table.dtype == grid.dtype
    assert np.isfinite(table).all()
    assert np.max(np.abs(table)) <= 4
    assert_allclose(np.mean(np.abs(table) ** 2, axis=1), 1, atol=2e-15, rtol=0)
    expected = raw * (4 / np.linalg.norm(raw, axis=1, keepdims=True))
    if variant != "L16-L":
        expected = np.repeat(expected, 8, axis=1)
    assert_allclose(table, expected, atol=2e-15, rtol=2e-15)


def test_same_spectral_penalty_and_zero_angle_parity(monkeypatch):
    real = filters.ridge_table("D0-L")
    assert_array_equal(real.imag, 0)
    _, penalty = filters.ridge_system(filters.basis("D0-L"))
    for perm in ("P1", "P2"):
        _, rotated = filters.ridge_system(filters.basis("D1-L", perm))
        assert_allclose(rotated, penalty, rtol=1e-15)

    monkeypatch.setattr(filters, "mode_angles", lambda permutation: np.zeros(16))
    assert_array_equal(filters.ridge_table("D1-L"), real)
    assert_array_equal(filters.mode_table("D1-T-phase"), 1)
    # A real multiplier commutes with independent real/imaginary key masks.
    pair = np.array([3.0, -2.0])
    mask = np.array([-0.5, 0.25])
    scale = real.real[..., None]
    assert_array_equal((pair * mask) * scale, (pair * scale) * mask)


@pytest.mark.parametrize("variant", ["D0-L", "D1-L"])
@pytest.mark.parametrize("perm", ["P1", "P2"])
def test_known_complex_writes_and_uniform_response(variant, perm):
    lag = 177
    ages = np.array([lag + 1, lag, lag - 1, 31, 2, 1])
    theta = filters.angles(perm) if variant == "D1-L" else np.zeros(128)
    decay = np.repeat(filters.decays(), 8)
    c = filters.ridge_table(variant, perm)[lag]
    rng = np.random.default_rng(42)
    writes = rng.normal(size=(6, 128)) + 1j * rng.normal(size=(6, 128))

    # Unroll from oldest write through the non-writing query position.
    state = np.zeros(128, dtype=np.complex128)
    step = decay * np.exp(1j * theta)
    for age in range(ages.max(), -1, -1):
        state *= step
        state += writes[ages == age].sum(axis=0)
    impulse = decay ** ages[:, None] * np.exp(1j * ages[:, None] * theta)
    expected = (c.conj() * impulse * writes).sum(axis=0)
    assert_allclose(c.conj() * state, expected, atol=2e-13, rtol=2e-13)
    curve = responses(variant, perm)[lag]
    assert_allclose(curve[ages], (impulse * c.conj()).mean(axis=1), atol=2e-15)
    if variant == "D1-L":
        assert not np.allclose(c * state, expected)
        assert not np.allclose(c.conj() * state * np.exp(-1j * theta * lag), expected)


def test_only_registered_filters_and_factors():
    with pytest.raises(ValueError):
        filters.ridge_table("D1-T-phase")
    with pytest.raises(ValueError):
        filters.ridge_table("D1")
    with pytest.raises(ValueError):
        filters.angles("P3")
