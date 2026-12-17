"""Independent continuous-time reference and shared-input L16-L reads."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

from eval.filters import responses
from slrn.filters import basis, ldn, ridge_table


def test_ldn_zoh_and_full_impulse_grid():
    # Build the unscaled LMU, then change coordinates by diag(1/sqrt(2i+1)).
    i = np.arange(16)
    scales = np.sqrt(2 * i + 1)
    a = (
        np.array([[(2 * r + 1) * (-1 if r < c else (-1) ** (r - c + 1)) for c in i] for r in i])
        / 512
    )
    b = (2 * i + 1) * (-1.0) ** i / 512
    e = expm(a)
    expected_a = e * scales[None, :] / scales[:, None]
    # Integral of exp(A t) b from 0 to 1 without an augmented exponential.
    expected_b = np.linalg.solve(a, (e - np.eye(16)) @ b) / scales
    expected_b /= np.linalg.norm(expected_b)

    transition, impulse = ldn()
    assert transition.shape == (16, 16) and impulse.shape == (16,)
    assert transition.dtype == impulse.dtype == np.float64
    assert_allclose(transition, expected_a, atol=1e-15, rtol=1e-14)
    assert_allclose(impulse, expected_b, atol=2e-13, rtol=0)
    assert_allclose(np.linalg.norm(impulse), 1, rtol=1e-15)
    radius = np.max(np.abs(np.linalg.eigvals(transition)))
    assert radius < 1 and radius == pytest.approx(0.9874, abs=5e-5)
    reference = np.column_stack(
        [np.linalg.matrix_power(expected_a, d) @ expected_b for d in range(512)]
    )
    grid = basis("L16-L")
    assert_allclose(grid, reference, atol=2e-13, rtol=0)
    assert_allclose(np.linalg.cond(grid @ grid.T), 114.7, atol=0.05)
    assert np.isrealobj(responses("L16-L"))

    step = transition.astype(np.float32)
    assert np.max(np.abs(np.linalg.eigvals(step))) < 1
    state = impulse.astype(np.float32)
    actual = np.empty_like(grid, dtype=np.float32)
    for d in range(512):
        actual[:, d] = state
        state = step @ state
    assert_allclose(actual, grid, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("ages", [(176,), (321, 177, 176, 175, 1)])
def test_shared_payload_impulses_and_normalized_read(ages):
    transition, impulse = ldn()
    rng = np.random.default_rng(119)
    payloads = {d: rng.choice([-1.0, 1.0], 16) / 4 for d in ages}
    state = np.zeros((16, 16))
    for age in range(max(ages), -1, -1):
        state = transition @ state
        if age in payloads:
            write = np.outer(impulse, payloads[age])
            assert np.linalg.norm(write) <= 1 + 1e-15
            state += write
    c = ridge_table("L16-L")[176]
    actual = (state * c[:, None]).mean(axis=0)
    curve = responses("L16-L")[176]
    expected = sum(curve[d] * payload for d, payload in payloads.items())
    assert_allclose(actual, expected, atol=1e-15, rtol=1e-13)
    assert state.astype(np.float32).nbytes == 1024
    assert (transition.size + impulse.size) * 4 == 1088
    assert ridge_table("L16-L").astype(np.float32).nbytes == 32768
