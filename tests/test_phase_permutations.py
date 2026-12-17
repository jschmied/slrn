"""Fixed frequency assignments, plain phase, and frozen FP64 curves."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from eval.filter_fixture import fixture_bytes
from eval.filters import FILTERS, archive, responses
from slrn.filters import angles, basis, decays, mode_table

FIXTURE = Path(__file__).parent / "fixtures" / "filters.npz"


@pytest.mark.parametrize(
    "permutation,seed,indices",
    [
        ("P1", 314159, [10, 15, 9, 12, 3, 4, 14, 2, 6, 13, 5, 8, 11, 1, 0, 7]),
        ("P2", 271828, [5, 8, 10, 1, 15, 4, 3, 12, 13, 6, 0, 2, 9, 11, 7, 14]),
    ],
)
def test_canonical_assignment_and_rotation(permutation, seed, indices):
    assert_array_equal(np.random.default_rng(seed).permutation(16), indices)
    periods = np.geomspace(4, 4096, 16)
    theta = 2 * np.pi / periods[indices]
    assert_array_equal(angles(permutation), np.repeat(theta, 8))
    assert not np.array_equal(theta, 2 * np.pi / periods[np.argsort(indices)])
    age = 19
    phase = age * theta
    grid = basis("D1-L", permutation)
    z = grid[:, age] * (2 - 3j)
    amplitude = 2.0 ** (-age / periods)
    assert_allclose(z.real, amplitude * (2 * np.cos(phase) + 3 * np.sin(phase)), atol=1e-14)
    assert_allclose(z.imag, amplitude * (2 * np.sin(phase) - 3 * np.cos(phase)), atol=1e-14)


def test_half_lives_and_default_assignment():
    assert_array_equal(angles(), angles("P1"))
    a = decays()
    assert a.dtype == np.float64 and a.shape == (16,)
    assert_allclose(a ** np.geomspace(4, 4096, 16), 0.5, atol=2e-13, rtol=0)
    fp32 = a.astype(np.float32)
    assert np.all(fp32 < 1)
    for lag in (1, 4, 32, 512, 4096):
        reference = 2.0 ** (-lag / np.geomspace(4, 4096, 16))
        mask = reference > 1e-5
        assert_allclose(fp32[mask] ** lag, reference[mask], rtol=1e-4)


@pytest.mark.parametrize("perm", ["P1", "P2"])
def test_plain_phase_alignment_and_wrong_offset(perm):
    theta = angles(perm)[::8]
    table = mode_table("D1-T-phase", perm)
    assert_allclose(np.abs(table), 1, rtol=5e-16)
    target = 176
    first = (2 - 3j) * basis("D1-T-phase", perm)[:, target]
    expected = (2 - 3j) * decays() ** target
    assert_allclose(table[target].conj() * first, expected, atol=1e-15)
    assert_allclose(table[target - 1].conj() * first, expected * np.exp(1j * theta), atol=3e-14)
    second = (1 + 4j) * basis("D1-T-phase", perm)[:, 31]
    expected += (1 + 4j) * decays() ** 31 * np.exp(1j * (31 - target) * theta)
    assert_allclose(table[target].conj() * (first + second), expected, atol=5e-14)
    assert_allclose(
        responses("D1-T-phase", perm).diagonal(), basis("D0-L").mean(axis=0), atol=1e-15, rtol=0
    )


def test_entire_archived_curves_and_metrics():
    # The compact fixture freezes direct-solve coefficients for all 11 query
    # lags plus direct h probes, instead of checking in large dense matrices.
    data = archive()
    assert len(FILTERS) == 6
    for factor in ("P1", "P2"):
        periods = np.geomspace(4, 4096, 16)[data[f"{factor}/permutation"]]
        assert_array_equal(data[f"{factor}/angles"], 2 * np.pi / periods)
    with np.load(FIXTURE) as ref:
        targets = ref["targets"]
        for name, (variant, perm) in FILTERS.items():
            h = data[f"{name}/h"]
            assert h.shape == (512, 512)
            assert h.dtype == (np.float64 if variant == "L16-L" else np.complex128)
            frozen = ref[f"{name}/weights"]
            assert_allclose(mode_table(variant, perm)[targets], frozen, atol=2e-11, rtol=0)
            expected = frozen.conj() @ basis(variant, perm) / 16
            assert_allclose(h[targets], expected, atol=1e-12, rtol=0)
            assert_allclose(
                h[np.ix_(targets, ref["samples"])], ref[f"{name}/samples"], atol=1e-12, rtol=0
            )
            assert_allclose(
                data[f"{name}/cond_regularized"], ref[f"{name}/cond_regularized"], rtol=1e-11
            )
            assert data[f"{name}/cond"] > data[f"{name}/cond_regularized"]
            prefix = f"{name}/diagnostics/"
            assert_array_equal(data[prefix + "targets"], targets)
            metrics = np.column_stack(
                [
                    data[prefix + key]
                    for key in (
                        "gain",
                        "zero_ratio",
                        "neighbor_real_ratio",
                        "neighbor_ratio",
                        "magnitude/all/sidelobe_max_ratio",
                        "magnitude/admissible/sidelobe_max_ratio",
                        "magnitude/admissible/sidelobe_rms_ratio",
                    )
                ]
            )
            assert_allclose(metrics, ref[f"{name}/metrics"], atol=2e-11, rtol=0)
            assert_array_equal(data[prefix + "recent"], h[targets, 1:32])
            for group in ("seen", "holdout", "near", "spacing", "at_spacing"):
                assert np.isfinite(data[f"{name}/{group}/ratio"]).all()


def test_compact_fixture_provenance():
    # ZIP and BLAS implementations can differ across hosts. Check the full
    # schema and every value, leaving byte identity to the CLI's --check.
    with (
        np.load(BytesIO(fixture_bytes()), allow_pickle=False) as generated,
        np.load(FIXTURE, allow_pickle=False) as frozen,
    ):
        assert generated.files == frozen.files
        for key in frozen.files:
            actual, expected = generated[key], frozen[key]
            assert actual.shape == expected.shape, key
            assert actual.dtype == expected.dtype, key
            if key in ("targets", "samples"):
                assert_array_equal(actual, expected, err_msg=key)
            elif key.endswith("/cond_regularized"):
                assert_allclose(actual, expected, rtol=1e-11, atol=0, err_msg=key)
            else:
                atol = 1e-12 if key.endswith("/samples") else 2e-11
                assert_allclose(actual, expected, rtol=0, atol=atol, err_msg=key)
