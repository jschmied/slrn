"""Section 2.4c continuous grid and the distinct anchor-177 candidate set."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from eval.filters import FILTERS, at_spacing, responses, spacing
from slrn.filters import basis

FIXTURE = Path(__file__).parent / "fixtures" / "filters.npz"
# Grid medians at s = 4,8,16,24,32,48,64, then anchor median/max at 8,16,32.
ROUNDED = {
    "D0-L": (
        [0.999, 0.998, 0.991, 0.979, 0.961, 0.887, 0.801],
        [[0.997, 1.009], [0.988, 1.013], [0.955, 0.997]],
    ),
    "L16-L": (
        [0.981, 0.928, 0.735, 0.460, 0.172, 0.188, 0.153],
        [[0.925, 0.947], [0.725, 0.756], [0.180, 0.214]],
    ),
    "D1-L-P1": (
        [0.690, 0.782, 0.416, 0.298, 0.436, 0.173, 0.238],
        [[0.781, 0.787], [0.420, 0.428], [0.427, 0.460]],
    ),
    "D1-L-P2": (
        [0.765, 0.785, 0.593, 0.532, 0.517, 0.311, 0.370],
        [[0.786, 0.805], [0.602, 0.640], [0.508, 0.581]],
    ),
}


@pytest.mark.parametrize("name", FILTERS)
def test_spacing_all_97_targets_and_both_sides(name):
    variant, perm = FILTERS[name]
    result = spacing(responses(variant, perm))
    targets = np.arange(128, 225)
    assert_array_equal(result["targets"], targets)
    assert_array_equal(result["steps"], np.arange(1, 65))
    assert_array_equal(result["sides"], [-1, 1])
    assert result["ratio"].shape == (64, 2, 97)

    # Independently solve the 97 RHS using the direct recipe from 2.4c.
    grid = basis(variant, perm)
    gram = grid @ grid.conj().T
    if variant == "D1-T-phase":
        c = grid[:, targets] / np.abs(grid[:, targets])
    else:
        system = gram + np.eye(16) * gram.trace().real * 0.001 / 16
        c = np.linalg.solve(system, grid[:, targets])
        c *= 4 / np.linalg.norm(c, axis=0)
    reference = np.abs(c.conj().T @ grid / 16)
    rows = np.arange(97)
    gain = reference[rows, targets]
    assert_allclose(result["gain"], gain, atol=1e-12, rtol=0)
    for i, step in enumerate(range(1, 65)):
        for j, other in enumerate((targets - step, targets + step)):
            assert_array_equal(result["competitors"][i, j], other)
            expected = reference[rows, other] / gain
            assert_allclose(result["ratio"][i, j], expected, atol=2e-11, rtol=0)
    assert_allclose(result["levels"], [0.05, 0.25, 0.5, 0.75, 0.95])
    assert_allclose(
        result["quantiles"],
        np.percentile(result["ratio"].reshape(64, 194), [5, 25, 50, 75, 95], axis=1).T,
    )
    with np.load(FIXTURE) as ref:
        summary = np.column_stack((result["median"], result["maximum"]))
        assert_allclose(summary, ref[f"{name}/spacing"], atol=2e-11, rtol=0)
    if name in ROUNDED:
        assert_allclose(
            result["median"][[3, 7, 15, 23, 31, 47, 63]], ROUNDED[name][0], atol=0.00051, rtol=0
        )


@pytest.mark.parametrize("name", FILTERS)
def test_exact_anchor_pairs_include_reverse_queries(name):
    h = responses(*FILTERS[name])
    result = at_spacing(h)
    assert_array_equal(result["steps"], [8, 16, 32])
    assert_array_equal(result["signs"], [-1, -1, 1, 1])
    assert_array_equal(result["anchor_target"], [True, False, True, False])
    expected_targets = np.array(
        [
            [177, 169, 177, 185],
            [177, 161, 177, 193],
            [177, 145, 177, 209],
        ]
    )
    assert_array_equal(result["targets"], expected_targets)
    assert_array_equal(result["competitors"], expected_targets[:, [1, 0, 3, 2]])
    assert_allclose(result["gain"], np.abs(h.diagonal()[expected_targets]))
    with np.load(FIXTURE) as ref:
        ratios = ref[f"{name}/anchor"]
        assert_allclose(result["ratio"], ratios, atol=2e-11, rtol=0)
        assert_allclose(result["median"], np.median(ratios, axis=1), atol=2e-11, rtol=0)
        assert_allclose(result["maximum"], ratios.max(axis=1), atol=2e-11, rtol=0)
    if name in ROUNDED:
        summary = np.column_stack((result["median"], result["maximum"]))
        assert_allclose(summary, ROUNDED[name][1], atol=0.00051, rtol=0)


def test_lag_distances_for_each_query_direction():
    distances = {
        145: (15, 1),
        161: (1, 15),
        169: (9, 7),
        177: (15, 1),
        185: (7, 9),
        193: (1, 15),
        209: (15, 1),
    }
    result = at_spacing(responses("L16-L"))
    for role in ("target", "competitor"):
        lags = result[role + "s"]
        assert set(lags.ravel()) == set(distances)
        for i, lag in np.ndenumerate(lags):
            actual = result[role + "_d_train"][i], result[role + "_d_holdout"][i]
            assert actual == distances[lag]
