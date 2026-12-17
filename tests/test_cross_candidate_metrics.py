"""Ordered candidate pairs, gain and reachable random-write interference."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from eval.filters import (
    FILTERS,
    SPLITS,
    cross_candidates,
    diagnostics,
    interference,
    responses,
)

FIXTURE = Path(__file__).parent / "fixtures" / "filters.npz"
# Seen median/max, holdout median/max and seven-offset gain range (2.4a).
ROUNDED = {
    "D0-L": (0.879, 1.001, 0.897, 0.997, 0.023, 0.028),
    "D1-L-P1": (0.321, 0.459, 0.417, 0.460, 0.103, 0.144),
    "D1-L-P2": (0.444, 0.606, 0.505, 0.578, 0.056, 0.123),
    "D1-T-phase-P1": (0.421, 0.569, 0.512, 0.567, 0.400, 0.474),
    "D1-T-phase-P2": (0.580, 0.687, 0.614, 0.685, 0.400, 0.474),
    "L16-L": (0.151, 0.266, 0.156, 0.208, 0.033, 0.052),
}


@pytest.mark.parametrize("name", ROUNDED)
def test_ordered_cross_candidates_and_gain(name):
    h = responses(*FILTERS[name])
    summary = []
    with np.load(FIXTURE) as ref:
        for split, count in (("seen", 12), ("holdout", 6), ("near", 12)):
            q = SPLITS[split]
            metrics = cross_candidates(h, q)
            assert metrics["pair_count"] == count
            expected = [[abs(h[t, d]) / abs(h[t, t]) for d in q] for t in q]
            assert_allclose(metrics["ratio"], expected, rtol=1e-14)
            assert_allclose(metrics["gain"], np.abs(h[q, q]))
            powers = [
                np.mean(
                    [
                        abs(h[t, a]) ** 2 + abs(h[t, b]) ** 2
                        for a, b in combinations([d for d in q if t != d], 2)
                    ]
                )
                for t in q
            ]
            assert_allclose(metrics["m3_power_by_target"], powers, rtol=1e-14)
            assert_allclose(metrics["m3_power"], np.mean(powers), rtol=1e-14)
            stats = [metrics["median"], metrics["maximum"], metrics["m3_power_ratio"]]
            assert_allclose(stats, ref[f"{name}/{split}"], atol=2e-11, rtol=0)
            if split != "near":
                summary.extend(stats[:2])
    gain = np.abs(h.diagonal()[128:225:16])
    assert_allclose([*summary, gain.min(), gain.max()], ROUNDED[name], atol=0.00051, rtol=0)


@pytest.mark.parametrize("split", ["seen", "holdout", "near"])
def test_expected_power_conditions_on_reachable_lags_and_excludes_all_offsets(split):
    h = responses("D1-L", "P2")
    offsets = SPLITS[split]
    result = interference(h, offsets)
    loads = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    assert_array_equal(result["loads"], loads)
    m = np.minimum(loads, 3)
    for index, target in enumerate(offsets):
        power = np.abs(h[target] / h[target, target]) ** 2
        candidate = np.mean([power[d] for d in offsets if d != target])
        assert_allclose(result["candidate_power_ratio"][:, index], (m - 1) * candidate)
        totals, young = [], []
        for t in range(384, 512):
            allowed = np.setdiff1d(np.arange(1, t + 1), offsets)
            totals.append(power[allowed].mean())
            young.append(power[allowed[allowed <= 31]].sum() / len(allowed))
        random = (loads - m) * np.mean(totals)
        recent = (loads - m) * np.mean(young)
        assert_allclose(result["random_power_ratio"][:, index], random)
        assert_allclose(result["random_recent_power_ratio"][:, index], recent)
        assert_allclose(result["random_older_power_ratio"][:, index], random - recent)


@pytest.mark.parametrize("variant,peak", [("D0-L", 160), ("L16-L", 175)])
def test_off_center_peak_is_not_the_target(variant, peak):
    h = responses(variant)
    result = diagnostics(h, [176])
    assert result["magnitude/all/peak_lag"][0] == peak
    assert result["gain"][0] == abs(h[176, 176])
    assert result["magnitude/all/sidelobe_max_ratio"][0] > 1


def test_sidelobes_distinguish_magnitude_real_and_recent_domains():
    h = responses("D1-T-phase", "P1")
    targets = [8, 128, 224]
    result = diagnostics(h, targets)
    for i, t in enumerate(targets):
        for label, row in (("magnitude", np.abs(h[t])), ("abs_real", np.abs(h[t].real))):
            for start, domain in enumerate(("all", "admissible")):
                prefix = f"{label}/{domain}/"
                side = np.delete(row, t)[start:]
                assert_allclose(result[prefix + "sidelobe_max_ratio"][i], side.max() / row[t])
                rms = np.linalg.norm(side) / np.sqrt(len(side))
                assert_allclose(result[prefix + "sidelobe_rms"][i], rms)
                peak = start + np.argmax(row[start:])
                left = right = peak
                while left > start and row[left - 1] >= row[peak] / 2:
                    left -= 1
                while right < 511 and row[right + 1] >= row[peak] / 2:
                    right += 1
                assert result[prefix + "peak_width_half_amplitude"][i] == right - left + 1
            young = [row[d] for d in range(1, 32) if d != t]
            assert_allclose(result[f"{label}/recent/max_ratio"][i], max(young) / row[t])


def test_neighbor_diagnostics_do_not_wrap_around():
    h = responses("D0-L")
    for endpoints in ([0], [511]):
        with pytest.raises(ValueError, match="interior"):
            diagnostics(h, endpoints)
