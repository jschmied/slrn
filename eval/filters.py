"""Analytical A-T priors only. Generate the full archive with

    python -m eval.filters --output filters.npz

Keys are grouped by filter, then diagnostic or candidate split. Each
response h[query_lag, write_lag] uses a unit scalar write and uniform gate.
All ratios use the response at the requested lag, even for off-center peaks.
"""

import argparse
from pathlib import Path

import numpy as np

from slrn.filters import (
    MODES,
    PERMUTATIONS,
    WINDOW,
    basis,
    decays,
    ldn,
    mode_angles,
    mode_table,
    ridge_system,
)

FILTERS = {
    "D0-L": ("D0-L", "P1"),
    "D1-L-P1": ("D1-L", "P1"),
    "D1-L-P2": ("D1-L", "P2"),
    "D1-T-phase-P1": ("D1-T-phase", "P1"),
    "D1-T-phase-P2": ("D1-T-phase", "P2"),
    "L16-L": ("L16-L", "P1"),
}
SPLITS = {
    "seen": (128, 160, 192, 224),
    "holdout": (144, 176, 208),
    "near": (8, 16, 24, 31),
}
TARGETS = tuple(sorted(SPLITS["seen"] + SPLITS["holdout"])) + SPLITS["near"]
LOADS = (1, 2, 4, 8, 16, 32, 64, 128)


def responses(variant: str, permutation: str = "P1") -> np.ndarray:
    """Full 512 by 512 FP64/complex128 response matrix."""
    weights = mode_table(variant, permutation)
    return weights.conj() @ basis(variant, permutation) / MODES


def _width(row, center):
    """Count contiguous bins at or above half amplitude around center."""
    below = np.flatnonzero(row < row[center] / 2)
    left = below[below < center].max(initial=-1)
    right = below[below > center].min(initial=len(row))
    return right - left - 1


def _lobes(amplitude, targets, start):
    """Per-target absolute and relative sidelobes over d >= start."""
    rows = amplitude[:, start:]
    indices = np.arange(len(targets))
    centers = targets - start
    gain = rows[indices, centers]
    peak = rows.argmax(axis=1)
    side = rows.copy()
    side[indices, centers] = 0
    maximum = side.max(axis=1)
    rms = np.sqrt((side**2).sum(axis=1) / (rows.shape[1] - 1))
    return {
        "peak_lag": peak + start,
        "peak": rows[indices, peak],
        "peak_width_half_amplitude": np.array([_width(r, i) for r, i in zip(rows, peak)]),
        "target_width_half_amplitude": np.array([_width(r, i) for r, i in zip(rows, centers)]),
        "sidelobe_lag": side.argmax(axis=1) + start,
        "sidelobe_max": maximum,
        "sidelobe_max_ratio": maximum / gain,
        "sidelobe_rms": rms,
        "sidelobe_rms_ratio": rms / gain,
    }


def diagnostics(h: np.ndarray, targets=TARGETS) -> dict:
    """Near and far diagnostics, one row per public target.

    Neighbor columns are younger then older. Recent curves include the
    requested lag for near queries, but recent sidelobes exclude it.
    """
    targets = np.asarray(targets)
    if targets.ndim != 1 or np.any((targets < 1) | (targets >= WINDOW - 1)):
        raise ValueError("Neighbor diagnostics require interior target lags 1..510")
    rows = h[targets]
    target = h[targets, targets]
    gain = np.abs(target)
    neighbors = h[targets[:, None], targets[:, None] + [-1, 1]]
    recent = np.arange(1, 32)
    result = {
        "targets": targets,
        "target": target,
        "gain": gain,
        "neighbor_real_ratio": neighbors.real / target.real[:, None],
        "neighbor_ratio": np.abs(neighbors) / gain[:, None],
        "zero_magnitude": np.abs(rows[:, 0]),
        "zero_ratio": np.abs(rows[:, 0]) / gain,
        "recent_lags": recent,
        "recent": rows[:, recent],
        "recent_ratio": np.abs(rows[:, recent]) / gain[:, None],
    }
    mask = recent != targets[:, None]
    for name, amplitude in (("magnitude", np.abs(rows)), ("abs_real", np.abs(rows.real))):
        for start, domain in enumerate(("all", "admissible")):
            for key, value in _lobes(amplitude, targets, start).items():
                result[f"{name}/{domain}/{key}"] = value
        side = np.where(mask, amplitude[:, recent], 0)
        scale = amplitude[np.arange(len(targets)), targets]
        result[f"{name}/recent/max_ratio"] = side.max(axis=1) / scale
        result[f"{name}/recent/rms_ratio"] = (
            np.sqrt((side**2).sum(axis=1) / mask.sum(axis=1)) / scale
        )
    return result


def cross_candidates(h: np.ndarray, offsets) -> dict:
    """Equal-weight ordered pairs for one split, retaining the full matrix.

    For m=3 each foreign candidate is included with probability 2/(|Q|-1).
    Sum individual powers, with no phase cancellation between competitors.
    """
    q = np.asarray(offsets)
    block = h[np.ix_(q, q)]
    gain = np.abs(block.diagonal())
    ratio = np.abs(block) / gain[:, None]
    off_diagonal = ~np.eye(len(q), dtype=bool)
    pairs = ratio[off_diagonal].reshape(len(q), len(q) - 1)
    mean_power = np.mean(pairs**2, axis=1)
    return {
        "offsets": q,
        "gain": gain,
        "ratio": ratio,
        "pair_count": pairs.size,
        "median": np.median(pairs),
        "maximum": np.max(pairs),
        "rms_by_target": np.sqrt(mean_power),
        "m3_power_ratio_by_target": 2 * mean_power,
        "m3_power_ratio": 2 * mean_power.mean(),
        "m3_power_by_target": 2 * mean_power * gain**2,
        "m3_power": 2 * np.mean(mean_power * gain**2),
    }


def interference(h: np.ndarray, offsets) -> dict:
    """Expected summed power relative to target, axes [N, target].

    Condition on each t in 384..511 before averaging uniformly. Random
    writes sample lags 1..t without replacement outside the entire split.
    For additive powers only marginal inclusion probabilities are needed.
    """
    q = np.asarray(offsets)
    loads = np.asarray(LOADS)[:, None]
    m = np.minimum(loads, 3)
    power = (np.abs(h[q]) / np.abs(h[q, q])[:, None]) ** 2
    power[np.arange(len(q)), q] = 0
    candidates = power[:, q].sum(axis=1) / (len(q) - 1)
    power[:, q] = 0
    power[:, 0] = 0
    t = np.arange(384, WINDOW)
    mean_random = (power.cumsum(axis=1)[:, t] / (t - len(q))).mean(axis=1)
    recent = power[:, 1:32].sum(axis=1) * np.mean(1 / (t - len(q)))
    return {
        "loads": np.asarray(LOADS),
        "candidate_power_ratio": (m - 1) * candidates,
        "random_power_ratio": (loads - m) * mean_random,
        "random_recent_power_ratio": (loads - m) * recent,
        "random_older_power_ratio": (loads - m) * (mean_random - recent),
    }


def spacing(h: np.ndarray) -> dict:
    """All scalar spacing priors, axes [spacing, side, target]."""
    targets = np.arange(128, 225)
    steps = np.arange(1, 65)
    sides = np.array([-1, 1])
    other = targets + steps[:, None, None] * sides[None, :, None]
    gain = np.abs(h[targets, targets])
    ratios = np.abs(h[targets, other]) / gain
    levels = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "steps": steps,
        "sides": sides,
        "targets": targets,
        "competitors": other,
        "gain": gain,
        "ratio": ratios,
        "median": np.median(ratios, axis=(1, 2)),
        "maximum": ratios.max(axis=(1, 2)),
        "levels": levels,
        "quantiles": np.quantile(ratios, levels, axis=(1, 2)).T,
    }


def at_spacing(h: np.ndarray) -> dict:
    """Anchor 177, both signs and both query directions, axes [s, pair]."""
    steps = np.array([8, 16, 32])
    signs = np.array([-1, -1, 1, 1])
    anchor_target = np.array([True, False, True, False])
    outside = 177 + steps[:, None] * signs
    targets = np.where(anchor_target, 177, outside)
    competitors = np.where(anchor_target, outside, 177)
    gain = np.abs(h[targets, targets])
    ratio = np.abs(h[targets, competitors]) / gain
    result = {
        "steps": steps,
        "signs": signs,
        "anchor_target": anchor_target,
        "targets": targets,
        "competitors": competitors,
        "gain": gain,
        "ratio": ratio,
        "median": np.median(ratio, axis=1),
        "maximum": ratio.max(axis=1),
    }
    train = SPLITS["near"] + SPLITS["seen"]
    for role, lags in (("target", targets), ("competitor", competitors)):
        result[f"{role}_d_train"] = np.abs(lags[..., None] - train).min(axis=-1)
        result[f"{role}_d_holdout"] = np.abs(lags[..., None] - SPLITS["holdout"]).min(axis=-1)
    return result


def archive() -> dict:
    """Build the complete reference from fixed grids, without model inputs."""
    transition, impulse = ldn()
    arrays = {
        "decays": decays(),
        "L16-L/A": transition,
        "L16-L/b": impulse,
        "L16-L/spectral_radius": np.abs(np.linalg.eigvals(transition)).max(),
    }
    for factor, indices in PERMUTATIONS.items():
        arrays[f"{factor}/permutation"] = np.asarray(indices)
        arrays[f"{factor}/angles"] = mode_angles(factor)
    for name, (variant, permutation) in FILTERS.items():
        grid = basis(variant, permutation)
        gram, penalty = ridge_system(grid)
        h = responses(variant, permutation)
        # For plain phase the regularized condition is a basis diagnostic
        # only. Its read coefficients are unit phasors.
        arrays[f"{name}/h"] = h
        arrays[f"{name}/lambda"] = penalty
        arrays[f"{name}/cond"] = np.linalg.cond(gram)
        arrays[f"{name}/cond_regularized"] = np.linalg.cond(gram + penalty * np.eye(MODES))
        groups = {
            "diagnostics": diagnostics(h),
            "spacing": spacing(h),
            "at_spacing": at_spacing(h),
        }
        for split, offsets in SPLITS.items():
            groups[split] = cross_candidates(h, offsets) | interference(h, offsets)
        for group, values in groups.items():
            for key, value in values.items():
                arrays[f"{name}/{group}/{key}"] = value
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Destination NPZ file")
    args = parser.parse_args()
    arrays = archive()
    with args.output.open("wb") as file:
        np.savez_compressed(file, **arrays)


if __name__ == "__main__":
    main()
