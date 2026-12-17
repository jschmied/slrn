"""Reproduce the compact FP64 filter reference independently of the model.

    python -m eval.filter_fixture --output filters-reference.npz
    python -m eval.filter_fixture --check tests/fixtures/filters.npz

The original host used Python 3.12.8, NumPy 2.5.5 and SciPy 1.18.1.
Exact bytes depend on numerical libraries and ZIP compression. The portable
test checks each array numerically. Keep the original operation and member
order here even where a vectorized equivalent would be shorter.
"""

import argparse
from io import BytesIO
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm

FILTERS = ("D0-L", "D1-L-P1", "D1-L-P2", "D1-T-phase-P1", "D1-T-phase-P2", "L16-L")
SPLITS = {
    "seen": (128, 160, 192, 224),
    "holdout": (144, 176, 208),
    "near": (8, 16, 24, 31),
}


def _legendre(lags):
    """Integrate the constant input via A^{-1}(exp(A)-I)b and take matrix powers."""
    r = np.sqrt(2 * np.arange(16) + 1)
    a = np.array(
        [
            [-r[i] * r[j] * (1 if j > i else (-1) ** (i - j)) / 512 for j in range(16)]
            for i in range(16)
        ]
    )
    b = r * (-1.0) ** np.arange(16) / 512
    transition = expm(a)
    impulse = np.linalg.solve(a, (transition - np.eye(16)) @ b)
    impulse /= np.linalg.norm(impulse)
    return np.stack([np.linalg.matrix_power(transition, int(d)) @ impulse for d in lags], axis=1)


def _reference(name):
    """Direct dense solve for all lags, with the original phase-only control."""
    lags = np.arange(512)
    if name == "L16-L":
        grid = _legendre(lags)
    else:
        periods = np.geomspace(4, 4096, 16)
        decay = np.exp(-np.log(2) / periods)
        seed = 271828 if name.endswith("P2") else 314159
        theta = (2 * np.pi / periods)[np.random.default_rng(seed).permutation(16)]
        if name == "D0-L":
            theta[:] = 0
        phase = np.exp(1j * np.outer(theta, lags))
        grid = phase * decay[:, None] ** lags

    gram = grid @ grid.conj().T
    penalty = gram.trace().real * 1e-3 / 16
    system = gram + penalty * np.eye(16)
    if "phase" in name:
        weights = phase
    else:
        weights = np.linalg.solve(system, grid)
        weights /= np.linalg.norm(weights, axis=0) / 4
    return np.linalg.cond(system), weights, weights.conj().T @ grid / 16


def _metrics(row, q, gain):
    """Gain, zero, signed and absolute neighbors, two maxima and admissible RMS."""
    neighbors = (q - 1, q + 1)
    side = np.delete(abs(row), q)
    return [
        gain,
        abs(row[0]) / gain,
        *[row[d].real / row[q].real for d in neighbors],
        *[abs(row[d]) / gain for d in neighbors],
        np.max(side) / gain,
        np.max(side[1:]) / gain,
        np.linalg.norm(np.delete(row, q)[1:]) / np.sqrt(510) / gain,
    ]


def _candidates(h, gains, offsets):
    """Enumerate ordered pairs and every possible pair of m=3 competitors."""
    ratios = np.array([abs(h[q, d]) / gains[q] for q in offsets for d in offsets if d != q])
    # Preserve the original traversal for last-bit reproducibility of the mean.
    powers = [
        (abs(h[q, d]) ** 2 + abs(h[q, e]) ** 2) / gains[q] ** 2
        for q in offsets
        for d, e in combinations(set(offsets) - {q}, 2)
    ]
    return np.array([np.median(ratios), np.max(ratios), np.mean(powers)])


def _spacing(h, gains):
    summary = []
    for step in range(1, 65):
        ratios = [
            abs(h[q, q + side * step]) / gains[q] for side in (-1, 1) for q in range(128, 225)
        ]
        summary.append([np.median(ratios), np.max(ratios)])
    return np.array(summary)


def fixture_bytes() -> bytes:
    """Serialize the original 56 NPZ members in their frozen order."""
    targets = np.array(sorted(SPLITS["seen"] + SPLITS["holdout"]) + list(SPLITS["near"]))
    samples = np.array([0, 1, 2, 7, 30, 31, 32, 127, 144, 176, 224, 383, 511])
    arrays = {"targets": targets, "samples": samples}
    for name in FILTERS:
        condition, weights, h = _reference(name)
        gains = np.abs(h.diagonal())
        arrays[f"{name}/cond_regularized"] = condition
        arrays[f"{name}/weights"] = weights[:, targets].T
        arrays[f"{name}/samples"] = h[np.ix_(targets, samples)]
        arrays[f"{name}/metrics"] = np.array([_metrics(h[q], q, gains[q]) for q in targets])
        for split, offsets in SPLITS.items():
            arrays[f"{name}/{split}"] = _candidates(h, gains, offsets)
        arrays[f"{name}/spacing"] = _spacing(h, gains)
        arrays[f"{name}/anchor"] = np.array(
            [
                [
                    abs(h[q, d]) / gains[q]
                    for a in (177 - s, 177 + s)
                    for q, d in ((177, a), (a, 177))
                ]
                for s in (8, 16, 32)
            ]
        )
    buffer = BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="Create a new compact NPZ without overwriting")
    action.add_argument("--check", type=Path, help="Compare bytes with an existing NPZ, read-only")
    args = parser.parse_args()
    payload = fixture_bytes()
    if args.check is not None:
        if payload != args.check.read_bytes():
            parser.error(f"Generated bytes differ from {args.check}")
        print(f"Matched all {len(payload)} bytes of {args.check}")
    else:
        try:
            with args.output.open("xb") as file:
                file.write(payload)
        except FileExistsError:
            parser.error(f"Refusing to overwrite {args.output}")


if __name__ == "__main__":
    main()
