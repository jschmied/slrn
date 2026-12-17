"""Fixed CPU lag filters for A-T. All setup uses float64 or complex128.

The analytical basis has one row per mode. The spectral API also exposes
mode-major flattened channels, with the same coefficient for all eight
channels of a mode. Read a complex state by multiplying by conj(c) once.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, expm

MODES = 16
CHANNELS = 8
WINDOW = 512
PERMUTATIONS = {
    "P1": (10, 15, 9, 12, 3, 4, 14, 2, 6, 13, 5, 8, 11, 1, 0, 7),
    "P2": (5, 8, 10, 1, 15, 4, 3, 12, 13, 6, 0, 2, 9, 11, 7, 14),
}


def decays() -> np.ndarray:
    """One decay per mode in ascending half-life order."""
    return np.exp(-np.log(2.0) / np.geomspace(4, 4096, MODES))


def mode_angles(permutation: str = "P1") -> np.ndarray:
    """Radians per event, assigning period P[perm[j]] to mode j."""
    if permutation not in PERMUTATIONS:
        raise ValueError(f"Unknown frequency permutation {permutation!r}")
    periods = np.geomspace(4, 4096, MODES)
    return 2 * np.pi / periods[list(PERMUTATIONS[permutation])]


def angles(permutation: str = "P1") -> np.ndarray:
    """One angle per complex channel, shape (128,)."""
    return np.repeat(mode_angles(permutation), CHANNELS)


def ldn() -> tuple[np.ndarray, np.ndarray]:
    """Order-16 scaled LDN, unit-step ZOH, unit-norm discrete input."""
    i = np.arange(MODES)
    r = np.sqrt(2 * i + 1)
    diff = i[:, None] - i[None, :]
    sign = np.where(diff < 0, 1.0, (-1.0) ** diff)
    # The upper-right block integrates exp(A_c t) b_c over one event.
    augmented = np.zeros((MODES + 1, MODES + 1))
    augmented[:-1, :-1] = -np.outer(r, r) * sign / WINDOW
    augmented[:-1, -1] = r * (-1.0) ** i / WINDOW
    discrete = expm(augmented)
    b = discrete[:-1, -1]
    return discrete[:-1, :-1].copy(), b / np.linalg.norm(b)


def basis(variant: str, permutation: str = "P1") -> np.ndarray:
    """Impulse responses B[mode, lag] including the undelayed input."""
    theta = mode_angles(permutation)
    if variant == "L16-L":
        transition, impulse = ldn()
        grid = np.empty((MODES, WINDOW))
        grid[:, 0] = impulse
        for d in range(1, WINDOW):
            grid[:, d] = transition @ grid[:, d - 1]
        return grid
    if variant == "D0-L":
        theta = np.zeros(MODES)
    elif variant not in ("D1-L", "D1-T-phase"):
        raise ValueError(f"Unknown filter {variant!r}")
    d = np.arange(WINDOW, dtype=np.float64)
    return decays()[:, None] ** d * np.exp(1j * theta[:, None] * d)


def ridge_system(grid: np.ndarray) -> tuple[np.ndarray, float]:
    """Return G and the trace-scaled penalty for this basis."""
    gram = grid @ grid.conj().T
    return gram, 1e-3 * gram.trace().real / len(grid)


def solve_ridge(grid: np.ndarray) -> np.ndarray:
    """Raw solution c[lag, mode] before RMS normalization."""
    gram, penalty = ridge_system(grid)
    factor = cho_factor(gram + penalty * np.eye(len(grid)), lower=True)
    # Each column of B is a right-hand side. Conjugate only at read time.
    return cho_solve(factor, grid).T


def mode_table(variant: str, permutation: str = "P1") -> np.ndarray:
    """Compact read coefficients c[lag, mode], including the phase baseline."""
    if variant == "D1-T-phase":
        return np.exp(1j * np.outer(np.arange(WINDOW), mode_angles(permutation)))
    c = solve_ridge(basis(variant, permutation))
    rms = np.sqrt(np.mean(np.abs(c) ** 2, axis=1, keepdims=True))
    return np.ascontiguousarray(c / np.maximum(rms, 1e-12))


def ridge_table(variant: str, permutation: str = "P1") -> np.ndarray:
    """RMS-normalized coefficients for every public lag, without conjugation.

    D0-L/D1-L return complex128 [512,128]. L16-L returns float64 [512,16].
    Use mode_table for the compact [512,16] spectral buffer and broadcast
    over channels when storing the FP32 table in the model.
    """
    if variant == "D1-T-phase":
        raise ValueError("Plain phase has no ridge solve, use mode_table instead")
    c = mode_table(variant, permutation)
    return c if variant == "L16-L" else np.repeat(c, CHANNELS, axis=1)
