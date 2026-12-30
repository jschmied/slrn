"""Exp E-C Phase E (I-035 / X5) CPU exact calibration and coverage preflight.

Pure Python/NumPy preflight and single source of truth for:
- Exact SO(2), SU(2), SO(3), Q8, and Z_n group lifts, actions, independent
  3x3 Rodrigues matrix verification, and metrics (lift_SU2(2*pi*n) = -1,
  zero-vector 180 deg rule, 360-bin fixed-edge tie rule).
- Antipodally invariant T2 splits (SO(3)- and SU(2)-disjoint), disjoint T1
  splits, real disjoint Z_8 (s_0, word) splits across d in {1, 2, 4, 16, 64},
  and exact final-residue-balanced T3 test sets for deterministic bypass checks.
- Exact Haar-ball coverage lower bounds (NECESSARY_ONLY) and affine hyperplane
  start-encoder region bounds (rejecting under-capacity linear start encoders).
- Separate audited grids for T1/T2 (continuous) and T3 (real (n, cap, b, arm)
  persistent-bit sweep with exact codec/quantizer specs and post-quantized
  decoder invariant).
- Hardened V1, V2, and V3 decision functions with strict (8,) shape, finite
  range, boolean mask, unique seed-ID checks, exact df=7 Student-t p-values,
  joint seed intersections, and Holm-Bonferroni adjustments.

Exact algebraic composition is a calibration reference and ceiling ONLY; it is
never a candidate learner arm.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from typing import Any

import numpy as np

# Locked seed blocks (strictly disjoint validation vs deciding seeds).
Z8_CANONICAL_SEED: int = 891700
VAL_SEEDS: tuple[int, ...] = (891791, 891792)
DECIDING_SEEDS: tuple[int, ...] = (
    891701,
    891702,
    891703,
    891704,
    891705,
    891706,
    891707,
    891708,
)
LRS: tuple[float, ...] = (1e-3, 3e-3)
TOLERANCE_GRID_DEG: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0)
V3_BIT_SWEEP: tuple[int, ...] = (2, 3, 4, 6, 8, 9, 12, 16, 32, 64)
V2_SUFFIX_DEPTHS: tuple[int, ...] = (0, 1, 4, 16)
T_CRIT_95_DF7: float = 2.3646242510102993
ZERO_VEC_EPS: float = 1e-6

# Locked resource caps: (byte_cap, persistent_bit_cap).
CAPS: dict[str, tuple[int, int]] = {
    "C_small": (2048, 64),
    "C_mid": (16384, 128),
    "C_large": (131072, 256),
}
PRIMARY_CAP: str = "C_mid"

# T1 disjoint bands on [0, 1).
T1_TEST_BANDS: tuple[tuple[float, float], ...] = (
    (0.10, 0.15),
    (0.35, 0.40),
    (0.60, 0.65),
    (0.85, 0.90),
)
T1_VAL_BANDS: tuple[tuple[float, float], ...] = (
    (0.075, 0.10),
    (0.325, 0.35),
    (0.575, 0.60),
    (0.825, 0.85),
)

# Exact task ceilings, win margins, tie margins, and seen-op d=4 floors.
TASK_CEILING_DEG: dict[str, float] = {
    "T1_SO2": 5.0,
    "T2_SU2": 10.0,
    "T2_SO3": 10.0,
}
TASK_WIN_MARGIN_DEG: dict[str, float] = {
    "T1_SO2": 2.0,
    "T2_SU2": 5.0,
    "T2_SO3": 5.0,
}
TASK_TIE_MARGIN_DEG: dict[str, float] = {
    "T1_SO2": 1.0,
    "T2_SU2": 2.0,
    "T2_SO3": 2.0,
}
TASK_SEEN_FLOOR_DEG: dict[str, float] = {
    "T1_SO2": 15.0,
    "T2_SU2": 25.0,
    "T2_SO3": 25.0,
}

# Required V2 subsets per task (all must be present with all suffix depths).
V2_REQUIRED_SUBSETS: dict[str, tuple[str, ...]] = {
    "T1_SO2": ("main", "seen_to_unseen", "identity", "inverse", "wrap_around"),
    "T2_SU2": ("main", "identity", "inverse", "neg_inverse", "order_sensitive", "same_axis"),
    "T2_SO3": ("main", "identity", "inverse", "neg_inverse", "order_sensitive", "same_axis"),
}
V2_REQUIRED_METRICS: tuple[str, ...] = (
    "p95_truth_seq",
    "p95_truth_comp",
    "p95_law_consist",
    "zero_vec_seq",
    "zero_vec_comp",
)

# Exact U quantized hidden-state layout for T3 V3 sweep: b -> (d, q_bits), d * q_bits == b.
U_V3_QUANT_LAYOUT: dict[int, tuple[int, int]] = {
    2: (2, 1),
    3: (3, 1),
    4: (2, 2),
    6: (3, 2),
    8: (4, 2),
    9: (3, 3),
    12: (4, 3),
    16: (4, 4),
    32: (4, 8),
    64: (4, 16),
}


# ---------------------------------------------------------------------------
# Exact SO(2), SU(2), SO(3), Rodrigues 3x3, and Q8 mathematics (ceiling ONLY)
# ---------------------------------------------------------------------------


def _sin_minus_x_safe(r: float) -> float:
    """Compute r - sin(r) accurately in float64 even for tiny r."""
    if abs(r) < 1e-3:
        r2 = r * r
        return (r * r2) / 6.0 * (1.0 - r2 / 20.0 + (r2 * r2) / 840.0)
    return r - math.sin(r)


def haar_ball_measure(manifold: str, eps_deg: float) -> float:
    """Exact normalized Haar measure of a geodesic ball of radius eps_deg."""
    if eps_deg <= 0.0:
        return 0.0
    eps_rad = math.radians(eps_deg)
    if manifold == "SO2":
        return min(1.0, eps_rad / math.pi)
    if manifold == "SU2":
        if eps_rad >= math.pi:
            return 1.0
        return min(1.0, _sin_minus_x_safe(2.0 * eps_rad) / (2.0 * math.pi))
    if manifold == "SO3":
        if eps_rad >= math.pi:
            return 1.0
        return min(1.0, _sin_minus_x_safe(eps_rad) / math.pi)
    raise ValueError(f"Unknown manifold: {manifold}")


def min_discrete_outputs(
    manifold: str, eps_deg: float, coverage: float = 0.95
) -> tuple[int, int]:
    """Return (N_min, min_bits) necessary to cover `coverage` fraction."""
    mu = haar_ball_measure(manifold, eps_deg)
    if mu <= 0.0:
        raise ValueError("Ball measure must be positive")
    n_min = int(math.ceil(coverage / mu))
    min_bits = int(math.ceil(math.log2(max(n_min, 1))))
    return n_min, min_bits


def affine_binary_orthants(d_features: int, k_bits: int) -> int:
    """Exact Cover/Sauer upper bound on distinct k-bit strings from d affine features.

    For k affine threshold hyperplanes in R^d, the maximum number of sign patterns
    (orthants / regions) is sum_{j=0..min(d, k)} binom(k, j).
    """
    if k_bits <= 0 or d_features <= 0:
        return 1
    return sum(math.comb(k_bits, j) for j in range(min(d_features, k_bits) + 1))


def affine_hyperplane_regions(manifold: str, m: int) -> int:
    """Exact upper bound on positive-measure regions of m affine binary cuts.

    - On S^1 (SO(2)): each threshold cuts the circle at most twice -> 2 * m.
    - On S^3 (SU(2)/SO(3)): 2 * sum_{j=0..3} binom(m - 1, j).
    """
    if m <= 0:
        return 1
    if manifold == "SO2":
        return 2 * m
    if manifold in ("SU2", "SO3"):
        return 2 * sum(math.comb(m - 1, j) for j in range(4))
    raise ValueError(f"Unknown manifold: {manifold}")


def coverage_preflight_table(
    tolerances_deg: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0),
    coverage: float = 0.95,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Exact necessary-only Haar-ball output-count table across manifolds."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for manifold in ("SO2", "SU2", "SO3"):
        row: dict[str, dict[str, Any]] = {}
        for eps in tolerances_deg:
            n_min, min_bits = min_discrete_outputs(manifold, eps, coverage)
            row[f"{eps:g}deg"] = {
                "ball_measure": haar_ball_measure(manifold, eps),
                "n_min": n_min,
                "min_bits": min_bits,
                "bound_type": "NECESSARY_ONLY",
            }
        out[manifold] = row
    return out


def so2_vec(theta: np.ndarray) -> np.ndarray:
    """Convert angle(s) in radians to unit vectors (cos theta, sin theta)."""
    theta = np.asarray(theta, dtype=np.float64)
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1)


def so2_rotate(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply exact SO(2) left rotation Rot(2*pi*t) to unit vector(s) x."""
    ang = 2.0 * math.pi * np.asarray(t, dtype=np.float64)
    c = np.cos(ang)
    s = np.sin(ang)
    x0 = x[..., 0]
    x1 = x[..., 1]
    return np.stack([c * x0 - s * x1, s * x0 + c * x1], axis=-1)


def score_so2(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Score SO(2) predictions with zero-vector 180 deg rule and 360-bin acc."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    norm_t = np.linalg.norm(y_true, axis=-1)
    norm_p = np.linalg.norm(y_pred, axis=-1)
    zero_mask = (norm_p < ZERO_VEC_EPS) | (norm_t < ZERO_VEC_EPS)
    u_true = y_true / np.where(norm_t < ZERO_VEC_EPS, 1.0, norm_t)[..., None]
    u_hat = y_pred / np.where(norm_p < ZERO_VEC_EPS, 1.0, norm_p)[..., None]

    cross_abs = np.abs(u_true[..., 0] * u_hat[..., 1] - u_true[..., 1] * u_hat[..., 0])
    dot = u_true[..., 0] * u_hat[..., 0] + u_true[..., 1] * u_hat[..., 1]
    err_deg = np.degrees(np.arctan2(cross_abs, dot))
    err_deg = np.where(zero_mask, 180.0, err_deg)

    ang_true = np.degrees(np.mod(np.arctan2(u_true[..., 1], u_true[..., 0]), 2.0 * math.pi))
    ang_pred = np.degrees(np.mod(np.arctan2(u_hat[..., 1], u_hat[..., 0]), 2.0 * math.pi))
    bin_true = np.floor(ang_true).astype(np.int64) % 360
    bin_pred = np.floor(ang_pred).astype(np.int64) % 360
    bin_correct = (~zero_mask) & (bin_true == bin_pred)

    tol_curve = {f"{t:g}deg": float(np.mean(err_deg <= t)) for t in TOLERANCE_GRID_DEG}
    return {
        "median_deg": float(np.median(err_deg)),
        "p95_deg": float(np.percentile(err_deg, 95.0)),
        "max_deg": float(np.max(err_deg)),
        "zero_vec_rate": float(np.mean(zero_mask)),
        "bin360_acc": float(np.mean(bin_correct)),
        "tol_curve": tol_curve,
    }


def lift_su2(v: np.ndarray) -> np.ndarray:
    """Exact exp map R^3 -> SU(2) unit quaternion (w, x, y, z).

    Covers -1 = (-1, 0, 0, 0) via lift_su2(2*pi*n) for any unit vector n.
    """
    v = np.asarray(v, dtype=np.float64)
    theta = np.linalg.norm(v, axis=-1)
    half = 0.5 * theta
    w = np.cos(half)
    scale = np.where(
        theta < 1e-8,
        0.5 - (theta * theta) / 48.0,
        np.sin(half) / np.where(theta < 1e-8, 1.0, theta),
    )
    u = v * scale[..., None]
    q = np.concatenate([w[..., None], u], axis=-1)
    q_norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(q_norm, 1e-12)


def log_su2(q: np.ndarray) -> np.ndarray:
    """Exact inverse map SU(2) -> R^3 with ||v|| in [0, 2*pi].

    Offline ceiling and V2 hg construction ONLY (never a learner module).
    Maps (+1, 0, 0, 0) -> (0, 0, 0) and (-1, 0, 0, 0) -> (2*pi, 0, 0).
    """
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w = np.clip(q[..., 0], -1.0, 1.0)
    u = q[..., 1:]
    u_norm = np.linalg.norm(u, axis=-1)
    theta = 2.0 * np.arctan2(u_norm, w)

    near_zero = u_norm < 1e-12
    neg_one = near_zero & (w < 0.0)
    safe_u = np.where(near_zero, 1.0, u_norm)
    axis = u / safe_u[..., None]
    v = axis * theta[..., None]
    v = np.where(near_zero[..., None], 0.0, v)
    neg_vec = np.zeros_like(v)
    neg_vec[..., 0] = 2.0 * math.pi
    v = np.where(neg_one[..., None], neg_vec, v)
    return v


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 (left action of q1 on q2)."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.stack([w, x, y, z], axis=-1)


def quat_inv(q: np.ndarray) -> np.ndarray:
    """Inverse (conjugate) of unit quaternion(s)."""
    q = np.asarray(q, dtype=np.float64)
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def rodrigues_so3_matrix(v: np.ndarray) -> np.ndarray:
    """Independent 3x3 SO(3) rotation matrix from axis-angle v in R^3."""
    v = np.asarray(v, dtype=np.float64)
    shape = v.shape[:-1]
    theta = np.linalg.norm(v, axis=-1)
    near_zero = theta < 1e-12
    safe_th = np.where(near_zero, 1.0, theta)
    n = np.where(near_zero[..., None], 0.0, v / safe_th[..., None])
    nx, ny, nz = n[..., 0], n[..., 1], n[..., 2]
    z = np.zeros(shape, dtype=np.float64)
    k_mat = np.stack(
        [
            np.stack([z, -nz, ny], axis=-1),
            np.stack([nz, z, -nx], axis=-1),
            np.stack([-ny, nx, z], axis=-1),
        ],
        axis=-2,
    )
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (*shape, 3, 3))
    s = np.sin(theta)[..., None, None]
    c1 = (1.0 - np.cos(theta))[..., None, None]
    return eye + s * k_mat + c1 * (k_mat @ k_mat)


def quat_to_so3_matrix(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) q = (w, x, y, z) to 3x3 SO(3) matrix."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return np.stack(
        [
            np.stack([r00, r01, r02], axis=-1),
            np.stack([r10, r11, r12], axis=-1),
            np.stack([r20, r21, r22], axis=-1),
        ],
        axis=-2,
    )


def so3_matrix_angle_deg(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Geodesic rotation angle in degrees between 3x3 SO(3) matrices."""
    rel = np.swapaxes(r1, -1, -2) @ r2
    tr = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    # Use atan2(||skew||, tr - 1) to avoid acos loss near 0 deg.
    skew = np.stack(
        [
            rel[..., 2, 1] - rel[..., 1, 2],
            rel[..., 0, 2] - rel[..., 2, 0],
            rel[..., 1, 0] - rel[..., 0, 1],
        ],
        axis=-1,
    )
    return np.degrees(np.arctan2(np.linalg.norm(skew, axis=-1), tr - 1.0))


def su2_angle_deg(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Signed SU(2) geodesic angle in [0, 180] deg (q vs -q = 180 deg)."""
    d_minus = np.linalg.norm(q1 - q2, axis=-1)
    d_plus = np.linalg.norm(q1 + q2, axis=-1)
    return np.degrees(2.0 * np.arctan2(d_minus, d_plus))


def so3_angle_deg(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Unsigned SO(3) rotation angle in [0, 180] deg (q vs -q = 0 deg)."""
    d_minus = np.linalg.norm(q1 - q2, axis=-1)
    d_plus = np.linalg.norm(q1 + q2, axis=-1)
    lo = np.minimum(d_minus, d_plus)
    hi = np.maximum(d_minus, d_plus)
    return np.degrees(4.0 * np.arctan2(lo, hi))


def score_su2_so3(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, Any]]:
    """Score SU(2) and SO(3) separately; either zero vector -> 180 deg failure."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    norm_t = np.linalg.norm(y_true, axis=-1)
    norm_p = np.linalg.norm(y_pred, axis=-1)
    zero_mask = (norm_p < ZERO_VEC_EPS) | (norm_t < ZERO_VEC_EPS)
    q_true = y_true / np.where(norm_t < ZERO_VEC_EPS, 1.0, norm_t)[..., None]
    q_hat = y_pred / np.where(norm_p < ZERO_VEC_EPS, 1.0, norm_p)[..., None]

    e_su2 = np.where(zero_mask, 180.0, su2_angle_deg(q_true, q_hat))
    e_so3 = np.where(zero_mask, 180.0, so3_angle_deg(q_true, q_hat))
    z_rate = float(np.mean(zero_mask))
    return {
        "SU2": {
            "median_deg": float(np.median(e_su2)),
            "p95_deg": float(np.percentile(e_su2, 95.0)),
            "max_deg": float(np.max(e_su2)),
            "zero_vec_rate": z_rate,
            "tol_curve": {f"{t:g}deg": float(np.mean(e_su2 <= t)) for t in TOLERANCE_GRID_DEG},
        },
        "SO3": {
            "median_deg": float(np.median(e_so3)),
            "p95_deg": float(np.percentile(e_so3, 95.0)),
            "max_deg": float(np.max(e_so3)),
            "zero_vec_rate": z_rate,
            "tol_curve": {f"{t:g}deg": float(np.mean(e_so3 <= t)) for t in TOLERANCE_GRID_DEG},
        },
    }


def q8_elements() -> dict[str, np.ndarray]:
    """Exact 8 elements of Q8 embedded in SU(2)."""
    return {
        "+1": np.array([1.0, 0.0, 0.0, 0.0]),
        "-1": np.array([-1.0, 0.0, 0.0, 0.0]),
        "+i": np.array([0.0, 1.0, 0.0, 0.0]),
        "-i": np.array([0.0, -1.0, 0.0, 0.0]),
        "+j": np.array([0.0, 0.0, 1.0, 0.0]),
        "-j": np.array([0.0, 0.0, -1.0, 0.0]),
        "+k": np.array([0.0, 0.0, 0.0, 1.0]),
        "-k": np.array([0.0, 0.0, 0.0, -1.0]),
    }


# ---------------------------------------------------------------------------
# Disjoint support classifiers and samplers (T1, antipodal T2, real T3 Z_n)
# ---------------------------------------------------------------------------


def classify_t1_op(t: np.ndarray) -> np.ndarray:
    """Classify t in [0, 1) into 0=B_train, 1=B_val, 2=B_test."""
    t = np.mod(np.asarray(t, dtype=np.float64), 1.0)
    in_test = np.zeros_like(t, dtype=bool)
    for lo, hi in T1_TEST_BANDS:
        in_test |= (t >= lo) & (t < hi)
    in_val = np.zeros_like(t, dtype=bool)
    for lo, hi in T1_VAL_BANDS:
        in_val |= (t >= lo) & (t < hi)
    cls = np.zeros(t.shape, dtype=np.int64)
    cls = np.where(in_val, 1, cls)
    cls = np.where(in_test, 2, cls)
    return cls


def sample_t1_ops(
    rng: np.random.Generator, split: str, shape: tuple[int, ...]
) -> np.ndarray:
    """Sample i.i.d. uniform T1 ops strictly inside B_train, B_val, or B_test."""
    target_cls = {"train": 0, "val": 1, "test": 2}[split]
    total = int(np.prod(shape))
    buf: list[np.ndarray] = []
    have = 0
    while have < total:
        cand = rng.uniform(0.0, 1.0, size=max(total * 3, 256))
        keep = cand[classify_t1_op(cand) == target_cls]
        buf.append(keep)
        have += keep.size
    return np.concatenate(buf)[:total].reshape(shape)


def sample_haar_su2(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Exact Haar-uniform unit quaternions on S^3."""
    z = rng.normal(size=(*shape, 4))
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)


def t2_exact_haar_measures() -> dict[str, float]:
    """Exact closed-form Haar measures of antipodally invariant T2 splits."""
    def f_phi(p: float) -> float:
        return (p - math.sin(p)) / math.pi

    p_phi_test = f_phi(0.60 * math.pi) - f_phi(0.40 * math.pi)
    p_phi_val = f_phi(0.40 * math.pi) - f_phi(0.35 * math.pi)
    p_nz_test = 1.0 - 0.85
    p_nz_val = 0.85 - 0.78
    p_test = 1.0 - (1.0 - p_phi_test) * (1.0 - p_nz_test)
    p_train = (1.0 - p_phi_test - p_phi_val) * (1.0 - p_nz_test - p_nz_val)
    p_val = 1.0 - p_test - p_train
    return {"V_train": p_train, "V_val": p_val, "V_test": p_test}


def classify_t2_quat(q: np.ndarray) -> np.ndarray:
    """Antipodally invariant T2 classifier: 0=V_train, 1=V_val, 2=V_test.

    Uses phi = 2 * atan2(||u||, |w|) in [0, pi] and |n_z|, guaranteeing
    classify_t2_quat(q) == classify_t2_quat(-q) bit-for-bit across S^3
    (both SU(2)-disjoint and SO(3)-disjoint, including all boundaries).
    """
    q = np.asarray(q, dtype=np.float64)
    w_abs = np.abs(np.clip(q[..., 0], -1.0, 1.0))
    u = q[..., 1:]
    u_norm = np.linalg.norm(u, axis=-1)
    phi = 2.0 * np.arctan2(u_norm, w_abs)
    safe_u = np.where(u_norm < 1e-12, 1.0, u_norm)
    nz = np.where(u_norm < 1e-12, 0.0, np.abs(u[..., 2] / safe_u))

    in_test = ((phi >= 0.40 * math.pi) & (phi <= 0.60 * math.pi)) | (nz >= 0.85)
    in_val = (~in_test) & (
        ((phi >= 0.35 * math.pi) & (phi < 0.40 * math.pi))
        | ((nz >= 0.78) & (nz < 0.85))
    )
    cls = np.zeros(phi.shape, dtype=np.int64)
    cls = np.where(in_val, 1, cls)
    cls = np.where(in_test, 2, cls)
    return cls


def sample_t2_ops(
    rng: np.random.Generator, split: str, shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Sample Haar-restricted T2 ops returning (raw_v, unit_q) in split."""
    target_cls = {"train": 0, "val": 1, "test": 2}[split]
    total = int(np.prod(shape))
    buf: list[np.ndarray] = []
    have = 0
    while have < total:
        cand = sample_haar_su2(rng, (max(total * 4, 512),))
        keep = cand[classify_t2_quat(cand) == target_cls]
        buf.append(keep)
        have += keep.shape[0]
    q = np.concatenate(buf, axis=0)[:total].reshape((*shape, 4))
    v = log_su2(q)
    return v, q


def sample_t2_noncomm_pairs(
    rng: np.random.Generator,
    n_pairs: int = 512,
    min_so3_deg: float = 45.0,
    split: str = "test",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample (g, h) from `split` with certified e_SO3(gh, hg) >= min_so3_deg."""
    target_cls = {"train": 0, "val": 1, "test": 2}[split]
    gs: list[np.ndarray] = []
    hs: list[np.ndarray] = []
    seps: list[np.ndarray] = []
    have = 0
    while have < n_pairs:
        _, g = sample_t2_ops(rng, split, (max(n_pairs * 2, 256),))
        _, h = sample_t2_ops(rng, split, (g.shape[0],))
        sep = so3_angle_deg(quat_mul(g, h), quat_mul(h, g))
        mask = sep >= min_so3_deg
        gs.append(g[mask])
        hs.append(h[mask])
        seps.append(sep[mask])
        have += int(np.sum(mask))
    g_out = np.concatenate(gs, axis=0)[:n_pairs]
    h_out = np.concatenate(hs, axis=0)[:n_pairs]
    sep_out = np.concatenate(seps, axis=0)[:n_pairs]
    if not (
        np.all(classify_t2_quat(g_out) == target_cls)
        and np.all(classify_t2_quat(h_out) == target_cls)
    ):
        raise RuntimeError(f"Noncomm pair sampler violated partition {split!r}")
    if float(np.min(sep_out)) < min_so3_deg:
        raise RuntimeError("Noncomm pair sampler violated min_so3_deg")
    return g_out, h_out, sep_out


def sample_t2_same_axis_pairs(
    rng: np.random.Generator, n_pairs: int = 512, split: str = "test"
) -> tuple[np.ndarray, np.ndarray]:
    """Sample commuting same-axis (g, h) pairs strictly inside `split` (e_SO3(gh,hg)==0)."""
    target_cls = {"train": 0, "val": 1, "test": 2}[split]
    gs: list[np.ndarray] = []
    hs: list[np.ndarray] = []
    have = 0
    while have < n_pairs:
        batch = max(n_pairs * 2, 128)
        _, g = sample_t2_ops(rng, split, (batch,))
        v_g = log_su2(g)
        norms = np.linalg.norm(v_g, axis=-1, keepdims=True)
        rand_ax = rng.normal(size=(batch, 3))
        rand_ax = rand_ax / np.maximum(np.linalg.norm(rand_ax, axis=-1, keepdims=True), 1e-12)
        axis = np.where(norms < 1e-12, rand_ax, v_g / np.maximum(norms, 1e-12))
        if split == "test":
            phi_h = rng.uniform(0.40 * math.pi, 0.60 * math.pi, size=batch)
        elif split == "val":
            phi_h = rng.uniform(0.35 * math.pi, 0.40 * math.pi, size=batch)
        else:
            # Train phi complement: [0, 0.35 pi) U (0.60 pi, pi].
            lo_pick = rng.uniform(0.0, 0.75, size=batch) < 0.35
            phi_h = np.where(
                lo_pick,
                rng.uniform(0.0, 0.35 * math.pi, size=batch),
                rng.uniform(0.60 * math.pi, math.pi, size=batch),
            )
        branch = rng.integers(0, 2, size=batch)
        theta_h = np.where(branch == 0, phi_h, 2.0 * math.pi - phi_h)
        h = lift_su2(axis * theta_h[:, None])
        keep = (classify_t2_quat(g) == target_cls) & (classify_t2_quat(h) == target_cls)
        gs.append(g[keep])
        hs.append(h[keep])
        have += int(np.sum(keep))
    g_out = np.concatenate(gs, axis=0)[:n_pairs]
    h_out = np.concatenate(hs, axis=0)[:n_pairs]
    if not (
        np.all(classify_t2_quat(g_out) == target_cls)
        and np.all(classify_t2_quat(h_out) == target_cls)
    ):
        raise RuntimeError(f"Same-axis pair sampler violated partition {split!r}")
    if float(np.max(so3_angle_deg(quat_mul(g_out, h_out), quat_mul(h_out, g_out)))) >= 1e-10:
        raise RuntimeError("Same-axis pair sampler violated commuting angle control")
    return g_out, h_out


def t3_op_splits(n: int) -> dict[str, list[int]]:
    """Deterministic disjoint op splits for Z_64 and Z_512 (gcd(train) == 1)."""
    if n == 8:
        # Z_8 splits by disjoint (s_0, word) trajectories via generate_z8_disjoint_splits.
        return {"train": list(range(8)), "val": list(range(8)), "test": list(range(8))}
    if n not in (64, 512):
        raise ValueError(f"Unsupported Z_n modulus: {n}")
    rng = np.random.default_rng(891700 + n)
    perm = rng.permutation(n).tolist()
    n_train = int(round(0.70 * n))
    n_val = int(round(0.10 * n))
    train = sorted(perm[:n_train])
    val = sorted(perm[n_train : n_train + n_val])
    test = sorted(perm[n_train + n_val :])
    g = 0
    for op in train:
        g = math.gcd(g, op)
    if math.gcd(g, n) != 1:
        raise RuntimeError(f"Train ops do not generate Z_{n}")
    return {"train": train, "val": val, "test": test}


def generate_z8_disjoint_splits(
    seed: int = 891701,
) -> dict[int, dict[str, list[tuple[int, tuple[int, ...]]]]]:
    """Construct and verify strictly disjoint Z_8 (s_0, word) splits for d=1,2,4,16,64."""
    rng = np.random.default_rng(seed)
    out: dict[int, dict[str, list[tuple[int, tuple[int, ...]]]]] = {}

    # d = 1: exact partition of all 8 * 8 = 64 pairs -> 45 / 6 / 13.
    all_d1 = [(s0, (a1,)) for s0 in range(8) for a1 in range(8)]
    p1 = rng.permutation(len(all_d1))
    d1_items = [all_d1[i] for i in p1]
    out[1] = {"train": d1_items[:45], "val": d1_items[45:51], "test": d1_items[51:]}

    # d = 2: exact partition of all 8 * 64 = 512 pairs -> 358 / 51 / 103.
    all_d2 = [
        (s0, (a1, a2)) for s0 in range(8) for a1 in range(8) for a2 in range(8)
    ]
    p2 = rng.permutation(len(all_d2))
    d2_items = [all_d2[i] for i in p2]
    out[2] = {"train": d2_items[:358], "val": d2_items[358:409], "test": d2_items[409:]}

    # d = 4, 16, 64: unique disjoint samples (train 4096 / val 1024 / test 2048 at d=4;
    # val 1024 / test 2048 at eval-only depths d=16, 64 with balanced final residues).
    depth_sizes = (
        (4, (4096, 1024, 2048)),
        (16, (0, 1024, 2048)),
        (64, (0, 1024, 2048)),
    )
    for d, (n_tr, n_va, n_te) in depth_sizes:
        seen: set[tuple[int, tuple[int, ...]]] = set()

        def draw_unique(count: int, balance_final: bool) -> list[tuple[int, tuple[int, ...]]]:
            if count == 0:
                return []
            res: list[tuple[int, tuple[int, ...]]] = []
            per_r = count // 8 if balance_final else 0
            if balance_final:
                targets: list[int | None] = [r for r in range(8) for _ in range(per_r)]
            else:
                targets = [None] * count
            for tgt in targets:
                while True:
                    ops = tuple(int(x) for x in rng.integers(0, 8, size=d))
                    if tgt is None:
                        s0 = int(rng.integers(0, 8))
                    else:
                        s0 = int((tgt - sum(ops)) % 8)
                    key = (s0, ops)
                    if key not in seen:
                        seen.add(key)
                        res.append(key)
                        break
            return res

        tr_list = draw_unique(n_tr, balance_final=False)
        va_list = draw_unique(n_va, balance_final=True)
        te_list = draw_unique(n_te, balance_final=True)
        out[d] = {"train": tr_list, "val": va_list, "test": te_list}

    # Verify strict pairwise disjointness at every depth.
    for d, sp in out.items():
        s_tr, s_va, s_te = set(sp["train"]), set(sp["val"]), set(sp["test"])
        if not (s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)):
            raise RuntimeError(f"Z_8 split overlap detected at d={d}")
    return out


def get_canonical_z8_splits() -> dict[int, dict[str, list[tuple[int, tuple[int, ...]]]]]:
    """Return the ONE fixed canonical disjoint Z_8 split shared across all seeds."""
    return generate_z8_disjoint_splits(seed=Z8_CANONICAL_SEED)


def z8_final_residues(trajs: list[tuple[int, tuple[int, ...]]]) -> np.ndarray:
    """Compute exact final Z_8 residues for a list of (s_0, word) tuples."""
    return np.array([(s0 + sum(ops)) % 8 for s0, ops in trajs], dtype=np.int64)


def sample_t3_balanced_test(
    rng: np.random.Generator, n: int, depth: int, n_test: int = 2048
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample T3 test trajectories with EXACTLY balanced final residues (Z_64 / Z_512 only).

    Z_8 MUST consume get_canonical_z8_splits() directly to preserve strict trajectory
    disjointness and uniqueness across train/val/test (#6362).
    """
    if n == 8:
        raise ValueError(
            "Generic resampling is forbidden for Z_8; use get_canonical_z8_splits()."
        )
    if n_test % n != 0:
        raise ValueError(f"n_test={n_test} must be divisible by n={n} for exact balancing")
    ops_pool = np.asarray(t3_op_splits(n)["test"], dtype=np.int64)
    idx = rng.integers(0, ops_pool.size, size=(n_test, depth))
    words = ops_pool[idx]
    targets = np.repeat(np.arange(n, dtype=np.int64), n_test // n)
    rng.shuffle(targets)
    word_sums = np.sum(words, axis=1) % n
    s0 = (targets - word_sums) % n
    y_final = (s0 + word_sums) % n
    return s0, words, y_final


def verify_balanced_residues(y_true: np.ndarray, n: int) -> bool:
    """Verify every residue 0..n-1 occurs with identical exact count N / n."""
    y = np.asarray(y_true, dtype=np.int64)
    if y.ndim != 1 or y.size == 0 or (y.size % n != 0):
        return False
    counts = np.bincount(y, minlength=n)
    return bool(counts.size == n and np.all(counts == (y.size // n)))


def v3_pigeonhole_bound(n: int, bits: int) -> float:
    """Exact upper bound min(1, 2^b / n) on balanced residues without bypass."""
    if bits < 0:
        raise ValueError("bits must be non-negative")
    return min(1.0, (2.0**bits) / float(n))


def v3_bypass_detected(
    n: int, bits: int, exact_correct: int, n_test: int = 2048
) -> bool:
    """Deterministic exact pigeonhole bypass detector on balanced residues.

    With exactly N_test / n examples per residue and a deterministic decoder
    reading only a b-bit persistent state (<= 2^b distinct codes), any count
    exceeding (2^b) * (N_test // n) is mathematically impossible without bypass.
    """
    if n_test % n != 0:
        raise ValueError(f"n_test={n_test} must be divisible by n={n}")
    if exact_correct < 0 or exact_correct > n_test:
        raise ValueError(f"Invalid exact_correct={exact_correct} for n_test={n_test}")
    if (2**bits) >= n:
        return False
    max_possible = (2**bits) * (n_test // n)
    return exact_correct > max_possible


# ---------------------------------------------------------------------------
# Concrete locked 6-config grids & exact resource accounting (T1/T2 vs T3)
# ---------------------------------------------------------------------------


def _mlp1_params(d_in: int, h: int, d_out: int) -> int:
    return (d_in * h + h) + (h * d_out + d_out)


def _mlp2_params(d_in: int, h: int, d_out: int) -> int:
    return (d_in * h + h) + (h * h + h) + (h * d_out + d_out)


def _mlp1_macs(d_in: int, h: int, d_out: int) -> int:
    return d_in * h + h * d_out


def _mlp2_macs(d_in: int, h: int, d_out: int) -> int:
    return d_in * h + h * h + h * d_out


@dataclass(frozen=True)
class ArmArchSpec:
    """Locked concrete architecture tuple inside a 6-config tuning grid."""

    arm: str
    cap: str
    task: str
    arch_id: str
    spec: dict[str, Any]
    param_count: int
    model_bytes: int
    persistent_bits: int
    estimated_init_macs: int
    estimated_step_macs: int
    discrete_states: int | None
    start_encoder_type: str
    quantizer_spec: str
    decoder_input: str
    coverage_by_metric: dict[str, str]
    structural_max_outputs: int | None
    within_cap: bool
    eligibility_status: str


def _task_io_dims(task: str) -> tuple[int, int, int, str | None]:
    """Return (state_in_dim, op_in_dim, out_dim, manifold_or_none)."""
    if task == "T1_SO2":
        return 2, 1, 2, "SO2"
    if task == "T2_SU2":
        return 4, 3, 4, "SU2"
    if task == "T3_Z8":
        return 4, 4, 3, None
    if task == "T3_Z64":
        return 7, 7, 6, None
    if task == "T3_Z512":
        return 10, 10, 9, None
    raise ValueError(f"Unknown task: {task}")


def start_encoder_coverage_status(
    arm: str,
    spec: dict[str, Any],
    manifold: str,
    eps_deg: float,
    discrete_states: int,
) -> str:
    """Screen both total discrete count K^m and affine start-encoder region cap."""
    n_min, _ = min_discrete_outputs(manifold, eps_deg, 0.95)
    if discrete_states < n_min:
        return "INFEASIBLE_STATE_COUNT"
    if arm == "D-best":
        h_init = int(spec.get("h_init", 0))
        k = int(spec["K"])
        m = int(spec["m"])
        if h_init == 0 and k == 2:
            if affine_hyperplane_regions(manifold, m) < n_min:
                return "INFEASIBLE_START_ENCODER"
    return "FEASIBLE_NECESSARY_ONLY"


def compute_arm_resources(
    arm: str, cap: str, task: str, arch_id: str, spec: dict[str, Any]
) -> ArmArchSpec:
    """Compute exact fp32 model_bytes, persistent_bits, unified MAC estimates."""
    byte_cap, bit_cap = CAPS[cap]
    s_in, op_in, out_dim, manifold = _task_io_dims(task)
    is_t3 = task.startswith("T3_")

    discrete_states: int | None = None
    start_enc_type = "LINEAR"
    quantizer_spec = "NONE"
    decoder_input = "PERSISTENT_STATE_ONLY"
    coverage_by_metric: dict[str, str] = {}
    t3_dec_in_dim: int | None = None
    t3_init_h: int | None = None
    t3_tr_h: int | None = None

    if arm in ("R", "R-q"):
        h = int(spec["h_enc"])
        g_dim = 3 if task == "T2_SU2" else 1
        st_dim = 4 if task == "T2_SU2" else 2
        params = _mlp2_params(op_in, h, g_dim)
        init_macs = 0
        step_macs = _mlp2_macs(op_in, h, g_dim) + (16 if g_dim == 3 else 4)
        start_enc_type = "IDENTITY_MANIFOLD"
        if is_t3:
            h_init = int(spec["h_init"] if "h_init" in spec else spec["h_io"])
            h_dec = int(spec["h_dec"] if "h_dec" in spec else spec["h_io"])
            params += _mlp1_params(s_in, h_init, st_dim)
            params += _mlp1_params(st_dim, h_dec, out_dim)
            init_macs = _mlp1_macs(s_in, h_init, st_dim)
            step_macs += _mlp1_macs(st_dim, h_dec, out_dim)
            start_enc_type = f"MLP1_GELU_H{h_init}"
            t3_dec_in_dim = h_dec
        if arm == "R":
            p_bits = st_dim * int(spec["state_bits"])
            quantizer_spec = f"FP{int(spec['state_bits'])}_UNQUANTIZED"
        else:
            p_bits = int(spec["quant_bits"])
            discrete_states = 2**p_bits
            decoder_input = "POST_QUANTIZED_PERSISTENT_STATE_ONLY"
            quantizer_spec = (
                f"HOPF_UNIFORM_{p_bits}B_STE_0B"
                if task == "T2_SU2"
                else f"ANGLE_UNIFORM_{p_bits}B_STE_0B"
            )
    elif arm in ("L-bil", "L-bil-n"):
        d = int(spec["d"])
        r = int(spec["r"])
        h_op = int(spec["h_op"])
        p_bits = d * int(spec["state_bits"])
        params = (
            (s_in * d + d)
            + _mlp1_params(op_in, h_op, r)
            + (r * d * d + d)
            + (d * out_dim + out_dim)
        )
        init_macs = s_in * d
        step_macs = _mlp1_macs(op_in, h_op, r) + r * d * d + d * d + d * out_dim
        quantizer_spec = f"FP{int(spec['state_bits'])}_STATE"
    elif arm == "L-mat-n":
        d = int(spec["d"])
        h_op = int(spec["h_op"])
        p_bits = d * int(spec["state_bits"])
        params = (
            (s_in * d + d)
            + _mlp1_params(op_in, h_op, d * d)
            + (d * out_dim + out_dim)
        )
        init_macs = s_in * d
        # 5 power iterations for spectral norm (~10 d^2) + apply (d^2) + readout.
        step_macs = _mlp1_macs(op_in, h_op, d * d) + 11 * d * d + d * out_dim
        quantizer_spec = f"FP{int(spec['state_bits'])}_SPECTRAL_5PI"
    elif arm == "L-orth":
        d = int(spec["d"])
        h_op = int(spec["h_op"])
        skew_dim = d * (d - 1) // 2
        p_bits = d * int(spec["state_bits"])
        params = (
            (s_in * d + d)
            + _mlp1_params(op_in, h_op, skew_dim)
            + (d * out_dim + out_dim)
        )
        init_macs = s_in * d
        # Pade [13/13] scaling-and-squaring matrix_exp estimate (~6 d^3) + apply + readout.
        step_macs = _mlp1_macs(op_in, h_op, skew_dim) + 6 * d * d * d + d * d + d * out_dim
        quantizer_spec = f"FP{int(spec['state_bits'])}_PADE13_SKEW_EXP"
    elif arm == "D-best":
        m = int(spec["m"])
        k = int(spec["K"])
        e_dim = int(spec["e_dim"])
        h_init = int(spec.get("h_init", 0))
        h_op = int(spec["h_op"])
        e_op = int(spec["e_op"])
        h_tr = int(spec["h_tr"])
        bits_per_slot = int(math.ceil(math.log2(k)))
        p_bits = m * bits_per_slot
        logits_dim = m if k == 2 else m * k
        codebook_params = m * e_dim if k == 2 else m * k * e_dim
        state_emb_dim = m * e_dim
        if h_init > 0:
            init_params = _mlp1_params(s_in, h_init, logits_dim)
            init_macs = _mlp1_macs(s_in, h_init, logits_dim)
            start_enc_type = f"MLP1_GELU_H{h_init}"
        else:
            init_params = s_in * logits_dim + logits_dim
            init_macs = s_in * logits_dim
            start_enc_type = "AFFINE_LINEAR"
        params = (
            codebook_params
            + init_params
            + _mlp1_params(op_in, h_op, e_op)
            + _mlp1_params(state_emb_dim + e_op, h_tr, logits_dim)
            + (state_emb_dim * out_dim + out_dim)
        )
        step_macs = (
            _mlp1_macs(op_in, h_op, e_op)
            + _mlp1_macs(state_emb_dim + e_op, h_tr, logits_dim)
            + state_emb_dim * out_dim
        )
        discrete_states = k**m
        decoder_input = "POST_QUANTIZED_PERSISTENT_STATE_ONLY"
        quantizer_spec = (
            f"HARD_SIGN_STE_{m}x1B" if k == 2 else f"HARD_ARGMAX_STE_{m}x{k}"
        )
        if is_t3:
            t3_dec_in_dim = state_emb_dim
            t3_init_h = h_init if h_init > 0 else s_in
            t3_tr_h = h_tr
    elif arm == "D-hybrid":
        m = int(spec["m"])
        k = int(spec["K"])
        e_dim = int(spec["e_dim"])
        h_init = int(spec.get("h_init", 0))
        h_op = int(spec["h_op"])
        e_op = int(spec["e_op"])
        h_tr = int(spec["h_tr"])
        s_bits = int(spec["state_bits"])
        p_bits = m * k * s_bits
        logits_dim = m * k
        state_emb_dim = m * e_dim
        if h_init > 0:
            init_params = _mlp1_params(s_in, h_init, logits_dim)
            init_macs = _mlp1_macs(s_in, h_init, logits_dim)
            start_enc_type = f"MLP1_GELU_H{h_init}"
        else:
            init_params = s_in * logits_dim + logits_dim
            init_macs = s_in * logits_dim
            start_enc_type = "AFFINE_LINEAR"
        params = (
            (m * k * e_dim)
            + init_params
            + _mlp1_params(op_in, h_op, e_op)
            + _mlp1_params(state_emb_dim + e_op, h_tr, logits_dim)
            + (state_emb_dim * out_dim + out_dim)
        )
        step_macs = (
            _mlp1_macs(op_in, h_op, e_op)
            + _mlp1_macs(state_emb_dim + e_op, h_tr, logits_dim)
            + m * k * e_dim
            + state_emb_dim * out_dim
        )
        quantizer_spec = f"SOFT_MIXTURE_FP{s_bits}_CHARGED"
    elif arm == "U":
        d = int(spec["d"])
        h_op = int(spec["h_op"])
        u_dim = int(spec["u_dim"])
        h_dec = int(spec.get("h_dec", 0))
        q_bits = int(spec.get("quant_bits_per_dim", spec.get("state_bits", 32)))
        p_bits = d * q_bits
        gru_params = 3 * (u_dim * d + d * d + 2 * d)
        if h_dec > 0:
            dec_params = _mlp1_params(d, h_dec, out_dim)
            dec_macs = _mlp1_macs(d, h_dec, out_dim)
        else:
            dec_params = d * out_dim + out_dim
            dec_macs = d * out_dim
        params = (
            (s_in * d + d)
            + _mlp1_params(op_in, h_op, u_dim)
            + gru_params
            + dec_params
        )
        init_macs = s_in * d
        step_macs = _mlp1_macs(op_in, h_op, u_dim) + 3 * (u_dim * d + d * d) + dec_macs
        if is_t3:
            t3_dec_in_dim = h_dec if h_dec > 0 else d
        if "quant_bits_per_dim" in spec:
            decoder_input = "POST_QUANTIZED_PERSISTENT_STATE_ONLY"
            quantizer_spec = f"UNIFORM_TANH_{d}x{q_bits}B_STE_0B"
            discrete_states = 2**p_bits
        else:
            quantizer_spec = f"FP{q_bits}_GRU_STATE"
    else:
        raise ValueError(f"Unknown arm: {arm}")

    # Per-metric coverage preflight for discrete continuous-task arms.
    if manifold is not None and discrete_states is not None:
        if manifold == "SO2":
            checks = (("SO2_5deg", "SO2", 5.0), ("SO2_1deg", "SO2", 1.0))
        else:
            checks = (
                ("SU2_10deg", "SU2", 10.0),
                ("SO3_10deg", "SO3", 10.0),
                ("SU2_1deg", "SU2", 1.0),
                ("SO3_1deg", "SO3", 1.0),
            )
        for key, man, eps in checks:
            coverage_by_metric[key] = start_encoder_coverage_status(
                arm, spec, man, eps, discrete_states
            )

    # Structural cardinality screen for T3 (hyperplane region bound, #6361).
    structural_max_outputs: int | None = None
    t3_card_ok = True
    if is_t3:
        n_mod = 2**out_dim
        min_needed = int(math.ceil(0.99 * n_mod))
        caps_list = [n_mod, 2**p_bits]
        if t3_dec_in_dim is not None:
            caps_list.append(affine_binary_orthants(t3_dec_in_dim, out_dim))
        if t3_init_h is not None:
            caps_list.append(affine_binary_orthants(t3_init_h, p_bits))
        if t3_tr_h is not None:
            caps_list.append(affine_binary_orthants(t3_tr_h, p_bits))
        structural_max_outputs = min(caps_list)
        if p_bits >= out_dim and structural_max_outputs < min_needed:
            t3_card_ok = False
        coverage_by_metric["T3_structural"] = (
            "FEASIBLE_STRUCTURAL" if t3_card_ok else "INFEASIBLE_STRUCTURAL_CARDINALITY"
        )

    model_bytes = 4 * params
    within_cap = (model_bytes <= byte_cap) and (p_bits <= bit_cap)
    # Ceiling feasibility check for T1/T2 eligibility.
    if manifold == "SO2":
        ceil_keys: tuple[str, ...] = ("SO2_5deg",)
    elif manifold == "SU2":
        ceil_keys = ("SU2_10deg", "SO3_10deg")
    else:
        ceil_keys = ()
    ceil_ok = all(
        coverage_by_metric.get(k, "FEASIBLE_NECESSARY_ONLY") == "FEASIBLE_NECESSARY_ONLY"
        for k in ceil_keys
    )
    if not within_cap:
        elig = "EXCEEDS_CAP"
    elif not ceil_ok:
        elig = "INFEASIBLE_CEILING"
    elif not t3_card_ok:
        elig = "INFEASIBLE_STRUCTURAL_CARDINALITY"
    else:
        elig = "ELIGIBLE"

    return ArmArchSpec(
        arm=arm,
        cap=cap,
        task=task,
        arch_id=arch_id,
        spec=dict(spec),
        param_count=params,
        model_bytes=model_bytes,
        persistent_bits=p_bits,
        estimated_init_macs=init_macs,
        estimated_step_macs=step_macs,
        discrete_states=discrete_states,
        start_encoder_type=start_enc_type,
        quantizer_spec=quantizer_spec,
        decoder_input=decoder_input,
        coverage_by_metric=coverage_by_metric,
        structural_max_outputs=structural_max_outputs,
        within_cap=within_cap,
        eligibility_status=elig,
    )


def locked_t1_t2_arch_specs() -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Locked 3-arch (x 2 LR = 6 configs) grids for continuous T1_SO2 and T2_SU2."""
    return {
        "C_small": {
            "R": [
                {"arch_id": "a1", "h_enc": 12, "state_bits": 16},
                {"arch_id": "a2", "h_enc": 16, "state_bits": 16},
                {"arch_id": "a3", "h_enc": 18, "state_bits": 16},
            ],
            "R-q": [
                {"arch_id": "a1", "h_enc": 12, "quant_bits": 12},
                {"arch_id": "a2", "h_enc": 16, "quant_bits": 16},
                {"arch_id": "a3", "h_enc": 18, "quant_bits": 24},
            ],
            "L-bil": [
                {"arch_id": "a1", "d": 2, "r": 4, "h_op": 16, "state_bits": 32},
                {"arch_id": "a2", "d": 4, "r": 6, "h_op": 14, "state_bits": 16},
                {"arch_id": "a3", "d": 4, "r": 12, "h_op": 12, "state_bits": 16},
            ],
            "L-bil-n": [
                {"arch_id": "a1", "d": 2, "r": 4, "h_op": 16, "state_bits": 32},
                {"arch_id": "a2", "d": 4, "r": 6, "h_op": 14, "state_bits": 16},
                {"arch_id": "a3", "d": 4, "r": 12, "h_op": 12, "state_bits": 16},
            ],
            "L-mat-n": [
                {"arch_id": "a1", "d": 2, "h_op": 24, "state_bits": 32},
                {"arch_id": "a2", "d": 4, "h_op": 12, "state_bits": 16},
                {"arch_id": "a3", "d": 4, "h_op": 16, "state_bits": 16},
            ],
            "L-orth": [
                {"arch_id": "a1", "d": 2, "h_op": 24, "state_bits": 32},
                {"arch_id": "a2", "d": 4, "h_op": 16, "state_bits": 16},
                {"arch_id": "a3", "d": 4, "h_op": 24, "state_bits": 16},
            ],
            "D-best": [
                {
                    "arch_id": "a1",
                    "m": 12,
                    "K": 2,
                    "e_dim": 1,
                    "h_init": 8,
                    "h_op": 6,
                    "e_op": 4,
                    "h_tr": 8,
                },
                {
                    "arch_id": "a2",
                    "m": 14,
                    "K": 2,
                    "e_dim": 1,
                    "h_init": 8,
                    "h_op": 6,
                    "e_op": 4,
                    "h_tr": 6,
                },
                {
                    "arch_id": "a3",
                    "m": 16,
                    "K": 2,
                    "e_dim": 1,
                    "h_init": 6,
                    "h_op": 5,
                    "e_op": 4,
                    "h_tr": 6,
                },
            ],
            "D-hybrid": [
                {
                    "arch_id": "a1",
                    "m": 2,
                    "K": 2,
                    "e_dim": 4,
                    "h_init": 8,
                    "h_op": 12,
                    "e_op": 6,
                    "h_tr": 12,
                    "state_bits": 16,
                },
                {
                    "arch_id": "a2",
                    "m": 1,
                    "K": 4,
                    "e_dim": 4,
                    "h_init": 8,
                    "h_op": 12,
                    "e_op": 6,
                    "h_tr": 12,
                    "state_bits": 16,
                },
                {
                    "arch_id": "a3",
                    "m": 1,
                    "K": 2,
                    "e_dim": 4,
                    "h_init": 8,
                    "h_op": 14,
                    "e_op": 6,
                    "h_tr": 14,
                    "state_bits": 32,
                },
            ],
            "U": [
                {"arch_id": "a1", "d": 2, "h_op": 16, "u_dim": 8, "state_bits": 32},
                {"arch_id": "a2", "d": 4, "h_op": 12, "u_dim": 8, "state_bits": 16},
                {"arch_id": "a3", "d": 4, "h_op": 16, "u_dim": 10, "state_bits": 16},
            ],
        },
        "C_mid": {
            "R": [
                {"arch_id": "a1", "h_enc": 32, "state_bits": 32},
                {"arch_id": "a2", "h_enc": 48, "state_bits": 32},
                {"arch_id": "a3", "h_enc": 56, "state_bits": 32},
            ],
            "R-q": [
                {"arch_id": "a1", "h_enc": 32, "quant_bits": 16},
                {"arch_id": "a2", "h_enc": 48, "quant_bits": 24},
                {"arch_id": "a3", "h_enc": 56, "quant_bits": 32},
            ],
            "L-bil": [
                {"arch_id": "a1", "d": 4, "r": 24, "h_op": 48, "state_bits": 32},
                {"arch_id": "a2", "d": 8, "r": 24, "h_op": 36, "state_bits": 16},
                {"arch_id": "a3", "d": 8, "r": 36, "h_op": 32, "state_bits": 16},
            ],
            "L-bil-n": [
                {"arch_id": "a1", "d": 4, "r": 24, "h_op": 48, "state_bits": 32},
                {"arch_id": "a2", "d": 8, "r": 24, "h_op": 36, "state_bits": 16},
                {"arch_id": "a3", "d": 8, "r": 36, "h_op": 32, "state_bits": 16},
            ],
            "L-mat-n": [
                {"arch_id": "a1", "d": 4, "h_op": 64, "state_bits": 32},
                {"arch_id": "a2", "d": 8, "h_op": 36, "state_bits": 16},
                {"arch_id": "a3", "d": 8, "h_op": 48, "state_bits": 16},
            ],
            "L-orth": [
                {"arch_id": "a1", "d": 4, "h_op": 64, "state_bits": 32},
                {"arch_id": "a2", "d": 8, "h_op": 48, "state_bits": 16},
                {"arch_id": "a3", "d": 8, "h_op": 64, "state_bits": 16},
            ],
            "D-best": [
                {
                    "arch_id": "a1",
                    "m": 24,
                    "K": 2,
                    "e_dim": 2,
                    "h_init": 24,
                    "h_op": 20,
                    "e_op": 16,
                    "h_tr": 28,
                },
                {
                    "arch_id": "a2",
                    "m": 8,
                    "K": 8,
                    "e_dim": 4,
                    "h_init": 16,
                    "h_op": 18,
                    "e_op": 14,
                    "h_tr": 18,
                },
                {
                    "arch_id": "a3",
                    "m": 6,
                    "K": 16,
                    "e_dim": 4,
                    "h_init": 12,
                    "h_op": 14,
                    "e_op": 12,
                    "h_tr": 12,
                },
            ],
            "D-hybrid": [
                {
                    "arch_id": "a1",
                    "m": 2,
                    "K": 4,
                    "e_dim": 8,
                    "h_init": 24,
                    "h_op": 32,
                    "e_op": 16,
                    "h_tr": 32,
                    "state_bits": 16,
                },
                {
                    "arch_id": "a2",
                    "m": 4,
                    "K": 2,
                    "e_dim": 8,
                    "h_init": 24,
                    "h_op": 32,
                    "e_op": 16,
                    "h_tr": 32,
                    "state_bits": 16,
                },
                {
                    "arch_id": "a3",
                    "m": 2,
                    "K": 2,
                    "e_dim": 8,
                    "h_init": 24,
                    "h_op": 32,
                    "e_op": 16,
                    "h_tr": 48,
                    "state_bits": 32,
                },
            ],
            "U": [
                {"arch_id": "a1", "d": 4, "h_op": 48, "u_dim": 24, "state_bits": 32},
                {"arch_id": "a2", "d": 8, "h_op": 48, "u_dim": 24, "state_bits": 16},
                {"arch_id": "a3", "d": 8, "h_op": 64, "u_dim": 32, "state_bits": 16},
            ],
        },
        "C_large": {
            "R": [
                {"arch_id": "a1", "h_enc": 96, "state_bits": 32},
                {"arch_id": "a2", "h_enc": 128, "state_bits": 32},
                {"arch_id": "a3", "h_enc": 160, "state_bits": 32},
            ],
            "R-q": [
                {"arch_id": "a1", "h_enc": 96, "quant_bits": 24},
                {"arch_id": "a2", "h_enc": 128, "quant_bits": 32},
                {"arch_id": "a3", "h_enc": 160, "quant_bits": 48},
            ],
            "L-bil": [
                {"arch_id": "a1", "d": 8, "r": 64, "h_op": 128, "state_bits": 32},
                {"arch_id": "a2", "d": 16, "r": 64, "h_op": 96, "state_bits": 16},
                {"arch_id": "a3", "d": 16, "r": 96, "h_op": 64, "state_bits": 16},
            ],
            "L-bil-n": [
                {"arch_id": "a1", "d": 8, "r": 64, "h_op": 128, "state_bits": 32},
                {"arch_id": "a2", "d": 16, "r": 64, "h_op": 96, "state_bits": 16},
                {"arch_id": "a3", "d": 16, "r": 96, "h_op": 64, "state_bits": 16},
            ],
            "L-mat-n": [
                {"arch_id": "a1", "d": 8, "h_op": 160, "state_bits": 32},
                {"arch_id": "a2", "d": 16, "h_op": 80, "state_bits": 16},
                {"arch_id": "a3", "d": 16, "h_op": 112, "state_bits": 16},
            ],
            "L-orth": [
                {"arch_id": "a1", "d": 8, "h_op": 160, "state_bits": 32},
                {"arch_id": "a2", "d": 16, "h_op": 128, "state_bits": 16},
                {"arch_id": "a3", "d": 16, "h_op": 192, "state_bits": 16},
            ],
            "D-best": [
                {
                    "arch_id": "a1",
                    "m": 32,
                    "K": 2,
                    "e_dim": 4,
                    "h_init": 64,
                    "h_op": 64,
                    "e_op": 32,
                    "h_tr": 96,
                },
                {
                    "arch_id": "a2",
                    "m": 8,
                    "K": 16,
                    "e_dim": 8,
                    "h_init": 64,
                    "h_op": 64,
                    "e_op": 32,
                    "h_tr": 80,
                },
                {
                    "arch_id": "a3",
                    "m": 4,
                    "K": 64,
                    "e_dim": 8,
                    "h_init": 36,
                    "h_op": 48,
                    "e_op": 32,
                    "h_tr": 56,
                },
            ],
            "D-hybrid": [
                {
                    "arch_id": "a1",
                    "m": 4,
                    "K": 4,
                    "e_dim": 16,
                    "h_init": 48,
                    "h_op": 64,
                    "e_op": 32,
                    "h_tr": 96,
                    "state_bits": 16,
                },
                {
                    "arch_id": "a2",
                    "m": 2,
                    "K": 8,
                    "e_dim": 16,
                    "h_init": 48,
                    "h_op": 64,
                    "e_op": 32,
                    "h_tr": 96,
                    "state_bits": 16,
                },
                {
                    "arch_id": "a3",
                    "m": 2,
                    "K": 4,
                    "e_dim": 16,
                    "h_init": 48,
                    "h_op": 64,
                    "e_op": 32,
                    "h_tr": 96,
                    "state_bits": 32,
                },
            ],
            "U": [
                {"arch_id": "a1", "d": 8, "h_op": 128, "u_dim": 64, "state_bits": 32},
                {"arch_id": "a2", "d": 16, "h_op": 128, "u_dim": 64, "state_bits": 16},
                {"arch_id": "a3", "d": 16, "h_op": 160, "u_dim": 96, "state_bits": 16},
            ],
        },
    }


def t3_v3_arch_specs(
    cap: str, arm: str, b: int
) -> tuple[str, list[dict[str, Any]]]:
    """Return (status, 3-arch list) for a specific T3 (cap, arm, b) V3 sweep cell."""
    if arm == "R":
        if b not in (32, 64):
            return "NOT_APPLICABLE_UNQUANTIZED", []
        s_bits = b // 2  # SO(2) unit vector: 2 x fp16 (32b) or 2 x fp32 (64b).
        if cap == "C_small":
            return "AUDITED", [
                {"arch_id": "a1", "h_enc": 6, "h_init": 6, "h_dec": 9, "state_bits": s_bits},
                {"arch_id": "a2", "h_enc": 8, "h_init": 6, "h_dec": 9, "state_bits": s_bits},
                {"arch_id": "a3", "h_enc": 10, "h_init": 6, "h_dec": 9, "state_bits": s_bits},
            ]
        if cap == "C_mid":
            return "AUDITED", [
                {"arch_id": "a1", "h_enc": 32, "h_io": 16, "state_bits": s_bits},
                {"arch_id": "a2", "h_enc": 44, "h_io": 16, "state_bits": s_bits},
                {"arch_id": "a3", "h_enc": 52, "h_io": 16, "state_bits": s_bits},
            ]
        return "AUDITED", [
            {"arch_id": "a1", "h_enc": 96, "h_io": 48, "state_bits": s_bits},
            {"arch_id": "a2", "h_enc": 128, "h_io": 48, "state_bits": s_bits},
            {"arch_id": "a3", "h_enc": 160, "h_io": 48, "state_bits": s_bits},
        ]

    if arm == "R-q":
        if cap == "C_small":
            return "AUDITED", [
                {"arch_id": "a1", "h_enc": 6, "h_init": 6, "h_dec": 9, "quant_bits": b},
                {"arch_id": "a2", "h_enc": 8, "h_init": 6, "h_dec": 9, "quant_bits": b},
                {"arch_id": "a3", "h_enc": 10, "h_init": 6, "h_dec": 9, "quant_bits": b},
            ]
        if cap == "C_mid":
            return "AUDITED", [
                {"arch_id": "a1", "h_enc": 32, "h_io": 16, "quant_bits": b},
                {"arch_id": "a2", "h_enc": 44, "h_io": 16, "quant_bits": b},
                {"arch_id": "a3", "h_enc": 52, "h_io": 16, "quant_bits": b},
            ]
        return "AUDITED", [
            {"arch_id": "a1", "h_enc": 96, "h_io": 48, "quant_bits": b},
            {"arch_id": "a2", "h_enc": 128, "h_io": 48, "quant_bits": b},
            {"arch_id": "a3", "h_enc": 160, "h_io": 48, "quant_bits": b},
        ]

    if arm == "U":
        d, qb = U_V3_QUANT_LAYOUT[b]
        if cap == "C_small":
            return "AUDITED", [
                {
                    "arch_id": "a1",
                    "d": d,
                    "h_op": 6,
                    "u_dim": 4,
                    "h_dec": 9,
                    "quant_bits_per_dim": qb,
                },
                {
                    "arch_id": "a2",
                    "d": d,
                    "h_op": 8,
                    "u_dim": 5,
                    "h_dec": 9,
                    "quant_bits_per_dim": qb,
                },
                {
                    "arch_id": "a3",
                    "d": d,
                    "h_op": 9,
                    "u_dim": 6,
                    "h_dec": 9,
                    "quant_bits_per_dim": qb,
                },
            ]
        if cap == "C_mid":
            return "AUDITED", [
                {
                    "arch_id": "a1",
                    "d": d,
                    "h_op": 36,
                    "u_dim": 24,
                    "h_dec": 16,
                    "quant_bits_per_dim": qb,
                },
                {
                    "arch_id": "a2",
                    "d": d,
                    "h_op": 48,
                    "u_dim": 28,
                    "h_dec": 16,
                    "quant_bits_per_dim": qb,
                },
                {
                    "arch_id": "a3",
                    "d": d,
                    "h_op": 64,
                    "u_dim": 32,
                    "h_dec": 16,
                    "quant_bits_per_dim": qb,
                },
            ]
        return "AUDITED", [
            {
                "arch_id": "a1",
                "d": d,
                "h_op": 96,
                "u_dim": 48,
                "h_dec": 32,
                "quant_bits_per_dim": qb,
            },
            {
                "arch_id": "a2",
                "d": d,
                "h_op": 128,
                "u_dim": 64,
                "h_dec": 32,
                "quant_bits_per_dim": qb,
            },
            {
                "arch_id": "a3",
                "d": d,
                "h_op": 160,
                "u_dim": 80,
                "h_dec": 32,
                "quant_bits_per_dim": qb,
            },
        ]

    if arm == "D-best":
        if cap == "C_small":
            if b >= 32:
                return "EXCEEDS_BYTE_CAP_AT_B", []
            if b == 16:
                return "AUDITED", [
                    {
                        "arch_id": "a1",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 3,
                        "h_op": 3,
                        "e_op": 3,
                        "h_tr": 3,
                    },
                    {
                        "arch_id": "a2",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 4,
                        "h_op": 3,
                        "e_op": 3,
                        "h_tr": 3,
                    },
                    {
                        "arch_id": "a3",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 3,
                        "h_op": 4,
                        "e_op": 3,
                        "h_tr": 4,
                    },
                ]
            if b == 12:
                return "AUDITED", [
                    {
                        "arch_id": "a1",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 4,
                        "h_op": 3,
                        "e_op": 3,
                        "h_tr": 4,
                    },
                    {
                        "arch_id": "a2",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 4,
                        "h_op": 4,
                        "e_op": 3,
                        "h_tr": 4,
                    },
                    {
                        "arch_id": "a3",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 5,
                        "h_op": 3,
                        "e_op": 3,
                        "h_tr": 4,
                    },
                ]
            if b == 9:
                return "AUDITED", [
                    {
                        "arch_id": "a1",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 8,
                        "h_op": 3,
                        "e_op": 3,
                        "h_tr": 8,
                    },
                    {
                        "arch_id": "a2",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 8,
                        "h_op": 4,
                        "e_op": 3,
                        "h_tr": 8,
                    },
                    {
                        "arch_id": "a3",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 9,
                        "h_op": 2,
                        "e_op": 2,
                        "h_tr": 8,
                    },
                ]
            if b in (6, 8):
                return "AUDITED", [
                    {
                        "arch_id": "a1",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 6,
                        "h_op": 4,
                        "e_op": 4,
                        "h_tr": 6,
                    },
                    {
                        "arch_id": "a2",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 7,
                        "h_op": 4,
                        "e_op": 4,
                        "h_tr": 6,
                    },
                    {
                        "arch_id": "a3",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 7,
                        "h_op": 4,
                        "e_op": 4,
                        "h_tr": 7,
                    },
                ]
            return "AUDITED", [
                {
                    "arch_id": "a1",
                    "m": b,
                    "K": 2,
                    "e_dim": 1,
                    "h_init": 4,
                    "h_op": 4,
                    "e_op": 4,
                    "h_tr": 4,
                },
                {
                    "arch_id": "a2",
                    "m": b,
                    "K": 2,
                    "e_dim": 1,
                    "h_init": 5,
                    "h_op": 5,
                    "e_op": 4,
                    "h_tr": 5,
                },
                {
                    "arch_id": "a3",
                    "m": b,
                    "K": 2,
                    "e_dim": 1,
                    "h_init": 6,
                    "h_op": 6,
                    "e_op": 4,
                    "h_tr": 6,
                },
            ]
        if cap == "C_mid":
            if b == 64:
                return "AUDITED", [
                    {
                        "arch_id": "a1",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 8,
                        "h_op": 12,
                        "e_op": 8,
                        "h_tr": 10,
                    },
                    {
                        "arch_id": "a2",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 10,
                        "h_op": 14,
                        "e_op": 10,
                        "h_tr": 10,
                    },
                    {
                        "arch_id": "a3",
                        "m": b,
                        "K": 2,
                        "e_dim": 1,
                        "h_init": 10,
                        "h_op": 12,
                        "e_op": 10,
                        "h_tr": 12,
                    },
                ]
            return "AUDITED", [
                {
                    "arch_id": "a1",
                    "m": b,
                    "K": 2,
                    "e_dim": 1,
                    "h_init": 12,
                    "h_op": 16,
                    "e_op": 12,
                    "h_tr": 16,
                },
                {
                    "arch_id": "a2",
                    "m": b,
                    "K": 2,
                    "e_dim": 1,
                    "h_init": 16,
                    "h_op": 20,
                    "e_op": 14,
                    "h_tr": 20,
                },
                {
                    "arch_id": "a3",
                    "m": b,
                    "K": 2,
                    "e_dim": 1,
                    "h_init": 20,
                    "h_op": 24,
                    "e_op": 16,
                    "h_tr": 24,
                },
            ]
        return "AUDITED", [
            {
                "arch_id": "a1",
                "m": b,
                "K": 2,
                "e_dim": 2,
                "h_init": 24,
                "h_op": 32,
                "e_op": 24,
                "h_tr": 32,
            },
            {
                "arch_id": "a2",
                "m": b,
                "K": 2,
                "e_dim": 2,
                "h_init": 32,
                "h_op": 40,
                "e_op": 24,
                "h_tr": 40,
            },
            {
                "arch_id": "a3",
                "m": b,
                "K": 2,
                "e_dim": 2,
                "h_init": 40,
                "h_op": 48,
                "e_op": 32,
                "h_tr": 48,
            },
        ]

    raise ValueError(f"Unsupported T3 arm: {arm}")


def audit_t1_t2_grids() -> dict[str, Any]:
    """Audit all continuous T1_SO2 and T2_SU2 6-config grids strictly."""
    specs = locked_t1_t2_arch_specs()
    records: list[dict[str, Any]] = []
    violations: list[str] = []
    infeasible_ceiling: list[str] = []

    for cap, arm_map in specs.items():
        for arm, archs in arm_map.items():
            if len(archs) != 3:
                violations.append(f"{cap}/{arm}: expected 3 archs, got {len(archs)}")
            for task in ("T1_SO2", "T2_SU2"):
                for arch in archs:
                    res = compute_arm_resources(arm, cap, task, arch["arch_id"], arch)
                    records.append(asdict(res))
                    if not res.within_cap:
                        violations.append(
                            f"{cap}/{arm}/{task}/{res.arch_id}: "
                            f"bytes={res.model_bytes}/{CAPS[cap][0]} "
                            f"bits={res.persistent_bits}/{CAPS[cap][1]}"
                        )
                    if res.eligibility_status != "ELIGIBLE":
                        infeasible_ceiling.append(
                            f"{cap}/{arm}/{task}/{res.arch_id}:{res.eligibility_status}"
                        )
    return {
        "total_arch_cells": len(records),
        "configs_per_arm_cap": 3 * len(LRS),
        "cap_violations": violations,
        "infeasible_ceiling_cells": infeasible_ceiling,
        "ok": len(violations) == 0 and len(infeasible_ceiling) == 0,
        "records": records,
    }


def audit_t3_v3_grids() -> dict[str, Any]:
    """Audit the real T3 V3 (n, cap, b, arm) persistent-bit sweep grids."""
    records: list[dict[str, Any]] = []
    violations: list[str] = []
    excluded_cells: list[str] = []
    audited_sweep_points = 0

    for task in ("T3_Z8", "T3_Z64", "T3_Z512"):
        for cap in ("C_small", "C_mid", "C_large"):
            for arm in ("D-best", "R-q", "R", "U"):
                for b in V3_BIT_SWEEP:
                    status, archs = t3_v3_arch_specs(cap, arm, b)
                    if status != "AUDITED":
                        excluded_cells.append(f"{task}/{cap}/{arm}/b={b}:{status}")
                        continue
                    audited_sweep_points += 1
                    if len(archs) != 3:
                        violations.append(f"{task}/{cap}/{arm}/b={b}: expected 3 archs")
                    for arch in archs:
                        res = compute_arm_resources(arm, cap, task, arch["arch_id"], arch)
                        records.append(asdict(res))
                        if not res.within_cap:
                            violations.append(
                                f"{task}/{cap}/{arm}/b={b}/{res.arch_id}: "
                                f"bytes={res.model_bytes}/{CAPS[cap][0]} "
                                f"bits={res.persistent_bits}/{CAPS[cap][1]}"
                            )
                        if res.persistent_bits != b:
                            violations.append(
                                f"{task}/{cap}/{arm}/b={b}/{res.arch_id}: "
                                f"persistent_bits={res.persistent_bits} != {b}"
                            )
                        if (
                            arm != "R"
                            and res.decoder_input != "POST_QUANTIZED_PERSISTENT_STATE_ONLY"
                        ):
                            violations.append(
                                f"{task}/{cap}/{arm}/b={b}/{res.arch_id}: decoder bypass risk"
                            )
                        if res.eligibility_status != "ELIGIBLE":
                            violations.append(
                                f"{task}/{cap}/{arm}/b={b}/{res.arch_id}: "
                                f"{res.eligibility_status} (max_out={res.structural_max_outputs})"
                            )

    return {
        "audited_sweep_points": audited_sweep_points,
        "total_arch_cells": len(records),
        "excluded_cells_count": len(excluded_cells),
        "excluded_cells": excluded_cells,
        "cap_violations": violations,
        "ok": len(violations) == 0 and audited_sweep_points > 0,
        "records": records,
    }


def expected_t3_bit_manifest(cap: str, arm: str) -> dict[str, Any]:
    """Exact eligible & excluded bit manifest for a T3 (cap, arm) pair (#6360)."""
    if cap not in CAPS:
        raise ValueError(f"Unknown cap: {cap}")
    if arm not in ("D-best", "R-q", "R", "U"):
        raise ValueError(f"Unsupported T3 arm: {arm}")
    required: list[int] = []
    excluded: dict[int, str] = {}
    for b in V3_BIT_SWEEP:
        status, _ = t3_v3_arch_specs(cap, arm, b)
        if status == "AUDITED":
            required.append(b)
        else:
            excluded[b] = status
    return {"required_bits": tuple(required), "excluded_bits": excluded}


# ---------------------------------------------------------------------------
# Hardened V1, V2, and V3 statistical decision gates (8 fresh seeds, df = 7)
# ---------------------------------------------------------------------------


def _validate_seed_ids(
    seed_ids: Any, *, require_deciding: bool = True
) -> tuple[int, ...]:
    """Require exact committed DECIDING_SEEDS (8 unique ints, zero val seeds)."""
    if not isinstance(seed_ids, (list, tuple, np.ndarray)):
        raise ValueError("seed_ids must be a sequence of 8 unique ints")
    arr = np.asarray(seed_ids)
    if arr.ndim != 1 or arr.shape != (8,):
        raise ValueError(f"seed_ids must have exact shape (8,), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"seed_ids must be integers, got dtype {arr.dtype}")
    vals = tuple(int(x) for x in arr.tolist())
    if len(set(vals)) != 8:
        raise ValueError("seed_ids must contain 8 unique IDs")
    if require_deciding and vals != DECIDING_SEEDS:
        raise ValueError(
            f"seed_ids must exactly match committed DECIDING_SEEDS {DECIDING_SEEDS}, got {vals}"
        )
    return vals


def _validate_seed_vec(
    arr: Any,
    name: str,
    *,
    is_bool: bool = False,
    lo: float | None = None,
    hi: float | None = None,
) -> np.ndarray:
    """Strictly enforce exact shape (8,), dtype, finiteness, and valid bounds."""
    x = np.asarray(arr)
    if x.ndim != 1 or x.shape != (8,):
        raise ValueError(f"{name} must have exact shape (8,), got {x.shape}")
    if is_bool:
        if x.dtype != np.bool_:
            raise ValueError(f"{name} must have boolean dtype, got {x.dtype}")
        return x.astype(np.bool_, copy=True)
    if not np.issubdtype(x.dtype, np.number) or x.dtype == np.bool_:
        raise ValueError(f"{name} must be numeric (non-bool), got {x.dtype}")
    out = x.astype(np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values")
    if lo is not None and np.any(out < lo):
        raise ValueError(f"{name} has values below {lo}")
    if hi is not None and np.any(out > hi):
        raise ValueError(f"{name} has values above {hi}")
    return out


def paired_t_pvalue_df7(t_stat: float) -> float:
    """Exact two-sided Student-t p-value for df = 7 (elementary closed form)."""
    if not math.isfinite(t_stat):
        return 0.0 if math.isinf(t_stat) else float("nan")
    x = abs(float(t_stat))
    th = math.atan(x / math.sqrt(7.0))
    c2 = math.cos(th) ** 2
    series = math.sin(th) * math.cos(th) * (1.0 + (2.0 / 3.0) * c2 + (8.0 / 15.0) * (c2**2))
    cdf = 0.5 + (th + series) / math.pi
    return max(0.0, min(1.0, 2.0 * (1.0 - cdf)))


def paired_t_ci95(deltas: np.ndarray) -> dict[str, float]:
    """Two-sided 95% paired Student-t CI and exact p-value for 8 seeds (df=7)."""
    d = _validate_seed_vec(deltas, "deltas")
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / math.sqrt(8.0)
    half = T_CRIT_95_DF7 * se
    if se == 0.0:
        t_stat = 0.0 if mean == 0.0 else math.copysign(math.inf, mean)
    else:
        t_stat = mean / se
    p_val = 1.0 if (se == 0.0 and mean == 0.0) else paired_t_pvalue_df7(t_stat)
    return {
        "mean": mean,
        "sd": sd,
        "t_stat": t_stat,
        "p_value": p_val,
        "ci_lo": mean - half,
        "ci_hi": mean + half,
    }


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Exact Holm-Bonferroni step-down rejection vector at family-wise alpha."""
    if not p_values:
        raise ValueError("p_values must be non-empty")
    for p in p_values:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"Invalid p-value: {p}")
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    rejected = [False] * m
    for rank, idx in enumerate(order):
        if p_values[idx] <= alpha / float(m - rank):
            rejected[idx] = True
        else:
            break
    return rejected


def evaluate_v1_pair(
    task: str,
    seed_ids: tuple[int, ...] | list[int],
    p95_r: Any,
    p95_comp: Any,
    zero_r: Any,
    zero_comp: Any,
    seen_d4_comp: Any,
    comp_coverage_feasible: bool = True,
) -> dict[str, Any]:
    """Decide V1 (Win / Tie / Loss / Inconclusive) for R vs competitor C."""
    if task not in TASK_CEILING_DEG:
        raise ValueError(f"Unknown V1 task: {task}")
    sids = _validate_seed_ids(seed_ids)
    r = _validate_seed_vec(p95_r, "p95_r", lo=0.0, hi=180.0)
    c = _validate_seed_vec(p95_comp, "p95_comp", lo=0.0, hi=180.0)
    zr = _validate_seed_vec(zero_r, "zero_r", lo=0.0, hi=1.0)
    zc = _validate_seed_vec(zero_comp, "zero_comp", lo=0.0, hi=1.0)
    sd4 = _validate_seed_vec(seen_d4_comp, "seen_d4_comp", lo=0.0, hi=180.0)

    ceil_deg = TASK_CEILING_DEG[task]
    win_m = TASK_WIN_MARGIN_DEG[task]
    tie_m = TASK_TIE_MARGIN_DEG[task]
    seen_floor = TASK_SEEN_FLOOR_DEG[task]

    comp_seen_ok = int(np.sum(sd4 <= seen_floor)) >= 7
    if (not comp_coverage_feasible) or (not comp_seen_ok):
        return {
            "verdict": "INCONCLUSIVE_INELIGIBLE_COMPETITOR",
            "seed_ids": list(sids),
            "comp_coverage_feasible": bool(comp_coverage_feasible),
            "comp_seen_d4_passes": int(np.sum(sd4 <= seen_floor)),
            "r_beats_mask": [False] * 8,
            "c_beats_mask": [False] * 8,
        }

    deltas = r - c
    ci = paired_t_ci95(deltas)
    r_ceil = (r <= ceil_deg) & (zr == 0.0)
    c_ceil = (c <= ceil_deg) & (zc == 0.0)
    r_beats = r_ceil & (deltas <= -win_m) & ((r / np.maximum(c, 1e-6)) <= 0.5)
    c_beats = c_ceil & (deltas >= win_m) & ((c / np.maximum(r, 1e-6)) <= 0.5)

    if int(np.sum(r_beats)) >= 7 and ci["ci_hi"] < 0.0:
        verdict = "WIN"
    elif (
        int(np.sum(r_ceil)) >= 7
        and int(np.sum(c_ceil)) >= 7
        and ci["ci_lo"] >= -tie_m
        and ci["ci_hi"] <= tie_m
    ):
        verdict = "TIE"
    elif int(np.sum(c_beats)) >= 7 and ci["ci_lo"] > 0.0:
        verdict = "LOSS"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "verdict": verdict,
        "seed_ids": list(sids),
        "ci95": ci,
        "r_ceil_seeds": int(np.sum(r_ceil)),
        "c_ceil_seeds": int(np.sum(c_ceil)),
        "r_beat_seeds": int(np.sum(r_beats)),
        "c_beat_seeds": int(np.sum(c_beats)),
        "r_beats_mask": r_beats.tolist(),
        "c_beats_mask": c_beats.tolist(),
    }


def evaluate_v1_overall(
    task: str,
    seed_ids: tuple[int, ...] | list[int],
    r_by_depth: dict[int, dict[str, Any]],
    d_by_depth: dict[int, dict[str, Any]],
    u_by_depth: dict[int, dict[str, Any]],
    d_seen_d4: Any,
    u_seen_d4: Any,
    d_cov_feasible: bool = True,
) -> dict[str, Any]:
    """Joint V1 task verdict requiring SAME >= 7/8 seeds across D, U, d=16, d=64."""
    sids = _validate_seed_ids(seed_ids)
    for depth in (16, 64):
        if depth not in r_by_depth or depth not in d_by_depth or depth not in u_by_depth:
            raise ValueError(f"Missing required V1 depth d={depth}")

    pair_results: dict[str, dict[str, Any]] = {}
    beat_masks: list[np.ndarray] = []
    for depth in (16, 64):
        pr_d = evaluate_v1_pair(
            task,
            sids,
            r_by_depth[depth]["p95"],
            d_by_depth[depth]["p95"],
            r_by_depth[depth]["zero_vec"],
            d_by_depth[depth]["zero_vec"],
            d_seen_d4,
            comp_coverage_feasible=d_cov_feasible,
        )
        pr_u = evaluate_v1_pair(
            task,
            sids,
            r_by_depth[depth]["p95"],
            u_by_depth[depth]["p95"],
            r_by_depth[depth]["zero_vec"],
            u_by_depth[depth]["zero_vec"],
            u_seen_d4,
            comp_coverage_feasible=True,
        )
        pair_results[f"R_vs_D_d{depth}"] = pr_d
        pair_results[f"R_vs_U_d{depth}"] = pr_u
        beat_masks.append(np.asarray(pr_d["r_beats_mask"], dtype=np.bool_))
        beat_masks.append(np.asarray(pr_u["r_beats_mask"], dtype=np.bool_))

    verdicts = [v["verdict"] for v in pair_results.values()]
    joint_mask = np.logical_and.reduce(beat_masks)
    joint_count = int(np.sum(joint_mask))

    if any(v == "INCONCLUSIVE_INELIGIBLE_COMPETITOR" for v in verdicts):
        overall = "INCONCLUSIVE_INELIGIBLE_COMPETITOR"
    elif all(v == "WIN" for v in verdicts) and joint_count >= 7:
        overall = "WIN"
    elif any(v == "LOSS" for v in verdicts):
        overall = "LOSS"
    elif all(v == "TIE" for v in verdicts):
        overall = "TIE"
    else:
        overall = "INCONCLUSIVE"

    return {
        "overall_verdict": overall,
        "joint_beat_seeds": joint_count,
        "joint_beat_mask": joint_mask.tolist(),
        "pairs": pair_results,
    }


def evaluate_v1_cap_holm(
    cap_p_values: dict[str, float], alpha: float = 0.05
) -> dict[str, bool]:
    """Holm-Bonferroni across the 3-cap family {C_small, C_mid, C_large}."""
    expected = ("C_small", "C_mid", "C_large")
    if set(cap_p_values.keys()) != set(expected):
        raise ValueError(f"Expected exact cap keys {expected}, got {sorted(cap_p_values.keys())}")
    pvals = [float(cap_p_values[k]) for k in expected]
    rej = holm_bonferroni(pvals, alpha=alpha)
    return {k: r for k, r in zip(expected, rej)}


def _validate_v2_cell_table(
    task: str, cells: dict[str, Any], arm_label: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate complete V2 (subset, k, metric) table -> (pass_mask, k16_consist, k16_truth)."""
    if task not in V2_REQUIRED_SUBSETS:
        raise ValueError(f"Unknown V2 task: {task}")
    ceil_deg = TASK_CEILING_DEG[task]
    pass_mask = np.ones(8, dtype=np.bool_)

    for subset in V2_REQUIRED_SUBSETS[task]:
        if subset not in cells:
            raise ValueError(f"{arm_label}: missing required V2 subset '{subset}'")
        sub = cells[subset]
        for k in V2_SUFFIX_DEPTHS:
            if k not in sub:
                raise ValueError(f"{arm_label}: missing suffix k={k} in subset '{subset}'")
            entry = sub[k]
            for metric in V2_REQUIRED_METRICS:
                if metric not in entry:
                    raise ValueError(
                        f"{arm_label}: missing metric '{metric}' in ({subset}, k={k})"
                    )
            ts = _validate_seed_vec(
                entry["p95_truth_seq"], f"{arm_label}.{subset}.k{k}.p95_truth_seq", lo=0.0, hi=180.0
            )
            tc = _validate_seed_vec(
                entry["p95_truth_comp"],
                f"{arm_label}.{subset}.k{k}.p95_truth_comp",
                lo=0.0,
                hi=180.0,
            )
            lc = _validate_seed_vec(
                entry["p95_law_consist"],
                f"{arm_label}.{subset}.k{k}.p95_law_consist",
                lo=0.0,
                hi=180.0,
            )
            zs = _validate_seed_vec(
                entry["zero_vec_seq"], f"{arm_label}.{subset}.k{k}.zero_vec_seq", lo=0.0, hi=1.0
            )
            zc = _validate_seed_vec(
                entry["zero_vec_comp"], f"{arm_label}.{subset}.k{k}.zero_vec_comp", lo=0.0, hi=1.0
            )
            cell_ok = (
                (ts <= ceil_deg)
                & (tc <= ceil_deg)
                & (lc <= ceil_deg)
                & (zs == 0.0)
                & (zc == 0.0)
            )
            pass_mask &= cell_ok

    main_k16 = cells["main"][16]
    k16_consist = _validate_seed_vec(
        main_k16["p95_law_consist"], f"{arm_label}.main.k16.p95_law_consist", lo=0.0, hi=180.0
    )
    k16_truth = _validate_seed_vec(
        main_k16["p95_truth_seq"], f"{arm_label}.main.k16.p95_truth_seq", lo=0.0, hi=180.0
    )
    return pass_mask, k16_consist, k16_truth


def evaluate_v2_complete(
    task: str,
    seed_ids: tuple[int, ...] | list[int],
    l_cells: dict[str, Any],
    u_cells: dict[str, Any],
    r_cells: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Complete independent V2 evaluator verifying every (subset, k, metric) cell."""
    sids = _validate_seed_ids(seed_ids)
    lp, l_c16, l_t16 = _validate_v2_cell_table(task, l_cells, "L")
    up, u_c16, u_t16 = _validate_v2_cell_table(task, u_cells, "U")

    win_m = TASK_WIN_MARGIN_DEG[task]
    tie_m = TASK_TIE_MARGIN_DEG[task]
    dc = l_c16 - u_c16
    dt = l_t16 - u_t16
    ci_c = paired_t_ci95(dc)
    ci_t = paired_t_ci95(dt)

    l_win_seeds = lp & (dc <= -win_m) & (dt <= -win_m)
    u_win_seeds = up & (dc >= win_m) & (dt >= win_m)

    if int(np.sum(l_win_seeds)) >= 7 and ci_c["ci_hi"] < 0.0 and ci_t["ci_hi"] < 0.0:
        verdict = "WIN"
    elif (
        int(np.sum(lp)) >= 7
        and int(np.sum(up)) >= 7
        and ci_c["ci_lo"] >= -tie_m
        and ci_c["ci_hi"] <= tie_m
        and ci_t["ci_lo"] >= -tie_m
        and ci_t["ci_hi"] <= tie_m
    ):
        verdict = "TIE"
    elif int(np.sum(u_win_seeds)) >= 7 and ci_c["ci_lo"] > 0.0 and ci_t["ci_lo"] > 0.0:
        verdict = "LOSS"
    else:
        verdict = "INCONCLUSIVE"

    # Descriptive-only comparisons against R (NEVER alter V2 verdict!).
    non_inf_r: bool | None = None
    ci_r: dict[str, float] | None = None
    v2_abs_miss_descriptive: bool | None = None
    if r_cells is not None:
        rp, r_c16, _ = _validate_v2_cell_table(task, r_cells, "R")
        ci_r = paired_t_ci95(l_c16 - r_c16)
        non_inf_r = ci_r["ci_hi"] <= win_m
        v2_abs_miss_descriptive = bool(int(np.sum(lp)) < 7 and int(np.sum(rp)) >= 7)

    return {
        "verdict": verdict,
        "seed_ids": list(sids),
        "l_pass_seeds": int(np.sum(lp)),
        "u_pass_seeds": int(np.sum(up)),
        "l_win_seeds": int(np.sum(l_win_seeds)),
        "u_win_seeds": int(np.sum(u_win_seeds)),
        "ci95_consist_vs_u": ci_c,
        "ci95_truth_vs_u": ci_t,
        "non_inferior_to_r_descriptive": non_inf_r,
        "ci95_consist_vs_r_descriptive": ci_r,
        "v2_abs_miss_vs_r_descriptive": v2_abs_miss_descriptive,
    }


def evaluate_v2_all_l(
    task: str,
    seed_ids: tuple[int, ...] | list[int],
    preselected_l_arm: str,
    l_arms_cells: dict[str, dict[str, Any]],
    u_cells: dict[str, Any],
    r_cells: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate primary pre-selected L* plus Holm-adjusted descriptive panel."""
    expected_l = ("L-bil", "L-bil-n", "L-mat-n", "L-orth")
    if preselected_l_arm not in expected_l:
        raise ValueError(f"preselected_l_arm must be in {expected_l}")
    if set(l_arms_cells.keys()) != set(expected_l):
        raise ValueError(f"Expected all 4 L arms {expected_l}")

    per_arm = {
        arm: evaluate_v2_complete(task, seed_ids, l_arms_cells[arm], u_cells, r_cells)
        for arm in expected_l
    }
    p_panel = [
        max(
            per_arm[arm]["ci95_consist_vs_u"]["p_value"],
            per_arm[arm]["ci95_truth_vs_u"]["p_value"],
        )
        for arm in expected_l
    ]
    holm_flags = dict(zip(expected_l, holm_bonferroni(p_panel, alpha=0.05)))
    return {
        "primary_preselected_arm": preselected_l_arm,
        "primary_verdict": per_arm[preselected_l_arm]["verdict"],
        "per_arm": per_arm,
        "holm_4arm_secondary": holm_flags,
    }


def _validate_int_counts(arr: Any, name: str, n_test: int) -> np.ndarray:
    """Strictly require exact (8,) integer exact_correct counts in [0, n_test]."""
    x = np.asarray(arr)
    if x.ndim != 1 or x.shape != (8,):
        raise ValueError(f"{name} must have exact shape (8,), got {x.shape}")
    if not np.issubdtype(x.dtype, np.integer) or x.dtype == np.bool_:
        raise ValueError(f"{name} must have integer dtype, got {x.dtype}")
    out = x.astype(np.int64, copy=True)
    if np.any(out < 0) or np.any(out > n_test):
        raise ValueError(f"{name} has values outside [0, {n_test}]")
    return out


def t3_structural_max_correct(
    n: int,
    cap: str,
    arm: str,
    b: int,
    *,
    n_test: int = 2048,
    arch_id: str | None = None,
) -> int:
    """Exact balanced-test upper bound on correct predictions from final-head/decoder screen.

    Uses the selected `arch_id` if provided, otherwise the conservative maximum
    across all eligible architectures at `(T3_Z{n}, cap, arm, b)` (#6369).
    """
    if n not in (8, 64, 512):
        raise ValueError(f"Registered T3 modulus must be in (8, 64, 512), got {n}")
    if n_test % n != 0:
        raise ValueError(f"n_test={n_test} must be divisible by n={n}")
    status, archs = t3_v3_arch_specs(cap, arm, b)
    if status != "AUDITED" or not archs:
        raise ValueError(f"No audited T3 architectures for ({cap}, {arm}, b={b})")
    task = f"T3_Z{n}"
    if arch_id is not None:
        matched = [a for a in archs if a["arch_id"] == arch_id]
        if not matched:
            raise ValueError(f"Unknown arch_id={arch_id!r} for ({cap}, {arm}, b={b})")
        archs_use = matched
    else:
        archs_use = archs
    max_outputs = max(
        int(compute_arm_resources(arm, cap, task, a["arch_id"], a).structural_max_outputs or 0)
        for a in archs_use
    )
    return max_outputs * (n_test // n)


def deserialize_v3_sweep(raw: dict[Any, Any]) -> dict[int, dict[str, Any]]:
    """Restore JSON-serialized V3 sweep integer keys with strict duplicate checks (#6385).

    Accepts either labelled array format (`exact_correct` list + `seed_ids`) or
    dict-keyed counts (restoring stringified integer bit and seed keys with
    duplicate detection).
    """
    out: dict[int, dict[str, Any]] = {}
    for raw_b, entry in raw.items():
        if isinstance(raw_b, bool):
            raise ValueError(f"Boolean bit key forbidden: {raw_b!r}")
        b_int = int(raw_b) if isinstance(raw_b, (int, np.integer)) else int(str(raw_b))
        if str(raw_b) != str(b_int):
            raise ValueError(f"Non-canonical bit key: {raw_b!r}")
        if b_int in out:
            raise ValueError(f"Duplicate bit key after integer restoration: {b_int}")
        if not isinstance(entry, dict):
            raise ValueError(f"Sweep entry at b={b_int} must be a dict")
        clean = dict(entry)
        if isinstance(clean.get("exact_correct"), dict):
            restored: dict[int, int] = {}
            for raw_s, raw_c in clean["exact_correct"].items():
                if isinstance(raw_s, bool):
                    raise ValueError(f"Boolean seed key forbidden at b={b_int}")
                s_int = int(raw_s) if isinstance(raw_s, (int, np.integer)) else int(str(raw_s))
                if str(raw_s) != str(s_int):
                    raise ValueError(f"Non-canonical seed key at b={b_int}: {raw_s!r}")
                if s_int in restored:
                    raise ValueError(f"Duplicate seed key at b={b_int}: {s_int}")
                if isinstance(raw_c, bool) or not isinstance(raw_c, (int, np.integer)):
                    raise ValueError(f"Count at b={b_int}, seed={s_int} must be int")
                restored[s_int] = int(raw_c)
            clean["exact_correct"] = restored
        out[b_int] = clean
    return out


def _extract_keyed_int_counts(
    entry: dict[str, Any], label: str, seed_ids: tuple[int, ...], n_test: int
) -> np.ndarray:
    """Require seed-keyed dict OR array with mandatory validated per-cell seed_ids (#6370)."""
    if "exact_correct" not in entry:
        raise ValueError(f"{label}: missing mandatory integer 'exact_correct' counts")
    raw = entry["exact_correct"]
    if isinstance(raw, dict):
        if "seed_ids" in entry:
            cell_sids = _validate_seed_ids(entry["seed_ids"], require_deciding=True)
            if cell_sids != seed_ids:
                raise ValueError(f"{label}: seed_ids mismatch")
        if any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) for k in raw.keys()):
            raise ValueError(f"{label}: exact_correct dict keys must be integer seed IDs")
        keyed = {int(k): v for k, v in raw.items()}
        if set(keyed.keys()) != set(seed_ids):
            raise ValueError(
                f"{label}: exact_correct seed keys must exactly match {seed_ids}"
            )
        ordered: list[int] = []
        for sid in seed_ids:
            val = keyed[sid]
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
                raise ValueError(f"{label}: count for seed {sid} must be int, got {type(val)}")
            iv = int(val)
            if iv < 0 or iv > n_test:
                raise ValueError(f"{label}: count {iv} for seed {sid} outside [0, {n_test}]")
            ordered.append(iv)
        return np.asarray(ordered, dtype=np.int64)

    if "seed_ids" not in entry:
        raise ValueError(
            f"{label}: anonymous exact_correct array forbidden; supply seed-keyed dict "
            f"or mandatory per-cell 'seed_ids'"
        )
    cell_sids = _validate_seed_ids(entry["seed_ids"], require_deciding=True)
    if cell_sids != seed_ids:
        raise ValueError(f"{label}: per-cell seed_ids must match {seed_ids}")
    return _validate_int_counts(raw, f"{label}.exact_correct", n_test)


def _per_seed_b_star(
    n: int,
    cap: str,
    arm: str,
    sweep: dict[int, dict[str, Any]],
    seed_ids: tuple[int, ...],
    n_test: int = 2048,
) -> dict[str, Any]:
    """Validate manifest, keyed counts, and structural bounds; compute b*(i) (#6360, #6369)."""
    manifest = expected_t3_bit_manifest(cap, arm)
    req_bits = manifest["required_bits"]
    exc_bits = manifest["excluded_bits"]

    if set(sweep.keys()) != set(V3_BIT_SWEEP):
        missing = sorted(set(V3_BIT_SWEEP) - set(sweep.keys()))
        extra = sorted(set(sweep.keys()) - set(V3_BIT_SWEEP))
        raise ValueError(
            f"{arm}@{cap}: sweep keys must match V3_BIT_SWEEP exactly "
            f"(missing={missing}, extra={extra})"
        )

    for b, exp_reason in exc_bits.items():
        entry = sweep[b]
        if entry.get("status") != exp_reason:
            raise ValueError(
                f"{arm}@{cap}/b={b}: expected excluded status '{exp_reason}', "
                f"got {entry.get('status')!r}"
            )
        if "exact_correct" in entry or "acc" in entry:
            raise ValueError(f"{arm}@{cap}/b={b}: excluded cell must not supply scores")

    per_seed_b: list[int | None] = [None] * 8
    per_seed_status: list[str] = ["FAILED_ATTAINMENT"] * 8
    any_bypass = False
    any_nonfinite = False
    nonfinite_bits: list[int] = []
    structural_violation = False
    acc_by_b: dict[int, np.ndarray] = {}

    for b in req_bits:
        entry = sweep[b]
        status_val = entry.get("status")
        if status_val == "INVALID_BYPASS_DETECTED" and bool(entry.get("bypass_detected", False)):
            any_bypass = True
            if bool(entry.get("structural_bound_violation", False)):
                structural_violation = True
            if bool(entry.get("nonfinite_detected", False)):
                any_nonfinite = True
                nonfinite_bits.append(b)
            continue
        if status_val == "INVALID_NONFINITE" or bool(entry.get("nonfinite_detected", False)):
            any_nonfinite = True
            nonfinite_bits.append(b)
            if bool(entry.get("bypass_detected", False)):
                any_bypass = True
            if bool(entry.get("structural_bound_violation", False)):
                any_bypass = True
                structural_violation = True
            continue
        if "status" in entry and status_val != "AUDITED":
            raise ValueError(
                f"{arm}@{cap}/b={b}: required eligible cell cannot be skipped "
                f"(status={status_val!r})"
            )
        if bool(entry.get("bypass_detected", False)):
            any_bypass = True
        if bool(entry.get("structural_bound_violation", False)):
            any_bypass = True
            structural_violation = True
        cnts = _extract_keyed_int_counts(entry, f"{arm}@{cap}/b={b}", seed_ids, n_test)
        acc = cnts.astype(np.float64) / float(n_test)
        if "acc" in entry:
            sup_acc = _validate_seed_vec(entry["acc"], f"{arm}@{cap}/b={b}.acc", lo=0.0, hi=1.0)
            if float(np.max(np.abs(sup_acc - acc))) > 1e-12:
                raise ValueError(
                    f"{arm}@{cap}/b={b}: supplied acc conflicts with exact_correct / {n_test}"
                )
        max_struct = t3_structural_max_correct(
            n, cap, arm, b, n_test=n_test, arch_id=entry.get("arch_id")
        )
        acc_by_b[b] = acc
        for idx in range(8):
            c_i = int(cnts[idx])
            if v3_bypass_detected(n, b, c_i, n_test=n_test):
                any_bypass = True
            if c_i > max_struct:
                any_bypass = True
                structural_violation = True
            if per_seed_b[idx] is None and acc[idx] >= 0.99:
                per_seed_b[idx] = b
                per_seed_status[idx] = "ATTAINED"

    b_star_agg: int | None = None
    if not any_nonfinite:
        for b in req_bits:
            if b in acc_by_b and int(np.sum(acc_by_b[b] >= 0.99)) >= 7:
                b_star_agg = b
                break

    attained_vals = [x for x in per_seed_b if x is not None]
    median_b = float(np.median(attained_vals)) if attained_vals else None
    return {
        "per_seed_b_star": per_seed_b,
        "per_seed_status": per_seed_status,
        "attained_seeds": len(attained_vals),
        "b_star_agg_7of8": b_star_agg,
        "b_star_median_attained": median_b,
        "bypass_detected": any_bypass,
        "nonfinite_detected": any_nonfinite,
        "nonfinite_bits": nonfinite_bits,
        "structural_bound_violation": structural_violation,
        "acc_by_b": acc_by_b,
    }


def evaluate_v3_sweep(
    n: int,
    cap_a: str,
    cap_b: str,
    arm_a: str,
    arm_b: str,
    seed_ids: tuple[int, ...] | list[int],
    sweep_a: dict[int, dict[str, Any]],
    sweep_b: dict[int, dict[str, Any]],
    n_test: int = 2048,
) -> dict[str, Any]:
    """Decide V3 at the locked boundary n in {8, 64, 512}, N_test = 2048 (#6369, #6370)."""
    if n not in (8, 64, 512):
        raise ValueError(f"Deciding V3 requires n in (8, 64, 512), got {n}")
    if n_test != 2048:
        raise ValueError(f"Deciding V3 requires locked N_test == 2048, got {n_test}")
    sids = _validate_seed_ids(seed_ids, require_deciding=True)
    if cap_a != cap_b:
        return {"verdict": "NOT_EQUAL_STORAGE_CAP", "seed_ids": list(sids)}

    sa = _per_seed_b_star(n, cap_a, arm_a, sweep_a, sids, n_test=n_test)
    sb = _per_seed_b_star(n, cap_b, arm_b, sweep_b, sids, n_test=n_test)
    if sa["bypass_detected"] or sb["bypass_detected"]:
        res_byp: dict[str, Any] = {
            "verdict": "INVALID_BYPASS_DETECTED",
            "seed_ids": list(sids),
            "structural_bound_violation": bool(
                sa["structural_bound_violation"] or sb["structural_bound_violation"]
            ),
        }
        if sa["nonfinite_detected"] or sb["nonfinite_detected"]:
            res_byp["nonfinite_detected"] = True
            res_byp["a_nonfinite_bits"] = sa["nonfinite_bits"]
            res_byp["b_nonfinite_bits"] = sb["nonfinite_bits"]
        return res_byp
    if sa["nonfinite_detected"] or sb["nonfinite_detected"]:
        return {
            "verdict": "INVALID_NONFINITE",
            "seed_ids": list(sids),
            "nonfinite_detected": True,
            "a_nonfinite_bits": sa["nonfinite_bits"],
            "b_nonfinite_bits": sb["nonfinite_bits"],
        }

    a_ok = sa["attained_seeds"] >= 7
    b_ok = sb["attained_seeds"] >= 7
    if not a_ok and not b_ok:
        return {
            "verdict": "INCONCLUSIVE_BELOW_FLOOR",
            "seed_ids": list(sids),
            "a_summary": {k: v for k, v in sa.items() if k != "acc_by_b"},
            "b_summary": {k: v for k, v in sb.items() if k != "acc_by_b"},
        }

    # Paired per-seed dominance on the SAME >= 7/8 seeds.
    a_better = 0
    b_better = 0
    both_equal_b = 0
    for i in range(8):
        ba = sa["per_seed_b_star"][i]
        bb = sb["per_seed_b_star"][i]
        if ba is not None and (bb is None or ba < bb):
            a_better += 1
        elif bb is not None and (ba is None or bb < ba):
            b_better += 1
        elif ba is not None and bb is not None and ba == bb:
            both_equal_b += 1

    if a_ok and a_better >= 7:
        verdict = "WIN_A_FEWER_BITS"
        ci_eq = None
    elif b_ok and b_better >= 7:
        verdict = "WIN_B_FEWER_BITS"
        ci_eq = None
    elif (
        a_ok
        and b_ok
        and sa["b_star_agg_7of8"] is not None
        and sa["b_star_agg_7of8"] == sb["b_star_agg_7of8"]
    ):
        b_eq = sa["b_star_agg_7of8"]
        acc_a = sa["acc_by_b"][b_eq]
        acc_b = sb["acc_by_b"][b_eq]
        deltas = acc_a - acc_b
        ci_eq = paired_t_ci95(deltas)
        # Reachable equal-bit margins at >=99% floor (N=2048): win >= 0.5pp, tie within +/-0.25pp.
        a_win_acc = (acc_a >= 0.99) & (acc_b >= 0.99) & (deltas >= 0.005)
        b_win_acc = (acc_a >= 0.99) & (acc_b >= 0.99) & (deltas <= -0.005)
        if int(np.sum(a_win_acc)) >= 7 and ci_eq["ci_lo"] > 0.0:
            verdict = "WIN_A_EQUAL_B_ACC"
        elif int(np.sum(b_win_acc)) >= 7 and ci_eq["ci_hi"] < 0.0:
            verdict = "WIN_B_EQUAL_B_ACC"
        elif ci_eq["ci_lo"] >= -0.0025 and ci_eq["ci_hi"] <= 0.0025:
            verdict = "TIE_EQUAL_STORAGE"
        else:
            verdict = "INCONCLUSIVE"
    else:
        verdict = "INCONCLUSIVE"
        ci_eq = None

    return {
        "verdict": verdict,
        "seed_ids": list(sids),
        "a_better_seeds": a_better,
        "b_better_seeds": b_better,
        "both_equal_b_seeds": both_equal_b,
        "ci95_equal_b": ci_eq,
        "a_summary": {k: v for k, v in sa.items() if k != "acc_by_b"},
        "b_summary": {k: v for k, v in sb.items() if k != "acc_by_b"},
    }


# ---------------------------------------------------------------------------
# Full CPU exact calibration & coverage preflight runner
# ---------------------------------------------------------------------------


def run_preflight(seed: int = 891701) -> dict[str, Any]:
    """Run all CPU exact calibration, support, V2, V3, and cap checks."""
    rng = np.random.default_rng(seed)

    # 1. Exact geometric coverage table.
    cov = coverage_preflight_table()
    cov_exact_ok = (
        cov["SO2"]["1deg"]["n_min"] == 171
        and cov["SO2"]["5deg"]["n_min"] == 35
        and cov["SO2"]["10deg"]["n_min"] == 18
        and cov["SU2"]["1deg"]["n_min"] == 842092
        and cov["SU2"]["5deg"]["n_min"] == 6747
        and cov["SU2"]["10deg"]["n_min"] == 848
        and cov["SO3"]["1deg"]["n_min"] == 3368211
        and cov["SO3"]["5deg"]["n_min"] == 26956
        and cov["SO3"]["10deg"]["n_min"] == 3374
    )

    # 2. T1 SO(2) exact lift, disjoint supports, V2 all k, zero-vec.
    t1_tr = sample_t1_ops(rng, "train", (2048,))
    t1_va = sample_t1_ops(rng, "val", (1024,))
    t1_te = sample_t1_ops(rng, "test", (2048, 64))
    t1_disjoint_ok = bool(
        np.all(classify_t1_op(t1_tr) == 0)
        and np.all(classify_t1_op(t1_va) == 1)
        and np.all(classify_t1_op(t1_te) == 2)
    )
    # Note: B_test + B_test mod 1 lies strictly in B_train (verified explicitly).
    t1_sum_cls = classify_t1_op(np.mod(t1_te[:, 0] + t1_te[:, 1], 1.0))
    t1_btest_sum_in_btrain = bool(np.all(t1_sum_cls == 0))

    x0 = so2_vec(rng.uniform(0.0, 2.0 * math.pi, size=2048))
    x_seq = x0.copy()
    for step in range(64):
        x_seq = so2_rotate(x_seq, t1_te[:, step])
    x_direct = so2_rotate(x0, np.sum(t1_te, axis=1))
    t1_ceil = score_so2(x_direct, x_seq)
    t1_zero = score_so2(x_direct[:16], np.zeros((16, 2)))
    t1_ok = (
        t1_disjoint_ok
        and t1_btest_sum_in_btrain
        and t1_ceil["max_deg"] < 1e-10
        and t1_ceil["bin360_acc"] > 0.999
        and t1_zero["zero_vec_rate"] == 1.0
        and t1_zero["median_deg"] == 180.0
        and t1_zero["bin360_acc"] == 0.0
    )

    # 3. T2 SU(2)/SO(3): -1 lift, antipodal symmetry, independent Rodrigues ref,
    #    reversed-order negative control, and V2 calibration across ALL k in {0,1,4,16}.
    neg_v = np.array([[2.0 * math.pi, 0.0, 0.0], [0.0, 2.0 * math.pi, 0.0]])
    neg_q = lift_su2(neg_v)
    neg_ok = bool(np.allclose(neg_q, np.array([[-1.0, 0.0, 0.0, 0.0]] * 2), atol=1e-12))

    v_tr, q_tr = sample_t2_ops(rng, "train", (2048,))
    v_va, q_va = sample_t2_ops(rng, "val", (1024,))
    v_te, q_te = sample_t2_ops(rng, "test", (512, 64))
    t2_disjoint_ok = bool(
        np.all(classify_t2_quat(q_tr) == 0)
        and np.all(classify_t2_quat(q_va) == 1)
        and np.all(classify_t2_quat(q_te) == 2)
    )
    # Bit-for-bit antipodal invariance across random + boundary points.
    q_all_chk = np.vstack([q_tr[:256], q_va[:256], q_te[:256, 0]])
    antipodal_ok = bool(np.array_equal(classify_t2_quat(q_all_chk), classify_t2_quat(-q_all_chk)))
    rt_err = float(np.max(su2_angle_deg(q_tr, lift_su2(v_tr))))

    q0 = sample_haar_su2(rng, (512,))
    g_nc, h_nc, seps_nc = sample_t2_noncomm_pairs(rng, n_pairs=512, min_so3_deg=45.0)
    g_sa, h_sa = sample_t2_same_axis_pairs(rng, n_pairs=512)
    sa_max = float(np.max(so3_angle_deg(quat_mul(g_sa, h_sa), quat_mul(h_sa, g_sa))))

    # Independent 3x3 Rodrigues reference check + reversed-order negative control.
    r_g = rodrigues_so3_matrix(log_su2(g_nc))
    r_h = rodrigues_so3_matrix(log_su2(h_nc))
    r_q0 = quat_to_so3_matrix(q0)
    r_left = r_h @ r_g @ r_q0
    q_left = quat_mul(h_nc, quat_mul(g_nc, q0))
    q_rev = quat_mul(g_nc, quat_mul(h_nc, q0))
    rodrigues_match_max = float(np.max(so3_matrix_angle_deg(r_left, quat_to_so3_matrix(q_left))))
    rodrigues_rev_min = float(np.min(so3_matrix_angle_deg(r_left, quat_to_so3_matrix(q_rev))))

    # V2 exact hg equivalence across ALL suffix depths k in {0, 1, 4, 16}.
    hg_nc = lift_su2(log_su2(quat_mul(h_nc, g_nc)))
    _, suf_v2 = sample_t2_ops(rng, "test", (512, 16))
    v2_by_k: dict[str, dict[str, float]] = {}
    v2_all_k_ok = True
    for k in V2_SUFFIX_DEPTHS:
        s_seq = quat_mul(h_nc, quat_mul(g_nc, q0))
        s_comp = quat_mul(hg_nc, q0)
        for step in range(k):
            s_seq = quat_mul(suf_v2[:, step], s_seq)
            s_comp = quat_mul(suf_v2[:, step], s_comp)
        sc = score_su2_so3(s_seq, s_comp)
        v2_by_k[f"k{k}"] = {
            "su2_max_deg": sc["SU2"]["max_deg"],
            "so3_max_deg": sc["SO3"]["max_deg"],
        }
        v2_all_k_ok = v2_all_k_ok and sc["SU2"]["max_deg"] < 1e-11 and sc["SO3"]["max_deg"] < 1e-11

    t2_zero = score_su2_so3(q0[:16], np.zeros((16, 4)))
    q8 = q8_elements()
    ij = quat_mul(q8["+i"], q8["+j"])
    ji = quat_mul(q8["+j"], q8["+i"])
    q8_su2_sep = float(su2_angle_deg(ij, ji))
    q8_so3_sep = float(so3_angle_deg(ij, ji))

    t2_ok = (
        neg_ok
        and t2_disjoint_ok
        and antipodal_ok
        and rt_err < 1e-11
        and rodrigues_match_max < 1e-11
        and rodrigues_rev_min >= 45.0
        and v2_all_k_ok
        and float(np.min(seps_nc)) >= 45.0
        and sa_max < 1e-11
        and t2_zero["SU2"]["zero_vec_rate"] == 1.0
        and t2_zero["SU2"]["median_deg"] == 180.0
        and t2_zero["SO3"]["median_deg"] == 180.0
        and abs(q8_su2_sep - 180.0) < 1e-11
        and q8_so3_sep < 1e-11
    )

    # 4. T3 Z_n real disjoint splits: consume ONE canonical Z_8 split directly (#6362).
    z8_splits = get_canonical_z8_splits()
    z8_audit: dict[str, Any] = {}
    z8_ok = True
    for d in (1, 2, 4, 16, 64):
        sp_d = z8_splits[d]
        s_tr, s_va, s_te = set(sp_d["train"]), set(sp_d["val"]), set(sp_d["test"])
        disj = s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)
        uniq_te = len(s_te) == len(sp_d["test"])
        bal_te = verify_balanced_residues(z8_final_residues(sp_d["test"]), 8) if d >= 4 else True
        bal_va = verify_balanced_residues(z8_final_residues(sp_d["val"]), 8) if d >= 4 else True
        z8_audit[f"d{d}"] = {
            "counts": {k: len(v) for k, v in sp_d.items()},
            "disjoint": disj,
            "test_unique": uniq_te,
            "val_balanced": bal_va,
            "test_balanced": bal_te,
        }
        z8_ok = z8_ok and disj and uniq_te and bal_va and bal_te

    t3_summary: dict[str, Any] = {
        "Z_8_canonical_seed": Z8_CANONICAL_SEED,
        "Z_8_disjoint_trajectories": z8_audit,
    }
    t3_ok = z8_ok
    for n in (8, 64, 512):
        sp = t3_op_splits(n)
        disjoint_ops = (
            None
            if n == 8
            else (
                len(set(sp["train"]) & set(sp["val"])) == 0
                and len(set(sp["train"]) & set(sp["test"])) == 0
                and len(set(sp["val"]) & set(sp["test"])) == 0
                and len(sp["train"]) + len(sp["val"]) + len(sp["test"]) == n
            )
        )
        if n == 8:
            y_bal = z8_final_residues(z8_splits[64]["test"])
        else:
            _, _, y_bal = sample_t3_balanced_test(rng, n, depth=64, n_test=2048)
        bal_ok = verify_balanced_residues(y_bal, n)
        b_below = int(round(math.log2(n))) - 1
        max_ok = (2**b_below) * (2048 // n)
        det_ok = (
            not v3_bypass_detected(n, b_below, max_ok, n_test=2048)
            and v3_bypass_detected(n, b_below, max_ok + 1, n_test=2048)
        )
        t3_summary[f"Z_{n}"] = {
            "op_counts": {k: len(v) for k, v in sp.items()},
            "disjoint_ops": disjoint_ops,
            "balanced_d64_test_ok": bal_ok,
            "deterministic_bypass_boundary_ok": det_ok,
        }
        t3_ok = t3_ok and bal_ok and det_ok and (disjoint_ops is not False)

    # 5. Separate audits for T1/T2 continuous grids AND T3 V3 persistent-bit sweep grids.
    g_t12 = audit_t1_t2_grids()
    g_t3 = audit_t3_v3_grids()

    # 6. Haar empirical check on antipodal T2 splits.
    q_haar = sample_haar_su2(rng, (40000,))
    cls_haar = classify_t2_quat(q_haar)
    haar_emp = {
        "V_train": float(np.mean(cls_haar == 0)),
        "V_val": float(np.mean(cls_haar == 1)),
        "V_test": float(np.mean(cls_haar == 2)),
    }

    preflight_ok = bool(cov_exact_ok and t1_ok and t2_ok and t3_ok and g_t12["ok"] and g_t3["ok"])
    return {
        "schema": "slrn.ec7.preflight.v2",
        "seed": seed,
        "preflight_ok": preflight_ok,
        "coverage_preflight": cov,
        "coverage_exact_ok": cov_exact_ok,
        "t1_calibration": {
            "ok": t1_ok,
            "disjoint_ok": t1_disjoint_ok,
            "btest_plus_btest_in_btrain": t1_btest_sum_in_btrain,
            "ceiling_d64_max_deg": t1_ceil["max_deg"],
            "zero_vec_median_deg": t1_zero["median_deg"],
        },
        "t2_calibration": {
            "ok": t2_ok,
            "neg_one_lift_ok": neg_ok,
            "disjoint_ok": t2_disjoint_ok,
            "antipodal_invariant_ok": antipodal_ok,
            "log_lift_roundtrip_max_deg": rt_err,
            "rodrigues_left_match_max_deg": rodrigues_match_max,
            "rodrigues_reversed_neg_ctrl_min_deg": rodrigues_rev_min,
            "v2_hg_by_suffix": v2_by_k,
            "noncomm_min_so3_deg": float(np.min(seps_nc)),
            "same_axis_max_so3_deg": sa_max,
            "q8_ij_vs_ji_su2_deg": q8_su2_sep,
            "q8_ij_vs_ji_so3_deg": q8_so3_sep,
            "haar_split_empirical": haar_emp,
            "haar_split_exact": t2_exact_haar_measures(),
        },
        "t3_calibration": {
            "ok": t3_ok,
            "splits": t3_summary,
        },
        "t1_t2_grid_audit": {
            "ok": g_t12["ok"],
            "total_arch_cells": g_t12["total_arch_cells"],
            "configs_per_arm_cap": g_t12["configs_per_arm_cap"],
            "cap_violations": g_t12["cap_violations"],
            "infeasible_ceiling_cells": g_t12["infeasible_ceiling_cells"],
        },
        "t3_v3_grid_audit": {
            "ok": g_t3["ok"],
            "audited_sweep_points": g_t3["audited_sweep_points"],
            "total_arch_cells": g_t3["total_arch_cells"],
            "excluded_cells_count": g_t3["excluded_cells_count"],
            "cap_violations": g_t3["cap_violations"],
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="I-035 (X5) CPU exact calibration and geometric coverage preflight."
    )
    parser.add_argument("--seed", type=int, default=891701)
    parser.add_argument("--dump-grids", action="store_true")
    args = parser.parse_args(argv)
    report = run_preflight(seed=args.seed)
    if args.dump_grids:
        report["t1_t2_records"] = audit_t1_t2_grids()["records"]
        report["t3_v3_records"] = audit_t3_v3_grids()["records"]
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["preflight_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
