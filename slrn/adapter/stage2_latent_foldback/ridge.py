"""Train-only FP32 norm matching and closed-form CPU FP64 4-fold OOF ridge solver."""

import math

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from ..bench import require
from ..stage0 import sha
from .protocol import LAMBDA_GRID, N_FOLDS, OVERFIT_FLOOR, OVERFIT_GAP


def _top_outlier_dims(mat_fp64, k=5):
    """Top-k outlier dimensions ranked by RMS magnitude across examples."""
    sq_mean = np.mean(mat_fp64 ** 2, axis=0)
    total_sq = float(np.sum(sq_mean))
    require(math.isfinite(total_sq) and total_sq > 0.0, "degenerate residual energy")
    rms = np.sqrt(sq_mean)
    mean_abs = np.mean(np.abs(mat_fp64), axis=0)
    max_abs = np.max(np.abs(mat_fp64), axis=0)
    k = min(int(k), mat_fp64.shape[1])
    order = np.argsort(-rms)[:k]
    return [
        {
            "dim": int(d),
            "rms": float(rms[d]),
            "mean_abs": float(mean_abs[d]),
            "max_abs": float(max_abs[d]),
            "energy_share": float(sq_mean[d] / total_sq),
        }
        for d in order
    ]


def compute_norm_stats(x_train_bf16, y_train_bf16):
    """Compute locked N_train target norm scalar, norm ratio, and top-5 outlier dims."""
    x = x_train_bf16.detach().cpu().to(torch.float64).numpy()
    y = y_train_bf16.detach().cpu().to(torch.float64).numpy()
    require(
        x.ndim == 2
        and y.ndim == 2
        and x.shape == y.shape
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "invalid train arrays for norm stats",
    )
    x_norms = np.linalg.norm(x, axis=1)
    y_norms = np.linalg.norm(y, axis=1)
    require(
        np.isfinite(x_norms).all()
        and np.isfinite(y_norms).all()
        and (x_norms > 0.0).all()
        and (y_norms > 0.0).all(),
        "zero or nonfinite N_train norms",
    )
    target_norm_mean = float(np.mean(y_norms))
    input_norm_mean = float(np.mean(x_norms))
    return {
        "n_examples": int(x.shape[0]),
        "dim": int(x.shape[1]),
        "target_norm_mean": target_norm_mean,
        "target_norm_std": float(np.std(y_norms)),
        "target_norm_min": float(np.min(y_norms)),
        "target_norm_max": float(np.max(y_norms)),
        "input_norm_mean": input_norm_mean,
        "input_norm_std": float(np.std(x_norms)),
        "norm_ratio": float(input_norm_mean / target_norm_mean),
        "top5_outlier_dims_input": _top_outlier_dims(x, k=5),
        "top5_outlier_dims_target": _top_outlier_dims(y, k=5),
    }


def apply_norm_match(vectors, target_norm_mean):
    """Rescale each vector individually in FP32 to target_norm_mean before casting to BF16."""
    require(
        isinstance(target_norm_mean, (int, float))
        and math.isfinite(target_norm_mean)
        and target_norm_mean > 0.0,
        "invalid target_norm_mean scalar",
    )
    v = vectors.detach().to(torch.float32)
    require(v.ndim == 2 and torch.isfinite(v).all(), "nonfinite vectors for norm match")
    norms = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    require(
        torch.isfinite(norms).all() and bool((norms > 0.0).all()),
        "zero or nonfinite vector norm in norm match",
    )
    scaled = v * (float(target_norm_mean) / norms)
    out = scaled.to(torch.bfloat16).contiguous()
    require(torch.isfinite(out).all(), "nonfinite norm-matched BF16 output")
    return out, {
        "valid": True,
        "count": int(v.shape[0]),
        "target_norm_mean": float(target_norm_mean),
        "input_norm_min": float(norms.min().item()),
        "input_norm_max": float(norms.max().item()),
    }


def _mean_cosine(a_fp64, b_fp64):
    an = np.linalg.norm(a_fp64, axis=1)
    bn = np.linalg.norm(b_fp64, axis=1)
    require(
        np.isfinite(an).all()
        and np.isfinite(bn).all()
        and (an > 0.0).all()
        and (bn > 0.0).all(),
        "zero or nonfinite cosine norm",
    )
    cos = np.sum(a_fp64 * b_fp64, axis=1) / (an * bn)
    return float(np.mean(cos))


def eval_geometry(pred_fp64, target_fp64, mu_target_fp64):
    """Compute centered cosine, raw cosine, norm_mse, rel_l2, and selection objective."""
    pc = pred_fp64 - mu_target_fp64[None, :]
    tc = target_fp64 - mu_target_fp64[None, :]
    diff = pred_fp64 - target_fp64
    tc_energy = float(np.sum(tc ** 2))
    t_norm = float(np.linalg.norm(target_fp64))
    require(tc_energy > 0.0 and t_norm > 0.0, "degenerate target variance")
    centered_cos = _mean_cosine(pc, tc)
    raw_cos = _mean_cosine(pred_fp64, target_fp64)
    norm_mse = float(np.sum(diff ** 2) / tc_energy)
    rel_l2 = float(np.linalg.norm(diff) / t_norm)
    centered_rel_l2 = float(np.linalg.norm(diff) / math.sqrt(tc_energy))
    return {
        "centered_cos": centered_cos,
        "raw_cos": raw_cos,
        "norm_mse": norm_mse,
        "rel_l2": rel_l2,
        "centered_rel_l2": centered_rel_l2,
        "objective": float(norm_mse + (1.0 - centered_cos)),
    }


def _svd_solve_weights(u, s, vt, ut_yc, lam):
    """Exact closed-form ridge W = (Xc^T Xc + lam I)^{-1} Xc^T Yc via thin SVD."""
    filt = s / (s ** 2 + float(lam))
    w = vt.T @ (filt[:, None] * ut_yc)
    eff_rank = float(np.sum((s ** 2) / (s ** 2 + float(lam))))
    return w, eff_rank


def fit_ridge_cv(x_train_bf16, y_train_bf16, fold_ids, *, lambdas=LAMBDA_GRID):
    """4-fold OOF CV on disjoint N_train folds in CPU FP64, then refit once at lambda*."""
    x = x_train_bf16.detach().cpu().to(torch.float64).numpy()
    y = y_train_bf16.detach().cpu().to(torch.float64).numpy()
    folds = np.asarray(fold_ids, dtype=np.int64)
    n, d = x.shape
    require(
        y.shape == (n, d)
        and folds.shape == (n,)
        and np.isfinite(x).all()
        and np.isfinite(y).all()
        and set(folds.tolist()) == set(range(N_FOLDS)),
        "invalid ridge CV inputs",
    )

    # Precompute thin SVD once per fold with strictly fold-local FP64 means.
    fold_cache = []
    for f in range(N_FOLDS):
        tr = folds != f
        va = folds == f
        require(int(tr.sum()) > 0 and int(va.sum()) > 0, f"empty fold {f}")
        mu_in_f = np.mean(x[tr], axis=0)
        mu_tg_f = np.mean(y[tr], axis=0)
        xc_tr = x[tr] - mu_in_f[None, :]
        yc_tr = y[tr] - mu_tg_f[None, :]
        u, s, vt = np.linalg.svd(xc_tr, full_matrices=False)
        ut_yc = u.T @ yc_tr
        fold_cache.append((f, tr, va, mu_in_f, mu_tg_f, u, s, vt, ut_yc))

    grid_summary = []
    best = None
    for lam in lambdas:
        lam_f = float(lam)
        tr_metrics = []
        va_metrics = []
        eff_ranks = []
        for f, tr, va, mu_in_f, mu_tg_f, u, s, vt, ut_yc in fold_cache:
            w_f, eff_r = _svd_solve_weights(u, s, vt, ut_yc, lam_f)
            pred_tr = mu_tg_f[None, :] + (x[tr] - mu_in_f[None, :]) @ w_f
            pred_va = mu_tg_f[None, :] + (x[va] - mu_in_f[None, :]) @ w_f
            tr_metrics.append(eval_geometry(pred_tr, y[tr], mu_tg_f))
            va_metrics.append(eval_geometry(pred_va, y[va], mu_tg_f))
            eff_ranks.append(eff_r)

        def _avg(lst, key):
            return float(np.mean([m[key] for m in lst]))

        row = {
            "lambda": lam_f,
            "oof_objective": _avg(va_metrics, "objective"),
            "oof_centered_cos": _avg(va_metrics, "centered_cos"),
            "oof_raw_cos": _avg(va_metrics, "raw_cos"),
            "oof_norm_mse": _avg(va_metrics, "norm_mse"),
            "oof_rel_l2": _avg(va_metrics, "rel_l2"),
            "train_centered_cos": _avg(tr_metrics, "centered_cos"),
            "train_raw_cos": _avg(tr_metrics, "raw_cos"),
            "train_norm_mse": _avg(tr_metrics, "norm_mse"),
            "train_rel_l2": _avg(tr_metrics, "rel_l2"),
            "cv_mean_effective_rank": float(np.mean(eff_ranks)),
            "folds": va_metrics,
        }
        grid_summary.append(row)
        # Tie-break: prefer larger lambda (stronger regularization).
        if best is None or (row["oof_objective"] < best["oof_objective"] - 1e-12) or (
            abs(row["oof_objective"] - best["oof_objective"]) <= 1e-12
            and row["lambda"] > best["lambda"]
        ):
            best = row

    best_lam = best["lambda"]
    oof_ccos = best["oof_centered_cos"]
    tr_ccos = best["train_centered_cos"]
    overfit_gap_hit = bool(oof_ccos < tr_ccos - OVERFIT_GAP)
    overfit_floor_hit = bool(oof_ccos < OVERFIT_FLOOR)
    ridge_overfit = bool(overfit_gap_hit or overfit_floor_hit)

    # Refit once on all 256 N_train nouns (1,024 examples) at lambda*.
    mu_in = np.mean(x, axis=0)
    mu_target = np.mean(y, axis=0)
    xc = x - mu_in[None, :]
    yc = y - mu_target[None, :]
    u_all, s_all, vt_all = np.linalg.svd(xc, full_matrices=False)
    w_all, eff_rank_all = _svd_solve_weights(u_all, s_all, vt_all, u_all.T @ yc, best_lam)
    pred_all = mu_target[None, :] + xc @ w_all
    full_train_metrics = eval_geometry(pred_all, y, mu_target)

    weights = {
        "mu_in": torch.from_numpy(mu_in.astype(np.float32)),
        "mu_target": torch.from_numpy(mu_target.astype(np.float32)),
        "W": torch.from_numpy(w_all.astype(np.float32)),
    }
    require(all(torch.isfinite(t).all() for t in weights.values()), "nonfinite ridge weights")

    summary = {
        "n_examples": int(n),
        "dim": int(d),
        "underdetermined_n_lt_d": bool(n < d),
        "n_folds": N_FOLDS,
        "lambda_grid": [float(v) for v in lambdas],
        "selected_lambda": float(best_lam),
        "effective_rank_at_lambda_star": float(eff_rank_all),
        "oof_centered_cos": float(oof_ccos),
        "oof_raw_cos": float(best["oof_raw_cos"]),
        "oof_norm_mse": float(best["oof_norm_mse"]),
        "oof_rel_l2": float(best["oof_rel_l2"]),
        "train_centered_cos": float(tr_ccos),
        "train_raw_cos": float(best["train_raw_cos"]),
        "train_norm_mse": float(best["train_norm_mse"]),
        "train_rel_l2": float(best["train_rel_l2"]),
        "full_train": full_train_metrics,
        "overfit_gap_threshold": OVERFIT_GAP,
        "overfit_floor_threshold": OVERFIT_FLOOR,
        "overfit_gap_triggered": overfit_gap_hit,
        "overfit_floor_triggered": overfit_floor_hit,
        "ridge_overfit": ridge_overfit,
        "eligible": not ridge_overfit,
        "cv_grid": [
            {k: v for k, v in r.items() if k != "folds"} for r in grid_summary
        ],
    }
    return weights, summary


def save_ridge_weights(path, weights):
    save_file(weights, str(path))
    return sha(path)


def load_ridge_weights(path, expected_sha=None):
    pin = sha(path)
    if expected_sha is not None:
        require(pin == expected_sha, f"ridge weight pin drift: {pin}")
    sd = load_file(str(path), device="cpu")
    require(set(sd) == {"mu_in", "mu_target", "W"}, "ridge state_dict keys drift")
    require(
        all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in sd.values()),
        "ridge tensor dtype/finiteness drift",
    )
    return sd, pin


def apply_ridge(vectors, weights):
    """Apply frozen centered ridge map in FP32 and cast to BF16."""
    device = vectors.device
    v = vectors.detach().to(torch.float32)
    mu_in = weights["mu_in"].to(device=device, dtype=torch.float32)
    mu_target = weights["mu_target"].to(device=device, dtype=torch.float32)
    w = weights["W"].to(device=device, dtype=torch.float32)
    require(
        v.ndim == 2
        and v.shape[1] == mu_in.shape[0]
        and w.shape == (mu_in.shape[0], mu_target.shape[0])
        and torch.isfinite(v).all(),
        "invalid ridge input shape or finiteness",
    )
    pred = mu_target.unsqueeze(0) + (v - mu_in.unsqueeze(0)) @ w
    out = pred.to(torch.bfloat16).contiguous()
    require(torch.isfinite(out).all(), "nonfinite ridge BF16 output")
    return out
