"""I-035s-L: frozen CPU diagnostic of the L-bil-n_a1 and R_a1 I-035s checkpoints, descriptive only.

Scope (codex #6826, advisor #6829): no training, V_val operations plus derived hg inputs only, fresh
panel seed 891811 (reserved in the exposure log), four pinned checkpoints (L-bil-n_a1 and R_a1,
seeds 891775/891776) bound to the published I-035s manifest before the draw. The decision this
informs is which intervention to test next; it cannot establish a structural limit or the cause of
training.

W   L-bil-n weights: W(v) = sum_r e_r(v) core_r and bias b (hidden basis is arbitrary). Scale-free
    singular-value anisotropy sigma_1/sigma_4, distance of W/mean(sigma) to the nearest orthogonal
    matrix, |b| relative to the pre-normalisation norm, clamp hits, and the antipodal break
    |f(v,-h) + f(v,h)| (zero for any linear map, non-zero only through b).
F   Decoded left-quaternion fit per operation: a = normalize(sum_i y_i conj(x_i)) over fit starts,
    where y_i is the signed decoded output after one step. Held-out residual on disjoint test
    starts, fitted-a error vs truth (signed SU(2) geodesic, rotation-angle error, axis error with
    the axis masked where the truth is within AXIS_MASK_DEG of +-1), binned by operation angle |v|.
C   Composition: a_g, a_h and a_hg fitted independently on the fit starts (hg is the logged derived
    input, as in the V2 probe). On the test starts: predicted law error angle(a_h a_g x, a_hg x)
    vs the actual law error of the model (2-step rollout vs 1-step hg), per sample, plus each vs
    truth.
    Controls: k=0 reconstruction and decode/unit/re-encode between the two steps.
D   Drift: 18-step rollout (g, h, 16 val suffix ops) on the test starts; per step full error,
    one-step restart error from the true previous quaternion and (L-bil-n) pre-normalisation norm.

Strata are kept separate: val_single (sampled V_val ops), main_hg, same_axis_hg, neg_inverse_hg
(derived hg; neg_inverse hg = -1, log_su2 -> (2 pi, 0, 0), axis undefined and masked).
"""

from __future__ import annotations

import argparse
import hashlib
import fcntl
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from slrn import ec7_models as mod
from slrn import ec7_preflight as pre
from slrn import ec7s_run as s
from slrn import i035s_diag as dg

PANEL_SEED = 891811
SMOKE_SEED = 891818
N_FIT = 256          # fit starts (Haar), disjoint from the test starts
N_TEST = 256         # held-out test starts
N_OPS = 128          # operations (or pairs) per stratum
N_DRIFT = 512        # drift sequences
DRIFT_SUFFIX = 16
AXIS_MASK_DEG = 1.0  # truth rotation within this of identity or -1 -> axis error masked
ANGLE_BINS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 2 * np.pi + 1e-9)
ARMS = ("L-bil-n", "R")
STRATA = ("val_single", "main_hg", "same_axis_hg", "neg_inverse_hg")
SCHEMA = "slrn.i035s_ldiag.v1"
CLAMP_MIN = 1e-6     # ec7_models L-bil-n normalisation clamp


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _q(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), "p50": float(np.median(x)), "p95": float(np.percentile(x, 95.0)),
            "mean": float(np.mean(x)), "max": float(np.max(x))}


def _unit(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.linalg.norm(y, axis=-1, keepdims=True)
    zero = n[..., 0] < pre.ZERO_VEC_EPS
    return y / np.where(n < pre.ZERO_VEC_EPS, 1.0, n), zero


def _err(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Signed SU(2) and SO(3) geodesic errors; zero-norm on either side scores 180 (registered)."""
    ua, za = _unit(a)
    ub, zb = _unit(b)
    z = za | zb
    return {"SU2": np.where(z, 180.0, pre.su2_angle_deg(ua, ub)),
            "SO3": np.where(z, 180.0, pre.so3_angle_deg(ua, ub)), "zero": z}


def _sumq(e: dict[str, Any]) -> dict[str, Any]:
    return {"SU2": _q(e["SU2"]), "SO3": _q(e["SO3"]), "zero_vec_rate": float(np.mean(e["zero"]))}


def rot_angle(q: np.ndarray) -> np.ndarray:
    """Signed SU(2) rotation angle in [0, 2 pi] (radians)."""
    return np.linalg.norm(pre.log_su2(q), axis=-1)


def _axis_defined(q: np.ndarray) -> np.ndarray:
    th = np.degrees(rot_angle(q))
    return (th > AXIS_MASK_DEG) & (th < 360.0 - AXIS_MASK_DEG)


def axis_err_deg(a: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Angle between rotation axes; valid only where BOTH axes are defined (not within
    AXIS_MASK_DEG of +-1). Returns (error, truth_defined, fit_defined)."""
    t_ok, a_ok = _axis_defined(t), _axis_defined(a)
    ua, _ = _unit(a[..., 1:])
    ut, _ = _unit(t[..., 1:])
    c = np.clip(np.sum(ua * ut, axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(c)), t_ok, a_ok


FIT_NORM_MIN = 1e-6  # mean |sum y conj(x)| / n below this: fitted factor undefined


def fit_left_with_norm(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares unit a with y ~ a x over rows (x, y: [..., n, 4], unit). Returns (a, mean
    resultant length |sum y conj(x)| / n in [0, 1]); where that length is below FIT_NORM_MIN the
    factor is undefined and returned as the zero vector."""
    m = pre.quat_mul(y, pre.quat_inv(x)).sum(axis=-2)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    rlen = n[..., 0] / x.shape[-2]
    a = np.where((rlen < FIT_NORM_MIN)[..., None], 0.0, m / np.maximum(n, 1e-12))
    return a, rlen  # undefined factors are the zero vector, scored 180 by the zero-norm rule


def fit_left(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return fit_left_with_norm(x, y)[0]


def build_panel(seed: int, n_fit: int = N_FIT, n_test: int = N_TEST, n_ops: int = N_OPS,
                n_drift: int = N_DRIFT) -> dict[str, np.ndarray]:
    """One panel shared by the four checkpoints; all sampled operations from the val split."""
    rng = np.random.default_rng(int(seed))
    p: dict[str, np.ndarray] = {
        "x_fit": pre.sample_haar_su2(rng, (n_fit,)),
        "x_test": pre.sample_haar_su2(rng, (n_test,)),
    }
    _, p["val_single"] = pre.sample_t2_ops(rng, "val", (n_ops,))
    _, g = pre.sample_t2_ops(rng, "val", (n_ops,))
    _, h = pre.sample_t2_ops(rng, "val", (n_ops,))
    p["main_g"], p["main_h"] = g, h
    g, h = pre.sample_t2_same_axis_pairs(rng, n_pairs=n_ops, split="val")
    p["same_axis_g"], p["same_axis_h"] = g, h
    _, g = pre.sample_t2_ops(rng, "val", (n_ops,))
    p["neg_inverse_g"], p["neg_inverse_h"] = g, -pre.quat_inv(g)
    p["drift_x"] = pre.sample_haar_su2(rng, (n_drift,))
    _, p["drift_ops"] = pre.sample_t2_ops(rng, "val", (n_drift, DRIFT_SUFFIX + 2))
    return p


def _ops_for(p: dict[str, np.ndarray], stratum: str) -> np.ndarray:
    if stratum == "val_single":
        return p["val_single"]
    pre_ = stratum[: -len("_hg")]
    return pre.quat_mul(p[f"{pre_}_h"], p[f"{pre_}_g"])  # derived offline, as in the V2 probe


@torch.no_grad()
def _enc(model: mod.BaseEC7Arm, x: np.ndarray) -> torch.Tensor:
    return model.encode_init(torch.from_numpy(x.astype(np.float32)))


@torch.no_grad()
def _step(model: mod.BaseEC7Arm, st: torch.Tensor, v: np.ndarray) -> torch.Tensor:
    return model.step_state(st, torch.from_numpy(v.astype(np.float32)))


@torch.no_grad()
def _dec(model: mod.BaseEC7Arm, st: torch.Tensor) -> np.ndarray:
    return model.decode_state(st).double().numpy()


def one_step(model: mod.BaseEC7Arm, x: np.ndarray, q_ops: np.ndarray) -> np.ndarray:
    """Decoded output for every (op, start): returns [n_ops, n_x, 4]."""
    n_op, n_x = q_ops.shape[0], x.shape[0]
    v = np.repeat(pre.log_su2(q_ops), n_x, axis=0)
    xx = np.tile(x, (n_op, 1))
    return _dec(model, _step(model, _enc(model, xx), v)).reshape(n_op, n_x, 4)


def two_step(model: mod.BaseEC7Arm, x: np.ndarray, g: np.ndarray, h: np.ndarray,
             reencode: bool = False) -> np.ndarray:
    n_op, n_x = g.shape[0], x.shape[0]
    vg = np.repeat(pre.log_su2(g), n_x, axis=0)
    vh = np.repeat(pre.log_su2(h), n_x, axis=0)
    st = _step(model, _enc(model, np.tile(x, (n_op, 1))), vg)
    if reencode:
        st = _enc(model, _unit(_dec(model, st))[0])
    return _dec(model, _step(model, st, vh)).reshape(n_op, n_x, 4)


def _bin_by_angle(theta: np.ndarray, err: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for lo, hi in zip(ANGLE_BINS[:-1], ANGLE_BINS[1:]):
        m = (theta >= lo) & (theta < hi)
        if np.any(m):
            rows.append({"theta_lo": lo, "theta_hi": float(min(hi, 2 * np.pi)), **_q(err[m])})
    return rows


def fit_section(model: mod.BaseEC7Arm, p: dict[str, np.ndarray], stratum: str) -> dict[str, Any]:
    q = _ops_for(p, stratum)
    y_fit, z_fit = _unit(one_step(model, p["x_fit"], q))
    y_fit = np.where(z_fit[..., None], 0.0, y_fit)  # zero-norm outputs do not vote
    a, rlen = fit_left_with_norm(np.broadcast_to(p["x_fit"], y_fit.shape), y_fit)
    fit_ok = rlen >= FIT_NORM_MIN
    y_test = one_step(model, p["x_test"], q)
    pred = pre.quat_mul(a[:, None, :], np.broadcast_to(p["x_test"], y_test.shape))
    truth = pre.quat_mul(q[:, None, :], np.broadcast_to(p["x_test"], y_test.shape))
    resid = _err(pred, y_test)
    actual = _err(truth, y_test)
    a_vs_t = _err(a, q)
    th_t, th_a = rot_angle(q), rot_angle(a)
    ax, t_ok, a_ok = axis_err_deg(a, q)
    valid = t_ok & a_ok & fit_ok
    per_op_actual_p50 = np.median(actual["SU2"], axis=1)
    return {
        "n_ops": int(q.shape[0]),
        "fit_zero_vec_rate": float(np.mean(z_fit)),
        "heldout_fit_residual": _sumq(resid),
        "actual_vs_truth": _sumq(actual),
        "fitted_a_vs_truth": _sumq(a_vs_t),
        "rot_angle_err_deg": _q(np.degrees(np.abs(th_a - th_t))[fit_ok]),  # defined fits only
        "axis_err_deg": _q(ax[valid]),
        "axis_masked_truth": int(np.sum(~t_ok)),
        "axis_masked_fit": int(np.sum(t_ok & ~a_ok)),
        "fit_undefined": int(np.sum(~fit_ok)),
        "fit_resultant_length": _q(rlen),
        "fitted_a_vs_truth_by_op_angle": _bin_by_angle(th_t, a_vs_t["SU2"]),
        "actual_p50_by_op_angle": _bin_by_angle(th_t, per_op_actual_p50),
    }


def composition_section(model: mod.BaseEC7Arm, p: dict[str, np.ndarray],
                        pair: str) -> dict[str, Any]:
    g, h = p[f"{pair}_g"], p[f"{pair}_h"]
    hg = pre.quat_mul(h, g)
    xf = p["x_fit"]
    a = {}
    fit_meta = {}
    for name, q in (("g", g), ("h", h), ("hg", hg)):
        y, z = _unit(one_step(model, xf, q))
        y = np.where(z[..., None], 0.0, y)
        a[name], rl = fit_left_with_norm(np.broadcast_to(xf, y.shape), y)
        fit_meta[name] = {"fit_zero_vec_rate": float(np.mean(z)),
                          "fit_undefined": int(np.sum(rl < FIT_NORM_MIN))}
    xt = np.broadcast_to(p["x_test"], (g.shape[0],) + p["x_test"].shape)
    pred_seq = pre.quat_mul(a["h"][:, None], pre.quat_mul(a["g"][:, None], xt))
    pred_dir = pre.quat_mul(a["hg"][:, None], xt)
    act_seq = two_step(model, p["x_test"], g, h)
    act_dir = one_step(model, p["x_test"], hg)
    act_seq_re = two_step(model, p["x_test"], g, h, reencode=True)
    truth = pre.quat_mul(hg[:, None], xt)
    pred_law, act_law = _err(pred_seq, pred_dir), _err(act_seq, act_dir)
    angles = {}
    for name, q in (("g", g), ("h", h), ("hg", hg)):
        th = rot_angle(q)  # signed SU(2) input norm |v| in [0, 2 pi]
        angles[name] = {"su2_norm_over_pi": _q(th / np.pi),
                        "so3_folded_phi_over_pi": _q(np.minimum(th, 2 * np.pi - th) / np.pi)}
    return {
        "n_pairs": int(g.shape[0]),
        "observed_angles": angles,
        "fit_meta": fit_meta,
        "predicted_law_err": _sumq(pred_law),
        "actual_law_err": _sumq(act_law),
        "actual_minus_predicted_law_SU2": _q(act_law["SU2"] - pred_law["SU2"]),
        "abs_actual_minus_predicted_law_SU2": _q(np.abs(act_law["SU2"] - pred_law["SU2"])),
        "pred_seq_vs_truth": _sumq(_err(truth, pred_seq)),
        "pred_dir_vs_truth": _sumq(_err(truth, pred_dir)),
        "pred_seq_vs_actual_seq": _sumq(_err(pred_seq, act_seq)),
        "pred_dir_vs_actual_dir": _sumq(_err(pred_dir, act_dir)),
        "actual_seq_vs_truth": _sumq(_err(truth, act_seq)),
        "actual_dir_vs_truth": _sumq(_err(truth, act_dir)),
        "reencode_seq_vs_truth": _sumq(_err(truth, act_seq_re)),
        "reencode_seq_vs_actual_seq": _sumq(_err(act_seq_re, act_seq)),
    }


def left_matrix(q: np.ndarray) -> np.ndarray:
    """4x4 matrix of x -> q x (Hamilton product, (w, x, y, z) order)."""
    w, x, y, z = q
    return np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]])


_LBASIS = np.stack([left_matrix(e) for e in np.eye(4)])  # orthogonal, each |.|_F^2 = 4


def dist_to_left_quat(m: np.ndarray) -> np.ndarray:
    """Relative Frobenius distance of each 4x4 m to the subspace {L(q)} (scale-free, in [0, 1])."""
    c = np.einsum("bij,kij->bk", m, _LBASIS) / 4.0
    proj = np.einsum("bk,kij->bij", c, _LBASIS)
    return np.linalg.norm(m - proj, axis=(-2, -1)) / np.maximum(
        np.linalg.norm(m, axis=(-2, -1)), 1e-12)


def _mat_stats(m: np.ndarray) -> dict[str, Any]:
    sv = np.linalg.svd(m, compute_uv=False)
    u, _, vt = np.linalg.svd(m)
    mn = m / np.maximum(sv.mean(axis=-1), 1e-12)[:, None, None]
    return {"sigma1_over_sigma4": _q(sv[:, 0] / np.maximum(sv[:, -1], 1e-12)),
            "dist_to_orthogonal_scale_free": _q(
                np.linalg.norm(mn - u @ vt, axis=(-2, -1)) / np.sqrt(m.shape[-1])),
            "dist_to_left_quaternion_rel": _q(dist_to_left_quat(m))}


@torch.no_grad()
def weight_section(model: mod.BaseEC7Arm, p: dict[str, np.ndarray]) -> dict[str, Any]:
    """L-bil-n only: inspect W(v) and the bias in the (arbitrary) hidden basis."""
    enc_w = model.init_enc.weight.double().numpy()
    dec_w = model.dec.weight.double().numpy()
    out: dict[str, Any] = {
        "bias_norm": float(model.bil_bias.norm()),
        "init_enc": {**_mat_stats(enc_w[None]), "bias_norm": float(model.init_enc.bias.norm())},
        "dec": {**_mat_stats(dec_w[None]), "bias_norm": float(model.dec.bias.norm())},
    }
    h = _enc(model, p["x_fit"])
    for stratum in STRATA:
        q = _ops_for(p, stratum)
        e = model.op_enc(torch.from_numpy(pre.log_su2(q).astype(np.float32)))
        w = torch.einsum("br,rij->bij", e, model.bil_core).double().numpy()
        sv = np.linalg.svd(w, compute_uv=False)
        u, _, vt = np.linalg.svd(w)
        wn = w / np.maximum(sv.mean(axis=-1), 1e-12)[:, None, None]
        orth = np.linalg.norm(wn - u @ vt, axis=(-2, -1)) / np.sqrt(w.shape[-1])
        hh = h.double().numpy()
        b = model.bil_bias.double().numpy()
        lin = np.einsum("bij,nj->bni", w, hh)
        n_pos = np.linalg.norm(lin + b, axis=-1)
        n_neg = np.linalg.norm(-lin + b, axis=-1)
        # antipodal outputs through the model itself (same clamped normalisation as training)
        n_op, n_x = q.shape[0], hh.shape[0]
        v = torch.from_numpy(np.repeat(pre.log_su2(q), n_x, axis=0).astype(np.float32))
        hx = h.repeat(n_op, 1)
        f_pos = model.step_state(hx, v).double().numpy()
        f_neg = model.step_state(-hx, v).double().numpy()
        out[stratum] = {
            "sigma1_over_sigma4": _q(sv[:, 0] / np.maximum(sv[:, -1], 1e-12)),
            "sigma_mean": _q(sv.mean(axis=-1)),
            "dist_to_orthogonal_scale_free": _q(orth),
            "prenorm_norm": _q(n_pos),
            "clamp_hits": int(np.sum(n_pos < CLAMP_MIN)),
            "clamp_hits_neg": int(np.sum(n_neg < CLAMP_MIN)),
            "bias_over_prenorm_norm": _q(np.linalg.norm(b) / np.maximum(n_pos, 1e-12)),
            "antipodal_break": _q(np.linalg.norm(f_pos + f_neg, axis=-1)),
            # linear approximation only: omits the encoder/decoder biases and the normalisation
            "decoded_frame_linear_approx_Q": _mat_stats(dec_w @ w @ enc_w),
        }
    return out


@torch.no_grad()
def end_to_end_antipodal(model: mod.BaseEC7Arm, p: dict[str, np.ndarray]) -> dict[str, Any]:
    """|dec(step(enc(-x), v)) + dec(step(enc(x), v))| over fit starts (0 for an exact SU(2) map)."""
    out = {}
    for stratum in STRATA:
        q = _ops_for(p, stratum)
        yp = one_step(model, p["x_fit"], q)
        yn = one_step(model, -p["x_fit"], q)
        out[stratum] = _q(np.linalg.norm(yp + yn, axis=-1))
    return out


@torch.no_grad()
def drift_section(model: mod.BaseEC7Arm, p: dict[str, np.ndarray], lbil: bool) -> dict[str, Any]:
    x, q_ops = p["drift_x"], p["drift_ops"]
    v_ops = pre.log_su2(q_ops)
    st = _enc(model, x)
    q_prev, rows = x, []
    for t in range(q_ops.shape[1]):
        vt = torch.from_numpy(v_ops[:, t].astype(np.float32))
        if lbil:
            e = model.op_enc(vt)
            w = torch.einsum("br,rij->bij", e, model.bil_core)
            raw = torch.bmm(w, st.unsqueeze(-1)).squeeze(-1) + model.bil_bias
            prenorm = _q(raw.norm(dim=-1).double().numpy())
        st = model.step_state(st, vt)
        q_next = pre.quat_mul(q_ops[:, t], q_prev)
        rest = one_step_rows(model, q_prev, q_ops[:, t])
        row = {"step": t + 1, "full": _sumq(_err(q_next, _dec(model, st))),
               "restart": _sumq(_err(q_next, rest))}
        if lbil:
            row["prenorm_norm"] = prenorm
        rows.append(row)
        q_prev = q_next
    return {"n": int(x.shape[0]), "steps": rows}


def one_step_rows(model: mod.BaseEC7Arm, x: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-paired one step: start x[i] with op q[i]."""
    return _dec(model, _step(model, _enc(model, x), pre.log_su2(q)))


def diagnose(model: mod.BaseEC7Arm, p: dict[str, np.ndarray], lbil: bool) -> dict[str, Any]:
    rec = _err(p["x_test"], _dec(model, _enc(model, p["x_test"])))
    out: dict[str, Any] = {
        "k0_reconstruction": _sumq(rec),
        "fit": {st: fit_section(model, p, st) for st in STRATA},
        "composition": {pr: composition_section(model, p, pr)
                        for pr in ("main", "same_axis", "neg_inverse")},
        "drift": drift_section(model, p, lbil),
        "end_to_end_antipodal": end_to_end_antipodal(model, p),
    }
    if lbil:
        out["weights"] = weight_section(model, p)
    return out


def load_cells(run_dir: Path) -> dict[str, tuple[dict[str, Any], mod.BaseEC7Arm, str]]:
    """Bind the published manifest, specs, code and every cell identity; reload L-bil-n and R."""
    man_path = run_dir / "manifest.json"
    if _sha(man_path) != dg.PINNED_MANIFEST_SHA256:
        raise ValueError("manifest is not the published I-035s manifest")
    man = json.loads(man_path.read_text())
    specs = s.get_primary_128b_specs()
    if man["spec_hashes"] != s._spec_hashes(specs) or \
            man["primary_128b_slots"] != [e["slot"] for e in specs]:
        raise ValueError("slot/spec hashes differ from the registered primary entries")
    if man["code_hashes"] != s._code_hashes():
        raise ValueError("ec7/ec7s code hashes differ from the published manifest")
    models = {}
    fs = man["file_sha256"]
    for slot in man["primary_128b_slots"]:
        for sd in man["seeds"]:
            name = f"{slot}_seed{sd}"
            cj, ck = run_dir / f"{name}.json", run_dir / f"{name}.pt"
            if _sha(ck) != fs[f"{name}.pt"] or _sha(cj) != fs[f"{name}.json"]:
                raise ValueError(f"{name}: hash mismatch with manifest")
            cell = json.loads(cj.read_text())
            if cell["arm"] not in ARMS:
                continue
            if (cell["slot"] != slot or int(cell["seed"]) != int(sd)
                    or cell["ckpt_sha256"] != _sha(ck) or cell["task"] != s.TASK
                    or cell["eval_split"] != s.EVAL_SPLIT):
                raise ValueError(f"{name}: cell identity mismatch")
            model = s._load_and_check_ckpt_i035s(
                ck, cell["arm"], cell["arch_id"], cell["spec"], "cpu", init_seed=s.PROJECT_SEED,
                expect_nonfinite_params=bool(cell["train_meta"]["nonfinite_params"]),
            )
            models[name] = (cell, model, _sha(ck))
    if sorted(c["arm"] for c, _, _ in models.values()) != ["L-bil-n"] * 2 + ["R"] * 2:
        raise ValueError(f"expected 2 L-bil-n + 2 R checkpoints, found {sorted(models)}")
    return models


def refused_seeds() -> frozenset[int]:
    return frozenset(s.FORBIDDEN_FORMAL_SEEDS | s.SCREEN_SEED_SET
                     | frozenset(s.RETIRED_EXPOSED_SCREEN_SEEDS)
                     | {dg.DIAG_SEED, dg.SMOKE_DIAG_SEED})


_STATUS = {tok: re.compile(rf"\b{tok}\b") for tok in ("RESERVED", "DRAWN")}


def _exposure_ok(text: str, seed: int, log: Path) -> None:
    """Single-use check across output paths: the seed is reserved and never drawn before."""
    lines = [ln for ln in text.splitlines() if re.search(rf"\b{seed}\b", ln)]
    if not any(_STATUS["RESERVED"].search(ln) for ln in lines):
        raise ValueError(f"seed {seed} is not reserved in {log}")
    if any(_STATUS["DRAWN"].search(ln) for ln in lines):
        raise ValueError(f"seed {seed} was already drawn per {log}")


def run(run_dir: Path, out: Path, *, exposure_log: Path, seed: int = PANEL_SEED,
        preflight: bool = False) -> dict[str, Any]:
    if seed != PANEL_SEED or seed in refused_seeds():
        raise ValueError(f"Refusing seed {seed}: the formal run draws only {PANEL_SEED}")
    if out.exists():
        raise ValueError(f"{out} exists; refusing to overwrite")
    if not out.parent.is_dir():
        raise ValueError(f"output directory {out.parent} missing")
    if not exposure_log.is_file():
        raise ValueError(f"exposure log {exposure_log} missing")
    _exposure_ok(exposure_log.read_text(), seed, exposure_log)  # early read-only check
    models = load_cells(run_dir)
    if preflight:
        return {"preflight_ok": True, "checkpoints": {n: h for n, (_, _, h) in models.items()}}
    with open(exposure_log, "r+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            _exposure_ok(fh.read(), seed, exposure_log)  # re-validate under the lock
            with open(out, "x") as fo:  # reserve the output before the draw
                fo.write("")
            fh.seek(0, 2)
            fh.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {seed} DRAWN once by "
                     f"slrn/i035s_ldiag.py (source sha256 {_sha(Path(__file__))[:16]}) -> {out}\n")
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    panel = build_panel(seed)  # first and only draw of the panel seed, after every check
    fps = {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
           for k, v in sorted(panel.items())}
    for (c, m, _) in models.values():
        m.eval()
    cells = {name: {"arm": c["arm"], "ckpt_sha256": h, **diagnose(m, panel, c["arm"] == "L-bil-n")}
             for name, (c, m, h) in models.items()}
    rep = {"schema": SCHEMA, "seed": int(seed), "split": "val", "strata": list(STRATA),
           "n_fit": N_FIT, "n_test": N_TEST, "n_ops": N_OPS, "n_drift": N_DRIFT,
           "axis_mask_deg": AXIS_MASK_DEG,
           "manifest_sha256": _sha(run_dir / "manifest.json"),
           "source_sha256": _sha(Path(__file__)), "draw_fingerprints_sha256": fps,
           "note": "Descriptive frozen-checkpoint diagnostic; selects the next intervention only.",
           "cells": cells}
    out.write_text(json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--exposure-log", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=PANEL_SEED)
    ap.add_argument("--preflight", action="store_true", help="checks and reloads only; no draw")
    a = ap.parse_args()
    r = run(a.run_dir, a.out, exposure_log=a.exposure_log, seed=a.seed, preflight=a.preflight)
    print(json.dumps(r, indent=1) if a.preflight else f"wrote {a.out}")


if __name__ == "__main__":
    main()
