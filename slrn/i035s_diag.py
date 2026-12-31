"""I-035s-d: frozen CPU diagnostic of the I-035s checkpoints (a66caed), descriptive only.

Scope (codex #6781/#6782): no training, no edits to registered code, V_val distribution only, fresh
analysis seed 891787 (reserved in the exposure log). Checkpoints are reloaded through the guarded
I-035s loader with PROJECT_SEED as the non-formal init seed (weights are then overwritten).

Q1  start sensitivity at a fixed validation suffix: the same 16 Haar starts crossed with 512 val
    suffixes, prefixes [:k] reused for k in {0, 1, 4, 16}. Hidden and decoded spread across starts
    (fixed suffix) vs across suffixes (fixed start), each beside the matched ground-truth spread.
Q2  V2-style error decomposition on matched samples: (g, h, suffix[:k]) vs derived hg (offline
    composition), truth errors and law consistency; then per-step full-rollout error vs a matched
    one-step restart from the true previous quaternion.
Q3  state statistics per depth: saturation, per-unit variance, effective rank; for binary states the
    active-bit fraction and Hamming spread across starts.

Readings are descriptive. Nothing here changes an I-035s status, verdict or budget conclusion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from slrn import ec7_models as mod
from slrn import ec7_preflight as pre
from slrn import ec7s_run as s

DIAG_SEED = 891787
SMOKE_DIAG_SEED = 891788
K_LIST = (0, 1, 4, 16)
N_SUF = 512          # Q1 suffixes and Q2 samples (fixed before any draw)
N_START = 16         # Q1 starts, crossed with every suffix
N_SUF_PAIRS = 64     # Q1 across-suffix spread uses all unordered pairs of the first 64 suffixes
ZERO_VAR = 1e-12     # total variance at or below this counts as zero (effective rank reported as 0)
SCHEMA = "slrn.i035s_diag.v1"
# Published I-035s manifest (docs/results/ec7s-i035s-2026-12-31/manifest.json, cleared #6766).
PINNED_MANIFEST_SHA256 = "a9d115870b7c36f171e2324b98e976ec87c321aed0f2bad34b7a891ea30934f8"

# Aggregation (fixed): a spread is computed per fixed suffix (or fixed start) as the mean over
# distinct unordered pairs of the crossed rows; quantiles (p50/p95) and the mean are then taken over
# the fixed suffixes (or starts). Task errors keep the registered 180 deg zero-norm convention;
# spreads use normalised outputs and report the zero-norm rate separately.


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unit(y: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(y, axis=-1, keepdims=True)
    return y / np.where(n < pre.ZERO_VEC_EPS, 1.0, n)


def _zero_rate(y: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(y, axis=-1) < pre.ZERO_VEC_EPS))


def _task_err(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Registered convention (pre.score_su2_so3): either raw vector zero-norm -> 180 deg."""
    a, b = a.reshape(-1, 4), b.reshape(-1, 4)
    eps = pre.ZERO_VEC_EPS
    zero = (np.linalg.norm(a, axis=-1) < eps) | (np.linalg.norm(b, axis=-1) < eps)
    ua, ub = _unit(a), _unit(b)
    e2 = np.where(zero, 180.0, pre.su2_angle_deg(ua, ub))
    e3 = np.where(zero, 180.0, pre.so3_angle_deg(ua, ub))
    return {"SU2": _q(e2), "SO3": _q(e3), "zero_vec_rate": float(np.mean(zero))}


def _q(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64).ravel()
    return {
        "p50": float(np.median(x)),
        "p95": float(np.percentile(x, 95.0)),
        "mean": float(np.mean(x)),
    }


def build_panel(
    seed: int, n_suf: int = N_SUF, n_start: int = N_START, kmax: int = 16
) -> dict[str, np.ndarray]:
    """One panel shared by all checkpoints. All operations from the val split."""
    rng = np.random.default_rng(int(seed))
    q_start = pre.sample_haar_su2(rng, (n_start,))
    v_suf, q_suf = pre.sample_t2_ops(rng, "val", (n_suf, kmax))
    _, g = pre.sample_t2_ops(rng, "val", (n_suf,))
    _, h = pre.sample_t2_ops(rng, "val", (n_suf,))
    q2_start = pre.sample_haar_su2(rng, (n_suf,))
    v_suf2, q_suf2 = pre.sample_t2_ops(rng, "val", (n_suf, kmax))
    return {
        "q_start": q_start, "v_suf": v_suf, "q_suf": q_suf,
        "g": g, "h": h, "q2_start": q2_start, "v_suf2": v_suf2, "q_suf2": q_suf2,
    }


@torch.no_grad()
def rollout(
    model: mod.BaseEC7Arm, s0: np.ndarray, v_ops: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return per-step raw states and decoded outputs, step 0 = encode_init (before any op)."""
    model.eval()
    st = model.encode_init(torch.from_numpy(s0.astype(np.float32)))
    states, outs = [st.double().numpy()], [model.decode_state(st).double().numpy()]
    for t in range(v_ops.shape[1]):
        st = model.step_state(st, torch.from_numpy(v_ops[:, t].astype(np.float32)))
        states.append(st.double().numpy())
        outs.append(model.decode_state(st).double().numpy())
    return states, outs


def _pair_angles(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # unit inputs
    return pre.su2_angle_deg(a, b), pre.so3_angle_deg(a, b)


def _spread_across_axis0(x: np.ndarray, kind: str) -> dict[str, Any]:
    """x: (A, B, D) raw vectors. For each of the B columns, the mean distance over distinct
    unordered pairs of the A rows; summary = quantiles/mean over the B columns of those per-column
    means (not pair quantiles). For angles, pairs with a zero-norm member are invalid: excluded
    and counted."""
    a = x.shape[0]
    iu = np.triu_indices(a, 1)
    if kind == "l2":
        d = np.linalg.norm(x[iu[0]] - x[iu[1]], axis=-1)  # (pairs, B)
        return {**_q(d.mean(axis=0)), "summary_of": "per-column mean pair distance"}
    ok = (np.linalg.norm(x, axis=-1) >= pre.ZERO_VEC_EPS)
    valid = ok[iu[0]] & ok[iu[1]]
    n_valid, n_total = int(valid.sum()), int(valid.size)
    out: dict[str, Any] = {"valid_pairs": n_valid, "total_pairs": n_total,
                           "summary_of": "per-column mean pair angle over valid pairs"}
    if n_valid == 0:
        out["SU2"] = out["SO3"] = None
        return out
    u = _unit(x)
    su2, so3 = _pair_angles(u[iu[0]], u[iu[1]])
    cols = valid.any(axis=0)
    w = valid.astype(np.float64)
    m2 = (su2 * w).sum(axis=0)[cols] / w.sum(axis=0)[cols]
    m3 = (so3 * w).sum(axis=0)[cols] / w.sum(axis=0)[cols]
    out["SU2"], out["SO3"] = _q(m2), _q(m3)
    return out


def _pooled_rank(st: np.ndarray) -> float:
    """Q3 only: participation ratio over all starts x suffixes pooled (not start sensitivity)."""
    x = st.reshape(-1, st.shape[-1])
    x = x - x.mean(axis=0, keepdims=True)
    ev = np.clip(np.linalg.eigvalsh(x.T @ x / max(x.shape[0] - 1, 1)), 0.0, None)
    tot = float(ev.sum())
    return float(tot * tot / float((ev * ev).sum())) if tot > ZERO_VAR else 0.0


def _rank_within_suffix(st: np.ndarray) -> dict[str, Any]:
    """st: (A starts, B suffixes, D). PCA across starts, centred per suffix (rank <= A-1)."""
    ranks, scales = [], []
    for j in range(st.shape[1]):
        x = st[:, j] - st[:, j].mean(axis=0, keepdims=True)
        ev = np.clip(np.linalg.eigvalsh(x.T @ x / max(st.shape[0] - 1, 1)), 0.0, None)
        tot = float(ev.sum())
        scales.append(tot)
        ranks.append(tot * tot / float((ev * ev).sum()) if tot > ZERO_VAR else 0.0)
    return {"effective_rank": _q(np.array(ranks)), "total_variance": _q(np.array(scales)),
            "max_rank": int(st.shape[0] - 1)}


def _state_stats(st: np.ndarray, k: int, binary: bool) -> dict[str, Any]:
    """st: (A starts, B suffixes, D)."""
    flat = st.reshape(-1, st.shape[-1])
    out: dict[str, Any] = {
        "dim": int(flat.shape[1]),
        "frac_abs_gt_0p99": float(np.mean(np.abs(flat) > 0.99)),
        "per_unit_var": _q(flat.var(axis=0)),
        "within_suffix_pca": _rank_within_suffix(st),
        "pooled_effective_rank_q3": _pooled_rank(st),
    }
    if k == 0:
        out["note"] = (
            "k=0 is the encoder output (for U a linear map): |h| > 0.99 here is not GRU saturation"
        )
    if binary:  # D-best slot: exact +-1 code, Hamming = ||x - y||^2 / 4
        if not np.all((flat == -1.0) | (flat == 1.0)):
            raise ValueError("D-best state is not an exact +-1 code")
        p = (flat > 0).mean(axis=0)
        iu = np.triu_indices(st.shape[0], 1)
        ham_s = ((st[iu[0]] - st[iu[1]]) ** 2).sum(axis=-1) / 4.0
        sub = st[:, :N_SUF_PAIRS].transpose(1, 0, 2)
        ju = np.triu_indices(sub.shape[0], 1)
        ham_x = ((sub[ju[0]] - sub[ju[1]]) ** 2).sum(axis=-1) / 4.0
        out["binary"] = {"active_bit_frac": float(np.mean((p > 0.01) & (p < 0.99))),
                         "hamming_across_starts_fixed_suffix": _q(ham_s.mean(axis=0)),
                         "hamming_across_suffixes_fixed_start": _q(ham_x.mean(axis=0))}
    return out


def q1(model: mod.BaseEC7Arm, panel: dict[str, np.ndarray], binary: bool = False) -> dict[str, Any]:
    q0, v_suf, q_suf = panel["q_start"], panel["v_suf"], panel["q_suf"]
    n_start, n_suf, kmax = q0.shape[0], v_suf.shape[0], v_suf.shape[1]
    s0 = np.repeat(q0, n_suf, axis=0)                      # start-major (n_start*n_suf, 4)
    ops = np.tile(v_suf, (n_start, 1, 1))
    states, outs = rollout(model, s0, ops)
    res: dict[str, Any] = {}
    sub = min(n_suf, N_SUF_PAIRS)
    for k in K_LIST:
        if k > kmax:
            continue
        st = states[k].reshape(n_start, n_suf, -1)
        y = outs[k].reshape(n_start, n_suf, -1)  # raw; spreads mask zero-norm pairs
        qt = np.repeat(q0[:, None, :], n_suf, axis=1)
        for t in range(k):
            qt = pre.quat_mul(np.broadcast_to(q_suf[None, :, t], qt.shape), qt)
        res[f"k{k}"] = {
            "truth_error": _task_err(qt, outs[k].reshape(n_start, n_suf, -1)),
            "decoded_zero_vec_rate": _zero_rate(outs[k]),
            "across_starts_fixed_suffix": {
                "hidden_l2": _spread_across_axis0(st, "l2"),
                "decoded": _spread_across_axis0(y, "angle"),
                "truth": _spread_across_axis0(qt, "angle"),
            },
            "across_suffixes_fixed_start": {
                "n_suffixes": sub,
                "hidden_l2": _spread_across_axis0(st[:, :sub].transpose(1, 0, 2), "l2"),
                "decoded": _spread_across_axis0(y[:, :sub].transpose(1, 0, 2), "angle"),
                "truth": _spread_across_axis0(qt[:, :sub].transpose(1, 0, 2), "angle"),
            },
            "state": _state_stats(st, k, binary),
        }
    return res


def q2(model: mod.BaseEC7Arm, panel: dict[str, np.ndarray]) -> dict[str, Any]:
    g, h, q0 = panel["g"], panel["h"], panel["q2_start"]
    v_suf, q_suf = panel["v_suf2"], panel["q_suf2"]
    v_g, v_h = pre.log_su2(g), pre.log_su2(h)
    hg = pre.quat_mul(h, g)
    v_hg = pre.log_su2(hg)  # derived: offline composition
    out: dict[str, Any] = {"law": {}, "n_samples": int(g.shape[0]),
                           "hg": "derived offline (quat_mul(h, g)), as in the main V2 probe"}
    for k in K_LIST:
        if k > v_suf.shape[1]:
            continue
        v_seq = np.concatenate([v_g[:, None], v_h[:, None], v_suf[:, :k]], axis=1)
        v_comp = np.concatenate([v_hg[:, None], v_suf[:, :k]], axis=1)
        qt = pre.quat_mul(hg, q0)
        for t in range(k):
            qt = pre.quat_mul(q_suf[:, t], qt)
        _, o_seq = rollout(model, q0, v_seq)
        _, o_comp = rollout(model, q0, v_comp)
        out["law"][f"k{k}"] = {
            "truth_seq": _task_err(qt, o_seq[-1]),
            "truth_comp": _task_err(qt, o_comp[-1]),
            "law_consist": _task_err(o_seq[-1], o_comp[-1]),
            "zero_vec_rate_seq": _zero_rate(o_seq[-1]),
        }
    # per-step full rollout vs matched one-step restart from the true previous quaternion
    v_all = np.concatenate([v_g[:, None], v_h[:, None], v_suf], axis=1)
    q_all = np.concatenate([g[:, None], h[:, None], q_suf], axis=1)
    _, o_full = rollout(model, q0, v_all)
    q_prev, steps = q0, []
    for t in range(v_all.shape[1]):
        q_next = pre.quat_mul(q_all[:, t], q_prev)
        _, o_rest = rollout(model, q_prev, v_all[:, t : t + 1])
        steps.append({"step": t + 1, "full": _task_err(q_next, o_full[t + 1]),
                      "restart": _task_err(q_next, o_rest[-1])})
        if t == 0:
            out["step1_full_equals_restart_max_abs"] = float(np.max(np.abs(o_full[1] - o_rest[-1])))
        q_prev = q_next
    out["steps"] = steps
    return out


def diagnose(
    model: mod.BaseEC7Arm, panel: dict[str, np.ndarray], binary: bool = False
) -> dict[str, Any]:
    return {"q1": q1(model, panel, binary), "q2": q2(model, panel)}


def run(
    run_dir: Path, out: Path, seed: int = DIAG_SEED, *, preflight: bool = False
) -> dict[str, Any]:
    retired = frozenset(s.RETIRED_EXPOSED_SCREEN_SEEDS)
    refused = s.FORBIDDEN_FORMAL_SEEDS | s.SCREEN_SEED_SET | retired
    if seed in refused:
        raise ValueError(f"Refusing seed {seed}: registered or retired")
    if out.exists():
        raise ValueError(f"{out} exists; refusing to overwrite")
    man_path = run_dir / "manifest.json"
    if _sha(man_path) != PINNED_MANIFEST_SHA256:
        raise ValueError("manifest is not the published I-035s manifest")
    man = json.loads(man_path.read_text())
    spec_hashes = s._spec_hashes(s.get_primary_128b_specs())
    slots = [e["slot"] for e in s.get_primary_128b_specs()]
    if man["spec_hashes"] != spec_hashes or man["primary_128b_slots"] != slots:
        raise ValueError("slot/spec hashes differ from the registered primary entries")
    if man["code_hashes"] != s._code_hashes():
        raise ValueError("ec7/ec7s code hashes differ from the published manifest")
    models: dict[str, tuple[dict[str, Any], mod.BaseEC7Arm, str]] = {}
    for slot in man["primary_128b_slots"]:
        for sd in man["seeds"]:
            name = f"{slot}_seed{sd}"
            cj, ck = run_dir / f"{name}.json", run_dir / f"{name}.pt"
            fs = man["file_sha256"]
            if _sha(ck) != fs[f"{name}.pt"] or _sha(cj) != fs[f"{name}.json"]:
                raise ValueError(f"{name}: hash mismatch with manifest")
            cell = json.loads(cj.read_text())
            if (
                cell["slot"] != slot
                or int(cell["seed"]) != int(sd)
                or cell["ckpt_sha256"] != _sha(ck)
                or cell["task"] != s.TASK
                or cell["eval_split"] != s.EVAL_SPLIT
            ):
                raise ValueError(f"{name}: cell identity mismatch")
            model = s._load_and_check_ckpt_i035s(
                ck, cell["arm"], cell["arch_id"], cell["spec"], "cpu", init_seed=s.PROJECT_SEED,
                expect_nonfinite_params=bool(cell["train_meta"]["nonfinite_params"]),
            )
            if cell["arm"] == "D-best":
                # 16-byte contract at init and every step
                model = s.PackedDiscreteRolloutWrapper(model)
            models[name] = (cell, model, _sha(ck))
    if len(models) != 8:
        raise ValueError(f"expected 8 checkpoints, found {len(models)}")
    if preflight:  # every identity check and reload done; the diagnostic seed is not drawn
        return {"preflight_ok": True, "checkpoints": {n: h for n, (_, _, h) in models.items()}}
    panel = build_panel(seed)  # first and only draw of the diagnostic seed, after every check
    fingerprints = {
        k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
        for k, v in sorted(panel.items())
    }
    cells = {name: {"arm": c["arm"], "arch_id": c["arch_id"], "ckpt_sha256": h,
                    **diagnose(m, panel, binary=c["arm"] == "D-best")}
             for name, (c, m, h) in models.items()}
    rep = {"schema": SCHEMA, "seed": int(seed), "split": "val", "k_list": list(K_LIST),
           "n_starts": int(panel["q_start"].shape[0]), "n_suffixes": int(panel["v_suf"].shape[0]),
           "manifest_sha256": _sha(man_path), "source_sha256": _sha(Path(__file__)),
           "draw_fingerprints_sha256": fingerprints,
           "aggregation": "per fixed suffix/start mean over "
           "distinct unordered pairs; p50/p95/mean over the fixed suffixes/starts",
           "note": "Descriptive frozen-checkpoint diagnostic; no I-035s status, verdict or budget "
           "change.",
           "cells": cells}
    out.write_text(json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=DIAG_SEED)
    ap.add_argument("--preflight", action="store_true", help="checks and reloads only; no draw")
    a = ap.parse_args()
    r = run(a.run_dir, a.out, a.seed, preflight=a.preflight)
    print(json.dumps(r, indent=1) if a.preflight else f"wrote {a.out}")


if __name__ == "__main__":
    main()
