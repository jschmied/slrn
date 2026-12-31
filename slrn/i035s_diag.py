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
SCHEMA = "slrn.i035s_diag.v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unit(y: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(y, axis=-1, keepdims=True)
    return y / np.where(n < pre.ZERO_VEC_EPS, 1.0, n)


def _q(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64).ravel()
    return {"p50": float(np.median(x)), "p95": float(np.percentile(x, 95.0)), "mean": float(np.mean(x))}


def build_panel(seed: int, n_suf: int = 512, n_start: int = 16, kmax: int = 16) -> dict[str, np.ndarray]:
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
def rollout(model: mod.BaseEC7Arm, s0: np.ndarray, v_ops: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return per-step raw states and decoded outputs, step 0 = encode_init (before any op)."""
    model.eval()
    st = model.encode_init(torch.from_numpy(s0.astype(np.float32)))
    states, outs = [st.double().numpy()], [model.decode_state(st).double().numpy()]
    for t in range(v_ops.shape[1]):
        st = model.step_state(st, torch.from_numpy(v_ops[:, t].astype(np.float32)))
        states.append(st.double().numpy())
        outs.append(model.decode_state(st).double().numpy())
    return states, outs


def _pair_angles(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return pre.su2_angle_deg(a, b), pre.so3_angle_deg(a, b)


def _spread_across_axis0(x: np.ndarray, kind: str) -> dict[str, Any]:
    """x: (A, B, D). Mean over B of the mean pairwise distance among the A rows."""
    a = x.shape[0]
    iu = np.triu_indices(a, 1)
    if kind == "l2":
        d = np.linalg.norm(x[iu[0]] - x[iu[1]], axis=-1)  # (pairs, B)
        return _q(d.mean(axis=0))
    su2, so3 = _pair_angles(x[iu[0]], x[iu[1]])
    return {"SU2": _q(su2.mean(axis=0)), "SO3": _q(so3.mean(axis=0))}


def _eff_rank(x: np.ndarray) -> float:
    x = x.reshape(-1, x.shape[-1])
    x = x - x.mean(axis=0, keepdims=True)
    ev = np.clip(np.linalg.eigvalsh(np.cov(x, rowvar=False)), 0.0, None)
    tot = float(ev.sum())
    return float(tot * tot / float((ev * ev).sum())) if tot > 0 else 0.0


def _state_stats(st: np.ndarray) -> dict[str, Any]:
    flat = st.reshape(-1, st.shape[-1])
    out: dict[str, Any] = {
        "dim": int(flat.shape[1]),
        "frac_abs_gt_0p99": float(np.mean(np.abs(flat) > 0.99)),
        "per_unit_var": _q(flat.var(axis=0)),
        "effective_rank": _eff_rank(flat),
    }
    vals = np.unique(np.round(flat, 6))
    if vals.size <= 2:
        bits = (flat > vals.min()).astype(np.float64) if vals.size == 2 else np.zeros_like(flat)
        p = bits.mean(axis=0)
        out["binary"] = {"active_bit_frac": float(np.mean((p > 0.0) & (p < 1.0)))}
        x = (st > vals.min()).astype(np.float64)  # (A, B, D)
        a = x.shape[0]
        iu = np.triu_indices(a, 1)
        ham = np.abs(x[iu[0]] - x[iu[1]]).sum(axis=-1)
        out["binary"]["hamming_across_starts"] = _q(ham.mean(axis=0))
    return out


def q1(model: mod.BaseEC7Arm, panel: dict[str, np.ndarray]) -> dict[str, Any]:
    q0, v_suf, q_suf = panel["q_start"], panel["v_suf"], panel["q_suf"]
    n_start, n_suf, kmax = q0.shape[0], v_suf.shape[0], v_suf.shape[1]
    s0 = np.repeat(q0, n_suf, axis=0)                      # start-major (n_start*n_suf, 4)
    ops = np.tile(v_suf, (n_start, 1, 1))
    states, outs = rollout(model, s0, ops)
    res: dict[str, Any] = {}
    sub = min(n_suf, 64)
    for k in K_LIST:
        if k > kmax:
            continue
        st = states[k].reshape(n_start, n_suf, -1)
        y = _unit(outs[k].reshape(n_start, n_suf, -1))
        qt = np.repeat(q0[:, None, :], n_suf, axis=1)
        for t in range(k):
            qt = pre.quat_mul(np.broadcast_to(q_suf[None, :, t], qt.shape), qt)
        err_su2, err_so3 = _pair_angles(qt, y)
        res[f"k{k}"] = {
            "truth_error": {"SU2": _q(err_su2), "SO3": _q(err_so3)},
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
            "state": _state_stats(st),
        }
    return res


def q2(model: mod.BaseEC7Arm, panel: dict[str, np.ndarray]) -> dict[str, Any]:
    g, h, q0 = panel["g"], panel["h"], panel["q2_start"]
    v_suf, q_suf = panel["v_suf2"], panel["q_suf2"]
    v_g, v_h = pre.log_su2(g), pre.log_su2(h)
    hg = pre.quat_mul(h, g)
    v_hg = pre.log_su2(hg)  # derived: offline composition
    out: dict[str, Any] = {"law": {}, "hg": "derived offline (quat_mul(h, g)), as in the main V2 probe"}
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
        ys, yc = _unit(o_seq[-1]), _unit(o_comp[-1])
        row = {}
        for name, (a, b) in {"truth_seq": (qt, ys), "truth_comp": (qt, yc), "law_consist": (ys, yc)}.items():
            e2, e3 = _pair_angles(a, b)
            row[name] = {"SU2": _q(e2), "SO3": _q(e3)}
        out["law"][f"k{k}"] = row
    # per-step full rollout vs matched one-step restart from the true previous quaternion
    v_all = np.concatenate([v_g[:, None], v_h[:, None], v_suf], axis=1)
    q_all = np.concatenate([g[:, None], h[:, None], q_suf], axis=1)
    _, o_full = rollout(model, q0, v_all)
    q_prev, steps = q0, []
    for t in range(v_all.shape[1]):
        q_next = pre.quat_mul(q_all[:, t], q_prev)
        _, o_rest = rollout(model, q_prev, v_all[:, t : t + 1])
        f2, f3 = _pair_angles(q_next, _unit(o_full[t + 1]))
        r2, r3 = _pair_angles(q_next, _unit(o_rest[-1]))
        steps.append({"step": t + 1, "full": {"SU2": _q(f2), "SO3": _q(f3)},
                      "restart": {"SU2": _q(r2), "SO3": _q(r3)}})
        if t == 0:
            out["step1_full_equals_restart_max_abs"] = float(np.max(np.abs(o_full[1] - o_rest[-1])))
        q_prev = q_next
    out["steps"] = steps
    return out


def diagnose(model: mod.BaseEC7Arm, panel: dict[str, np.ndarray]) -> dict[str, Any]:
    return {"q1": q1(model, panel), "q2": q2(model, panel)}


def run(run_dir: Path, out: Path, seed: int = DIAG_SEED) -> dict[str, Any]:
    if seed in s.FORBIDDEN_I035_SEEDS or seed in s.RETIRED_EXPOSED_SCREEN_SEEDS or seed in s.SCREEN_SEEDS:
        raise ValueError(f"Refusing seed {seed}: registered or retired")
    if out.exists():
        raise ValueError(f"{out} exists; refusing to overwrite")
    man_path = run_dir / "manifest.json"
    man = json.loads(man_path.read_text())
    panel = build_panel(seed)
    cells: dict[str, Any] = {}
    for slot in man["primary_128b_slots"]:
        for sd in man["seeds"]:
            name = f"{slot}_seed{sd}"
            cell = json.loads((run_dir / f"{name}.json").read_text())
            ck = run_dir / f"{name}.pt"
            if _sha(ck) != man["file_sha256"][f"{name}.pt"] or _sha(run_dir / f"{name}.json") != man["file_sha256"][f"{name}.json"]:
                raise ValueError(f"{name}: hash mismatch with manifest")
            model = s._load_and_check_ckpt_i035s(
                ck, cell["arm"], cell["arch_id"], cell["spec"], "cpu", init_seed=s.PROJECT_SEED,
                expect_nonfinite_params=bool(cell["train_meta"]["nonfinite_params"]),
            )
            cells[name] = {"arm": cell["arm"], "arch_id": cell["arch_id"], "ckpt_sha256": _sha(ck),
                           **diagnose(model, panel)}
    rep = {"schema": SCHEMA, "seed": int(seed), "split": "val", "k_list": list(K_LIST),
           "n_starts": int(panel["q_start"].shape[0]), "n_suffixes": int(panel["v_suf"].shape[0]),
           "manifest_sha256": _sha(man_path), "source_sha256": _sha(Path(__file__)),
           "note": "Descriptive frozen-checkpoint diagnostic; no I-035s status, verdict or budget change.",
           "cells": cells}
    out.write_text(json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=DIAG_SEED)
    a = ap.parse_args()
    run(a.run_dir, a.out, a.seed)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
