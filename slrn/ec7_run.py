"""CLI runner, CPU calibrator, cost projector, and verifier for Exp E-C Phase E (I-035 / X5).

Implements locked training, validation selection, deciding evaluation, drift-vs-restart
with intermediate-step error trajectories, V2 compositional-consistency panels, V3
balanced-residue sweeps across d in {4, 16, 64}, per-cap cost projection, and sealed
offline checkpoint-replay verification against `docs/exp-ec7.md`.

All compared arms are learned (`slrn.ec7_models`); exact algebraic composition is a
calibration/ceiling reference ONLY and never a candidate mechanism.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from . import ec7_models as mod
from . import ec7_preflight as pre

TRAIN_STEPS_FULL: int = 10000
TRAIN_STEPS_SMOKE: int = 4
WARMUP_STEPS_FULL: int = 200
BATCH_SIZE: int = 128
BATCH_SIZE_SMOKE: int = 32
GRAD_CLIP: float = 1.0
WEIGHT_DECAY: float = 1e-4
NORM_REG_WEIGHT: float = 1e-3
MIN_LR_RATIO: float = 0.05

T1_T2_ARMS: tuple[str, ...] = (
    "R",
    "R-q",
    "L-bil",
    "L-bil-n",
    "L-mat-n",
    "L-orth",
    "D-best",
    "D-hybrid",
    "U",
)
L_ARMS: tuple[str, ...] = ("L-bil", "L-bil-n", "L-mat-n", "L-orth")
T3_ARMS: tuple[str, ...] = ("D-best", "R-q", "R", "U")
CAPS_ORDER: tuple[str, ...] = ("C_small", "C_mid", "C_large")
EVAL_DEPTHS_CONT: tuple[int, ...] = (1, 2, 4, 16, 64)
DRIFT_DEPTHS: tuple[int, ...] = (4, 16, 64)
T3_TEST_DEPTHS: tuple[int, ...] = (4, 16, 64)
DEFERRED_NON_GATING_PANELS: tuple[str, ...] = (
    "T0_order8_diagnostic",
    "T1_grid_only_stress_test",
    "T2_Q8_to_SU2_bridge",
    "matched_width_ablations",
)


def _no_dup_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def load_json_strict(path: Path) -> Any:
    """Parse JSON rejecting duplicate keys at any nesting level (#6399)."""
    return json.loads(path.read_text(), object_pairs_hook=_no_dup_pairs_hook)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _code_hashes() -> dict[str, str]:
    base = Path(__file__).resolve().parent
    return {
        name: _sha256_file(base / name)
        for name in ("ec7_preflight.py", "ec7_models.py", "ec7_run.py")
    }


def _prepare_fresh_out_dir(out_dir: Path) -> None:
    """Protect prior evidence by refusing any existing non-empty run directory (#6399)."""
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-empty run output directory: {out_dir}"
            )
    out_dir.mkdir(parents=True, exist_ok=True)


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    """Linear warmup over warmup_steps, then cosine decay to MIN_LR_RATIO."""
    if warmup_steps > 0 and step <= warmup_steps:
        return float(step) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
    return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cos_val


def _encode_zn_int(vals: np.ndarray, k_bits: int, n_mod: int) -> np.ndarray:
    """Encode integer(s) in Z_n as k binary bits + normalized scalar val / n."""
    v = np.asarray(vals, dtype=np.int64)
    bits = np.stack([(v >> j) & 1 for j in range(k_bits)], axis=-1).astype(np.float32)
    norm = (v.astype(np.float32) / float(n_mod))[..., None]
    return np.concatenate([bits, norm], axis=-1)


def _bits_from_int(vals: np.ndarray, k_bits: int) -> np.ndarray:
    """Exact binary bit targets of shape (..., k_bits) in {0.0, 1.0}."""
    v = np.asarray(vals, dtype=np.int64)
    return np.stack([(v >> j) & 1 for j in range(k_bits)], axis=-1).astype(np.float32)


def _int_from_bit_logits(logits: np.ndarray) -> np.ndarray:
    """Decode finite k binary bit logits (logit > 0) into integer residue in Z_n."""
    arr = np.asarray(logits)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Refusing to decode non-finite T3 bit logits")
    bits = (arr > 0.0).astype(np.int64)
    weights = 1 << np.arange(bits.shape[-1], dtype=np.int64)
    return np.sum(bits * weights, axis=-1)


def _chordal_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """Locked T1/T2 chordal MSE + 1e-3 * (||y||_2 - 1)^2 norm regularizer."""
    norms = torch.linalg.norm(y_pred, dim=-1)
    u_hat = y_pred / torch.clamp(norms, min=1e-6).unsqueeze(-1)
    dir_loss = torch.sum((u_hat - y_true) ** 2, dim=-1)
    norm_reg = NORM_REG_WEIGHT * ((norms - 1.0) ** 2)
    return torch.mean(dir_loss + norm_reg)


def _optimizer_state_bytes(opt: torch.optim.Optimizer) -> int:
    total = 0
    for st in opt.state.values():
        if isinstance(st, dict):
            for val in st.values():
                if torch.is_tensor(val):
                    total += int(val.numel() * val.element_size())
    return total


def _sample_train_batch_t1(
    rng: np.random.Generator, batch_size: int
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Exact 32 trajectories per depth d in {1, 2, 3, 4} (or balanced in smoke)."""
    per_d = batch_size // 4
    rem = batch_size % 4
    groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for idx, depth in enumerate((1, 2, 3, 4)):
        n_d = per_d + (1 if idx < rem else 0)
        if n_d == 0:
            continue
        x0 = pre.so2_vec(rng.uniform(0.0, 2.0 * math.pi, size=n_d))
        ops = pre.sample_t1_ops(rng, "train", (n_d, depth))
        y = pre.so2_rotate(x0, np.sum(ops, axis=1))
        groups.append(
            (
                x0.astype(np.float32),
                ops[..., None].astype(np.float32),
                y.astype(np.float32),
            )
        )
    return groups


def _sample_train_batch_t2(
    rng: np.random.Generator, batch_size: int
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Exact 32 trajectories per depth d in {1, 2, 3, 4} with Haar start q_0."""
    per_d = batch_size // 4
    rem = batch_size % 4
    groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for idx, depth in enumerate((1, 2, 3, 4)):
        n_d = per_d + (1 if idx < rem else 0)
        if n_d == 0:
            continue
        q0 = pre.sample_haar_su2(rng, (n_d,))
        v_ops, q_ops = pre.sample_t2_ops(rng, "train", (n_d, depth))
        q_cur = q0.copy()
        for t in range(depth):
            q_cur = pre.quat_mul(q_ops[:, t], q_cur)
        groups.append(
            (
                q0.astype(np.float32),
                v_ops.astype(np.float32),
                q_cur.astype(np.float32),
            )
        )
    return groups


def _sample_train_batch_t3(
    rng: np.random.Generator,
    n_mod: int,
    batch_size: int,
    z8_canonical: dict[int, dict[str, list[tuple[int, tuple[int, ...]]]]] | None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Locked T3 batching: 42/43/43 across d in {1, 2, 4} (canonical Z_8 w/ repl)."""
    k_bits = int(round(math.log2(n_mod)))
    if batch_size == 128:
        counts = (42, 43, 43)
    else:
        base = batch_size // 3
        rem = batch_size % 3
        counts = tuple(base + (1 if i < rem else 0) for i in range(3))

    groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    ops_pool = None if n_mod == 8 else np.asarray(pre.t3_op_splits(n_mod)["train"], dtype=np.int64)

    for depth, n_d in zip((1, 2, 4), counts):
        if n_d == 0:
            continue
        if n_mod == 8:
            assert z8_canonical is not None
            pool = z8_canonical[depth]["train"]
            picks = rng.integers(0, len(pool), size=n_d)
            s0 = np.array([pool[int(i)][0] for i in picks], dtype=np.int64)
            words = np.array([pool[int(i)][1] for i in picks], dtype=np.int64)
        else:
            assert ops_pool is not None
            s0 = rng.integers(0, n_mod, size=n_d, dtype=np.int64)
            words = ops_pool[rng.integers(0, ops_pool.size, size=(n_d, depth))]
        y_int = (s0 + np.sum(words, axis=1)) % n_mod
        s0_enc = _encode_zn_int(s0, k_bits, n_mod)
        w_enc = _encode_zn_int(words, k_bits, n_mod)
        y_bits = _bits_from_int(y_int, k_bits)
        groups.append((s0_enc, w_enc, y_bits))
    return groups


def train_ec7_arm(
    arm: str,
    cap: str,
    task: str,
    arch_id: str,
    spec: dict[str, Any],
    *,
    lr: float,
    seed: int,
    steps: int = TRAIN_STEPS_FULL,
    batch_size: int = BATCH_SIZE,
    device: str = "cpu",
    z8_canonical: dict[int, dict[str, list[tuple[int, tuple[int, ...]]]]] | None = None,
) -> tuple[mod.BaseEC7Arm, dict[str, Any]]:
    """Train one locked X5 candidate with AdamW + warmup + cosine decay + NaN guards."""
    res_meta = pre.compute_arm_resources(arm, cap, task, arch_id, spec)
    if not res_meta.within_cap:
        raise ValueError(f"Refusing to train over-cap model: {cap}/{arm}/{task}/{arch_id}")

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        cuda_baseline_bytes: int | None = int(torch.cuda.memory_allocated(dev))
        torch.cuda.reset_peak_memory_stats(dev)
    else:
        cuda_baseline_bytes = None

    model = mod.build_ec7_model(arm, task, spec, seed=seed).to(device)
    if mod.model_param_count(model) != res_meta.param_count:
        raise RuntimeError("Parameter count parity failure against ec7_preflight")
    if mod.model_storage_bytes(model) != res_meta.model_bytes:
        raise RuntimeError("Byte count parity failure against ec7_preflight")

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(lr),
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=WEIGHT_DECAY,
    )
    if steps < TRAIN_STEPS_FULL:
        warmup = min(WARMUP_STEPS_FULL, max(1, steps // 50))
    else:
        warmup = WARMUP_STEPS_FULL
    is_t3 = task.startswith("T3_")
    n_mod = int(task.split("_Z")[1]) if is_t3 else 0
    task_salt = int.from_bytes(hashlib.sha256(task.encode("ascii")).digest()[:4], "little") % 10000

    model.train()
    t0 = perf_counter()
    final_loss: float | None = 0.0
    completed_steps = 0
    nonfinite_train_loss = False
    nonfinite_params = False
    nonfinite_step: int | None = None

    for step in range(1, steps + 1):
        mult = _lr_multiplier(step, steps, warmup)
        for pg in opt.param_groups:
            pg["lr"] = float(lr) * mult

        step_rng = np.random.default_rng(int(seed) * 100003 + step * 997 + task_salt)
        if task == "T1_SO2":
            groups = _sample_train_batch_t1(step_rng, batch_size)
        elif task == "T2_SU2":
            groups = _sample_train_batch_t2(step_rng, batch_size)
        else:
            groups = _sample_train_batch_t3(step_rng, n_mod, batch_size, z8_canonical)

        opt.zero_grad(set_to_none=True)
        total_n = sum(g[0].shape[0] for g in groups)
        step_loss = torch.tensor(0.0, device=dev)
        for s0_np, ops_np, y_np in groups:
            s0_t = torch.from_numpy(s0_np).to(dev)
            ops_t = torch.from_numpy(ops_np).to(dev)
            y_t = torch.from_numpy(y_np).to(dev)
            pred = model(s0_t, ops_t)
            if not torch.isfinite(pred).all():
                nonfinite_train_loss = True
                nonfinite_step = step
                final_loss = None
                break
            if is_t3:
                bce = F.binary_cross_entropy_with_logits(pred, y_t, reduction="none")
                g_loss = bce.sum(-1).mean()
            else:
                g_loss = _chordal_loss(pred, y_t)
            step_loss = step_loss + g_loss * (float(s0_np.shape[0]) / float(total_n))
        if nonfinite_train_loss or not torch.isfinite(step_loss):
            nonfinite_train_loss = True
            nonfinite_step = step
            final_loss = None
            break

        step_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        completed_steps = step
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            nonfinite_params = True
            nonfinite_step = step
            final_loss = None
            break
        final_loss = float(step_loss.item())

    opt_bytes = _optimizer_state_bytes(opt)
    if dev.type == "cuda":
        assert cuda_baseline_bytes is not None
        torch.cuda.synchronize(dev)
        peak_cuda_total = int(torch.cuda.max_memory_allocated(dev))
        peak_cuda_delta = max(0, peak_cuda_total - cuda_baseline_bytes)
        peak_cuda_scratch = max(0, peak_cuda_delta - res_meta.model_bytes - opt_bytes)
    else:
        peak_cuda_total = None
        peak_cuda_delta = None
        peak_cuda_scratch = None

    elapsed = perf_counter() - t0
    model.eval()
    nonfinite_any = bool(nonfinite_train_loss or nonfinite_params)
    return model, {
        "arm": arm,
        "cap": cap,
        "task": task,
        "arch_id": arch_id,
        "lr": float(lr),
        "seed": int(seed),
        "steps": int(steps),
        "completed_steps": int(completed_steps),
        "batch_size": int(batch_size),
        "param_count": res_meta.param_count,
        "model_bytes": res_meta.model_bytes,
        "param_bytes": res_meta.model_bytes,
        "optimizer_state_bytes": opt_bytes,
        "cuda_baseline_bytes": cuda_baseline_bytes,
        "peak_cuda_total_bytes": peak_cuda_total,
        "peak_cuda_delta_bytes": peak_cuda_delta,
        "peak_cuda_scratch_bytes": peak_cuda_scratch,
        "persistent_bits": res_meta.persistent_bits,
        "estimated_step_macs": res_meta.estimated_step_macs,
        "final_train_loss": final_loss,
        "nonfinite_detected": nonfinite_any,
        "nonfinite_train_loss": nonfinite_train_loss,
        "nonfinite_params": nonfinite_params,
        "nonfinite_step": nonfinite_step,
        "elapsed_s": round(elapsed, 4),
        "ms_per_step": round(1000.0 * elapsed / max(completed_steps, 1), 4),
    }


# ---------------------------------------------------------------------------
# Evaluation panels: T1, T2 (SU2 & SO3 separate), V2, drift+trajectory, T3
# ---------------------------------------------------------------------------


def _predict_batched(
    model: mod.BaseEC7Arm,
    s0_np: np.ndarray,
    ops_np: np.ndarray,
    device: str,
    batch_size: int = 2048,
) -> np.ndarray:
    dev = torch.device(device)
    outs: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, s0_np.shape[0], batch_size):
            end = min(start + batch_size, s0_np.shape[0])
            s0_t = torch.from_numpy(s0_np[start:end].astype(np.float32)).to(dev)
            ops_t = torch.from_numpy(ops_np[start:end].astype(np.float32)).to(dev)
            out = model(s0_t, ops_t)
            outs.append(out.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0)


def _predict_trajectory_batched(
    model: mod.BaseEC7Arm,
    s0_np: np.ndarray,
    ops_np: np.ndarray,
    device: str,
    batch_size: int = 2048,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Predict final output AND intermediate step outputs k = 1..d."""
    dev = torch.device(device)
    depth = int(ops_np.shape[1])
    per_step: list[list[np.ndarray]] = [[] for _ in range(depth)]
    model.eval()
    with torch.no_grad():
        for start in range(0, s0_np.shape[0], batch_size):
            end = min(start + batch_size, s0_np.shape[0])
            s0_t = torch.from_numpy(s0_np[start:end].astype(np.float32)).to(dev)
            ops_t = torch.from_numpy(ops_np[start:end].astype(np.float32)).to(dev)
            _, traj = model(s0_t, ops_t, return_trajectory=True)
            for k_idx, step_out in enumerate(traj):
                per_step[k_idx].append(step_out.detach().cpu().numpy().astype(np.float64))
    stacked = [np.concatenate(chunks, axis=0) for chunks in per_step]
    return stacked[-1], stacked


def _score_so2_checked(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[dict[str, Any], bool]:
    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_pred))):
        return {"nonfinite_detected": True}, True
    sc = pre.score_so2(y_true, y_pred)
    vals = [sc["median_deg"], sc["p95_deg"], sc["max_deg"], sc["zero_vec_rate"], sc["bin360_acc"]]
    if not all(math.isfinite(float(v)) for v in vals):
        return {"nonfinite_detected": True}, True
    return sc, False


def _score_su2_so3_checked(q_true: np.ndarray, y_pred: np.ndarray) -> tuple[dict[str, Any], bool]:
    if not (np.all(np.isfinite(q_true)) and np.all(np.isfinite(y_pred))):
        return {"nonfinite_detected": True}, True
    sc = pre.score_su2_so3(q_true, y_pred)
    for man in ("SU2", "SO3"):
        vals = [sc[man]["median_deg"], sc[man]["p95_deg"], sc[man]["max_deg"]]
        if not all(math.isfinite(float(v)) for v in vals):
            return {"nonfinite_detected": True}, True
    return sc, False


def _sample_t1_factor_ops(
    rng: np.random.Generator, factor: str, eval_split: str, n_eval: int, depth: int
) -> np.ndarray:
    if factor == "seen-op":
        return pre.sample_t1_ops(rng, "train", (n_eval, depth))
    if factor == "unseen-all":
        return pre.sample_t1_ops(rng, eval_split, (n_eval, depth))
    if factor == "unseen-one":
        ops = pre.sample_t1_ops(rng, "train", (n_eval, depth))
        pos = rng.integers(0, depth, size=n_eval)
        unseen = pre.sample_t1_ops(rng, eval_split, (n_eval,))
        ops[np.arange(n_eval), pos] = unseen
        return ops
    raise ValueError(f"Unknown factor: {factor}")


def evaluate_t1_model(
    model: mod.BaseEC7Arm,
    seed: int,
    *,
    eval_split: str = "test",
    device: str = "cpu",
    n_eval: int = 2048,
    n_v2_ctrl: int = 512,
    include_v2: bool = True,
) -> dict[str, Any]:
    """Evaluate T1 crossed grid, drift-vs-restart + step trajectory, and complete V2."""
    rng = np.random.default_rng(int(seed) * 197 + (5001 if eval_split == "test" else 6001))
    any_nf = False
    grid: dict[str, dict[str, Any]] = {}
    for factor in ("seen-op", "unseen-all", "unseen-one"):
        grid[factor] = {}
        for depth in EVAL_DEPTHS_CONT:
            x0 = pre.so2_vec(rng.uniform(0.0, 2.0 * math.pi, size=n_eval))
            ops = _sample_t1_factor_ops(rng, factor, eval_split, n_eval, depth)
            y_true = pre.so2_rotate(x0, np.sum(ops, axis=1))
            y_pred = _predict_batched(model, x0, ops[..., None], device)
            sc, nf = _score_so2_checked(y_true, y_pred)
            any_nf = any_nf or nf
            grid[factor][f"d{depth}"] = sc

    # Observable drift-vs-restart AND intermediate step trajectory e_step(k) (k=1..d).
    drift: dict[str, Any] = {}
    for depth in DRIFT_DEPTHS:
        x0 = pre.so2_vec(rng.uniform(0.0, 2.0 * math.pi, size=n_eval))
        ops = pre.sample_t1_ops(rng, eval_split, (n_eval, depth))
        x_prev = pre.so2_rotate(x0, np.sum(ops[:, :-1], axis=1))
        y_true = pre.so2_rotate(x_prev, ops[:, -1])
        y_full, traj = _predict_trajectory_batched(model, x0, ops[..., None], device)
        y_restart = _predict_batched(model, x_prev, ops[:, -1:, None], device)
        sc_full, nf_f = _score_so2_checked(y_true, y_full)
        sc_rest, nf_r = _score_so2_checked(y_true, y_restart)
        any_nf = any_nf or nf_f or nf_r

        step_p95: list[float | None] = []
        step_med: list[float | None] = []
        cum_ops = np.cumsum(ops, axis=1)
        for k_idx in range(depth):
            yk_true = pre.so2_rotate(x0, cum_ops[:, k_idx])
            sc_k, nf_k = _score_so2_checked(yk_true, traj[k_idx])
            any_nf = any_nf or nf_k
            step_p95.append(None if nf_k else sc_k["p95_deg"])
            step_med.append(None if nf_k else sc_k["median_deg"])

        if nf_f or nf_r:
            drift[f"d{depth}"] = {
                "nonfinite_detected": True,
                "step_p95_deg": step_p95,
                "step_median_deg": step_med,
            }
        else:
            drift[f"d{depth}"] = {
                "full_p95_deg": sc_full["p95_deg"],
                "restart_p95_deg": sc_rest["p95_deg"],
                "drift_ratio": round(sc_full["p95_deg"] / max(sc_rest["p95_deg"], 1e-6), 4),
                "step_p95_deg": step_p95,
                "step_median_deg": step_med,
            }

    v2_out: dict[str, dict[int, dict[str, Any]]] = {}
    if include_v2:
        subsets = {
            "main": n_eval,
            "seen_to_unseen": n_v2_ctrl,
            "identity": n_v2_ctrl,
            "inverse": n_v2_ctrl,
            "wrap_around": n_v2_ctrl,
        }
        for sname, cnt in subsets.items():
            if sname == "main":
                g = pre.sample_t1_ops(rng, eval_split, (cnt,))
                h = pre.sample_t1_ops(rng, eval_split, (cnt,))
            elif sname == "seen_to_unseen":
                gs: list[np.ndarray] = []
                hs: list[np.ndarray] = []
                have = 0
                while have < cnt:
                    gc = pre.sample_t1_ops(rng, "train", (cnt * 2,))
                    hgc = pre.sample_t1_ops(rng, eval_split, (cnt * 2,))
                    hc = np.mod(hgc - gc, 1.0)
                    keep = pre.classify_t1_op(hc) == 0
                    gs.append(gc[keep])
                    hs.append(hc[keep])
                    have += int(np.sum(keep))
                g = np.concatenate(gs)[:cnt]
                h = np.concatenate(hs)[:cnt]
            elif sname == "identity":
                g = pre.sample_t1_ops(rng, eval_split, (cnt,))
                h = np.zeros(cnt, dtype=np.float64)
            elif sname == "inverse":
                g = pre.sample_t1_ops(rng, eval_split, (cnt,))
                h = np.mod(-g, 1.0)
            else:
                gs, hs = [], []
                have = 0
                while have < cnt:
                    gc = pre.sample_t1_ops(rng, eval_split, (cnt * 3,))
                    hc = pre.sample_t1_ops(rng, eval_split, (cnt * 3,))
                    keep = (gc + hc) >= 1.0
                    gs.append(gc[keep])
                    hs.append(hc[keep])
                    have += int(np.sum(keep))
                g = np.concatenate(gs)[:cnt]
                h = np.concatenate(hs)[:cnt]

            hg = np.mod(g + h, 1.0)  # offline composition ONLY
            x0 = pre.so2_vec(rng.uniform(0.0, 2.0 * math.pi, size=cnt))
            suf_all = pre.sample_t1_ops(rng, eval_split, (cnt, 16))
            v2_out[sname] = {}
            for k in pre.V2_SUFFIX_DEPTHS:
                suf = suf_all[:, :k]
                ops_seq = np.concatenate([g[:, None], h[:, None], suf], axis=1)
                ops_comp = np.concatenate([hg[:, None], suf], axis=1)
                y_true = pre.so2_rotate(x0, np.sum(ops_seq, axis=1))
                y_seq = _predict_batched(model, x0, ops_seq[..., None], device)
                y_comp = _predict_batched(model, x0, ops_comp[..., None], device)
                sc_seq, nf1 = _score_so2_checked(y_true, y_seq)
                sc_comp, nf2 = _score_so2_checked(y_true, y_comp)
                sc_con, nf3 = _score_so2_checked(y_seq, y_comp)
                if nf1 or nf2 or nf3:
                    any_nf = True
                    v2_out[sname][k] = {"nonfinite_detected": True}
                else:
                    v2_out[sname][k] = {
                        "p95_truth_seq": sc_seq["p95_deg"],
                        "p95_truth_comp": sc_comp["p95_deg"],
                        "p95_law_consist": sc_con["p95_deg"],
                        "zero_vec_seq": sc_seq["zero_vec_rate"],
                        "zero_vec_comp": sc_comp["zero_vec_rate"],
                    }

    return {
        "seed": int(seed),
        "eval_split": eval_split,
        "n_eval": int(n_eval),
        "n_v2_ctrl": int(n_v2_ctrl),
        "nonfinite_detected": any_nf,
        "grid": grid,
        "drift_vs_restart": drift,
        "v2": v2_out,
    }


def _sample_t2_factor_ops(
    rng: np.random.Generator, factor: str, eval_split: str, n_eval: int, depth: int
) -> tuple[np.ndarray, np.ndarray]:
    if factor == "seen-op":
        return pre.sample_t2_ops(rng, "train", (n_eval, depth))
    if factor == "unseen-all":
        return pre.sample_t2_ops(rng, eval_split, (n_eval, depth))
    if factor == "unseen-one":
        v_ops, q_ops = pre.sample_t2_ops(rng, "train", (n_eval, depth))
        pos = rng.integers(0, depth, size=n_eval)
        v_u, q_u = pre.sample_t2_ops(rng, eval_split, (n_eval,))
        v_ops[np.arange(n_eval), pos] = v_u
        q_ops[np.arange(n_eval), pos] = q_u
        return v_ops, q_ops
    raise ValueError(f"Unknown factor: {factor}")


def evaluate_t2_model(
    model: mod.BaseEC7Arm,
    seed: int,
    *,
    eval_split: str = "test",
    device: str = "cpu",
    n_eval: int = 2048,
    n_v2_ctrl: int = 512,
    include_v2: bool = True,
) -> dict[str, Any]:
    """Evaluate T2 SU(2) and SO(3) separately + drift/trajectory + split-isolated V2 (#6397)."""
    rng = np.random.default_rng(int(seed) * 211 + (7001 if eval_split == "test" else 8001))
    any_nf = False
    grid: dict[str, dict[str, Any]] = {}
    for factor in ("seen-op", "unseen-all", "unseen-one"):
        grid[factor] = {}
        for depth in EVAL_DEPTHS_CONT:
            q0 = pre.sample_haar_su2(rng, (n_eval,))
            v_ops, q_ops = _sample_t2_factor_ops(rng, factor, eval_split, n_eval, depth)
            q_true = q0.copy()
            for t in range(depth):
                q_true = pre.quat_mul(q_ops[:, t], q_true)
            y_pred = _predict_batched(model, q0, v_ops, device)
            sc, nf = _score_su2_so3_checked(q_true, y_pred)
            any_nf = any_nf or nf
            grid[factor][f"d{depth}"] = sc

    drift: dict[str, Any] = {}
    for depth in DRIFT_DEPTHS:
        q0 = pre.sample_haar_su2(rng, (n_eval,))
        v_ops, q_ops = pre.sample_t2_ops(rng, eval_split, (n_eval, depth))
        q_steps: list[np.ndarray] = []
        q_cur = q0.copy()
        for t in range(depth):
            q_cur = pre.quat_mul(q_ops[:, t], q_cur)
            q_steps.append(q_cur)
        q_prev = q_steps[-2]
        q_true = q_steps[-1]
        y_full, traj = _predict_trajectory_batched(model, q0, v_ops, device)
        y_rest = _predict_batched(model, q_prev, v_ops[:, -1:, :], device)
        sc_f, nf_f = _score_su2_so3_checked(q_true, y_full)
        sc_r, nf_r = _score_su2_so3_checked(q_true, y_rest)
        any_nf = any_nf or nf_f or nf_r

        su2_step_p95: list[float | None] = []
        so3_step_p95: list[float | None] = []
        for k_idx in range(depth):
            sc_k, nf_k = _score_su2_so3_checked(q_steps[k_idx], traj[k_idx])
            any_nf = any_nf or nf_k
            su2_step_p95.append(None if nf_k else sc_k["SU2"]["p95_deg"])
            so3_step_p95.append(None if nf_k else sc_k["SO3"]["p95_deg"])

        if nf_f or nf_r:
            drift[f"d{depth}"] = {
                "nonfinite_detected": True,
                "SU2_step_p95_deg": su2_step_p95,
                "SO3_step_p95_deg": so3_step_p95,
            }
        else:
            drift[f"d{depth}"] = {
                "SU2_full_p95_deg": sc_f["SU2"]["p95_deg"],
                "SU2_restart_p95_deg": sc_r["SU2"]["p95_deg"],
                "SO3_full_p95_deg": sc_f["SO3"]["p95_deg"],
                "SO3_restart_p95_deg": sc_r["SO3"]["p95_deg"],
                "SU2_step_p95_deg": su2_step_p95,
                "SO3_step_p95_deg": so3_step_p95,
            }

    v2_su2: dict[str, dict[int, dict[str, Any]]] = {}
    v2_so3: dict[str, dict[int, dict[str, Any]]] = {}
    if include_v2:
        subsets = {
            "main": n_eval,
            "identity": n_v2_ctrl,
            "inverse": n_v2_ctrl,
            "neg_inverse": n_v2_ctrl,
            "order_sensitive": n_v2_ctrl,
            "same_axis": n_v2_ctrl,
        }
        for sname, cnt in subsets.items():
            if sname == "main":
                _, g = pre.sample_t2_ops(rng, eval_split, (cnt,))
                _, h = pre.sample_t2_ops(rng, eval_split, (cnt,))
            elif sname == "identity":
                _, g = pre.sample_t2_ops(rng, eval_split, (cnt,))
                h = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (cnt, 1))
            elif sname == "inverse":
                _, g = pre.sample_t2_ops(rng, eval_split, (cnt,))
                h = pre.quat_inv(g)
            elif sname == "neg_inverse":
                _, g = pre.sample_t2_ops(rng, eval_split, (cnt,))
                h = -pre.quat_inv(g)
            elif sname == "order_sensitive":
                g, h, _ = pre.sample_t2_noncomm_pairs(
                    rng, n_pairs=cnt, min_so3_deg=45.0, split=eval_split
                )
            else:
                g, h = pre.sample_t2_same_axis_pairs(rng, n_pairs=cnt, split=eval_split)

            v_g = pre.log_su2(g)
            v_h = pre.log_su2(h)
            hg = pre.quat_mul(h, g)
            v_hg = pre.log_su2(hg)  # offline composition ONLY
            q0 = pre.sample_haar_su2(rng, (cnt,))
            v_suf_all, q_suf_all = pre.sample_t2_ops(rng, eval_split, (cnt, 16))

            v2_su2[sname] = {}
            v2_so3[sname] = {}
            for k in pre.V2_SUFFIX_DEPTHS:
                v_suf = v_suf_all[:, :k, :]
                v_seq = np.concatenate([v_g[:, None, :], v_h[:, None, :], v_suf], axis=1)
                v_comp = np.concatenate([v_hg[:, None, :], v_suf], axis=1)
                q_true = pre.quat_mul(hg, q0)
                for t in range(k):
                    q_true = pre.quat_mul(q_suf_all[:, t], q_true)
                y_seq = _predict_batched(model, q0, v_seq, device)
                y_comp = _predict_batched(model, q0, v_comp, device)
                sc_seq, nf1 = _score_su2_so3_checked(q_true, y_seq)
                sc_comp, nf2 = _score_su2_so3_checked(q_true, y_comp)
                sc_con, nf3 = _score_su2_so3_checked(y_seq, y_comp)
                if nf1 or nf2 or nf3:
                    any_nf = True
                    v2_su2[sname][k] = {"nonfinite_detected": True}
                    v2_so3[sname][k] = {"nonfinite_detected": True}
                else:
                    for man, target_d in (("SU2", v2_su2), ("SO3", v2_so3)):
                        target_d[sname][k] = {
                            "p95_truth_seq": sc_seq[man]["p95_deg"],
                            "p95_truth_comp": sc_comp[man]["p95_deg"],
                            "p95_law_consist": sc_con[man]["p95_deg"],
                            "zero_vec_seq": sc_seq[man]["zero_vec_rate"],
                            "zero_vec_comp": sc_comp[man]["zero_vec_rate"],
                        }

    return {
        "seed": int(seed),
        "eval_split": eval_split,
        "n_eval": int(n_eval),
        "n_v2_ctrl": int(n_v2_ctrl),
        "nonfinite_detected": any_nf,
        "grid": grid,
        "drift_vs_restart": drift,
        "v2_SU2": v2_su2,
        "v2_SO3": v2_so3,
    }


def _require_strict_int(val: Any, label: str) -> int:
    """Require a strict integer (reject bool, float, str, None; #6407)."""
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{label}: expected strict int, got {type(val).__name__} ({val!r})")
    return int(val)


def _require_finite_range(val: Any, lo: float, hi: float, label: str) -> float:
    """Require a finite non-bool float inside [lo, hi]."""
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{label}: expected finite number, got {type(val).__name__} ({val!r})")
    fv = float(val)
    if not math.isfinite(fv) or fv < lo or fv > hi:
        raise ValueError(f"{label}: value {fv} outside finite range [{lo}, {hi}]")
    return fv


def _validate_cont_val_v2_map(v2_map: Any, task_key: str, label: str) -> float:
    """Require complete task-specific V2 subsets x suffixes x metrics in valid ranges (#6407)."""
    if not isinstance(v2_map, dict):
        raise ValueError(f"{label}: V2 map must be a non-empty dict")
    req_subsets = set(pre.V2_REQUIRED_SUBSETS[task_key])
    if set(v2_map.keys()) != req_subsets:
        missing = sorted(req_subsets - set(v2_map.keys()))
        extra = sorted(set(v2_map.keys()) - req_subsets)
        raise ValueError(
            f"{label}: incomplete V2 subsets for {task_key} (missing={missing}, extra={extra})"
        )
    req_suffixes = set(pre.V2_SUFFIX_DEPTHS)
    worst = -1.0
    for subset in sorted(req_subsets):
        smap = v2_map[subset]
        if not isinstance(smap, dict) or set(smap.keys()) != req_suffixes:
            raise ValueError(f"{label}.{subset}: V2 suffix keys must match {sorted(req_suffixes)}")
        for k in pre.V2_SUFFIX_DEPTHS:
            km = smap[k]
            if not isinstance(km, dict):
                raise ValueError(f"{label}.{subset}.k{k}: V2 cell must be a dict")
            if bool(km.get("nonfinite_detected", False)):
                raise ValueError(f"{label}.{subset}.k{k}: unexpected nonfinite_detected in V2 cell")
            for mkey in pre.V2_REQUIRED_METRICS:
                if mkey not in km:
                    raise ValueError(f"{label}.{subset}.k{k}: missing V2 metric {mkey!r}")
            p_seq = _require_finite_range(
                km["p95_truth_seq"], 0.0, 180.0, f"{label}.{subset}.k{k}.p95_truth_seq"
            )
            p_comp = _require_finite_range(
                km["p95_truth_comp"], 0.0, 180.0, f"{label}.{subset}.k{k}.p95_truth_comp"
            )
            p_con = _require_finite_range(
                km["p95_law_consist"], 0.0, 180.0, f"{label}.{subset}.k{k}.p95_law_consist"
            )
            _require_finite_range(
                km["zero_vec_seq"], 0.0, 1.0, f"{label}.{subset}.k{k}.zero_vec_seq"
            )
            _require_finite_range(
                km["zero_vec_comp"], 0.0, 1.0, f"{label}.{subset}.k{k}.zero_vec_comp"
            )
            worst = max(worst, p_seq, p_comp, p_con)
    if worst < 0.0:
        raise ValueError(f"{label}: empty V2 metrics")
    return worst


def evaluate_t3_model(
    model: mod.BaseEC7Arm,
    n_mod: int,
    bits: int,
    seed: int,
    *,
    depth: int = 64,
    eval_split: str = "test",
    device: str = "cpu",
    n_eval: int = 2048,
    z8_canonical: dict[int, dict[str, list[tuple[int, tuple[int, ...]]]]] | None = None,
    cap: str | None = None,
    arm: str | None = None,
    arch_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate T3 at exact balanced `depth` with NaN, pigeonhole & structural bounds (#6407)."""
    k_bits = int(round(math.log2(n_mod)))
    salt = 9001 if eval_split == "test" else 9501
    rng = np.random.default_rng(int(seed) * 223 + n_mod * 17 + depth * 31 + salt)

    if n_mod == 8:
        assert z8_canonical is not None
        trajs = z8_canonical[depth][eval_split]
        if n_eval < len(trajs):
            if n_eval % 8 != 0:
                raise ValueError("n_eval must be divisible by 8")
            by_r: dict[int, list[tuple[int, tuple[int, ...]]]] = {r: [] for r in range(8)}
            for item in trajs:
                r = (item[0] + sum(item[1])) % 8
                if len(by_r[r]) < n_eval // 8:
                    by_r[r].append(item)
            trajs = [it for r in range(8) for it in by_r[r]]
        elif n_eval > len(trajs):
            raise ValueError(f"Requested n_eval={n_eval} exceeds canonical Z_8 pool {len(trajs)}")
        s0 = np.array([t[0] for t in trajs], dtype=np.int64)
        words = np.array([t[1] for t in trajs], dtype=np.int64)
        y_true = (s0 + np.sum(words, axis=1)) % 8
    else:
        if eval_split == "test":
            s0, words, y_true = pre.sample_t3_balanced_test(
                rng, n_mod, depth=depth, n_test=n_eval
            )
        else:
            if n_eval % n_mod != 0:
                raise ValueError(f"val n_eval={n_eval} must be divisible by n={n_mod}")
            ops_pool = np.asarray(pre.t3_op_splits(n_mod)["val"], dtype=np.int64)
            words = ops_pool[rng.integers(0, ops_pool.size, size=(n_eval, depth))]
            targets = np.repeat(np.arange(n_mod, dtype=np.int64), n_eval // n_mod)
            rng.shuffle(targets)
            wsum = np.sum(words, axis=1) % n_mod
            s0 = (targets - wsum) % n_mod
            y_true = (s0 + wsum) % n_mod

    if not pre.verify_balanced_residues(y_true, n_mod):
        raise RuntimeError(f"T3 evaluation residues not balanced for Z_{n_mod} d={depth}")

    n_ev = int(y_true.size)
    max_struct = (
        pre.t3_structural_max_correct(n_mod, cap, arm, bits, n_test=n_ev, arch_id=arch_id)
        if (cap is not None and arm is not None)
        else n_ev
    )

    s0_enc = _encode_zn_int(s0, k_bits, n_mod)
    w_enc = _encode_zn_int(words, k_bits, n_mod)
    logits = _predict_batched(model, s0_enc, w_enc, device)
    if not np.all(np.isfinite(logits)):
        return {
            "seed": int(seed),
            "eval_split": eval_split,
            "depth": int(depth),
            "n_eval": n_ev,
            "exact_correct": None,
            "exact_acc": None,
            "bce_loss": None,
            "structural_max_correct": max_struct,
            "structural_bound_violation": False,
            "bypass_detected": False,
            "nonfinite_detected": True,
            "nonfinite_logit_count": int(np.sum(~np.isfinite(logits))),
        }

    y_bits = torch.from_numpy(_bits_from_int(y_true, k_bits).astype(np.float64))
    bce = float(
        F.binary_cross_entropy_with_logits(
            torch.from_numpy(logits), y_bits, reduction="none"
        )
        .sum(-1)
        .mean()
        .item()
    )
    if not math.isfinite(bce):
        return {
            "seed": int(seed),
            "eval_split": eval_split,
            "depth": int(depth),
            "n_eval": n_ev,
            "exact_correct": None,
            "exact_acc": None,
            "bce_loss": None,
            "structural_max_correct": max_struct,
            "structural_bound_violation": False,
            "bypass_detected": False,
            "nonfinite_detected": True,
            "nonfinite_logit_count": 0,
        }

    y_pred = _int_from_bit_logits(logits)
    exact_correct = int(np.sum(y_pred == y_true))
    pigeon_bad = pre.v3_bypass_detected(n_mod, bits, exact_correct, n_test=n_ev)
    struct_bad = exact_correct > max_struct
    return {
        "seed": int(seed),
        "eval_split": eval_split,
        "depth": int(depth),
        "n_eval": n_ev,
        "exact_correct": exact_correct,
        "exact_acc": float(exact_correct) / float(n_ev),
        "bce_loss": bce,
        "structural_max_correct": max_struct,
        "structural_bound_violation": struct_bad,
        "bypass_detected": bool(pigeon_bad or struct_bad),
        "nonfinite_detected": False,
        "nonfinite_logit_count": 0,
    }


def evaluate_t3_all_depths(
    model: mod.BaseEC7Arm,
    n_mod: int,
    bits: int,
    seed: int,
    *,
    eval_split: str = "test",
    device: str = "cpu",
    n_eval: int = 2048,
    z8_canonical: dict[int, dict[str, list[tuple[int, tuple[int, ...]]]]] | None = None,
    cap: str | None = None,
    arm: str | None = None,
    arch_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate T3 on ALL balanced depths d in {4, 16, 64} with structural bounds (#6407)."""
    by_d: dict[str, dict[str, Any]] = {}
    any_bypass = False
    any_struct_bad = False
    any_nf = False
    for d in T3_TEST_DEPTHS:
        ev = evaluate_t3_model(
            model,
            n_mod,
            bits,
            seed,
            depth=d,
            eval_split=eval_split,
            device=device,
            n_eval=n_eval,
            z8_canonical=z8_canonical,
            cap=cap,
            arm=arm,
            arch_id=arch_id,
        )
        by_d[f"d{d}"] = ev
        any_bypass = any_bypass or bool(ev["bypass_detected"])
        any_struct_bad = any_struct_bad or bool(ev["structural_bound_violation"])
        any_nf = any_nf or bool(ev["nonfinite_detected"])
    return {
        "seed": int(seed),
        "eval_split": eval_split,
        "n_eval": int(n_eval),
        "depths": by_d,
        "d64_exact_correct": by_d["d64"]["exact_correct"],
        "any_bypass_detected": any_bypass,
        "any_structural_bound_violation": any_struct_bad,
        "any_nonfinite_detected": any_nf,
    }


# ---------------------------------------------------------------------------
# Locked validation ranking & tie-breaks (VAL_SEEDS = 891791, 891792 ONLY)
# ---------------------------------------------------------------------------


def select_best_cont_config(
    candidates: list[dict[str, Any]], *, require_v2: bool = False
) -> dict[str, Any]:
    """Rank continuous candidates per locked rule; reject all-zero-vec/non-finite grids (#6400)."""
    if not candidates:
        raise ValueError("Empty continuous validation candidate list")
    eligible: list[dict[str, Any]] = []
    for c in candidates:
        if c.get("nonfinite_detected", False):
            continue
        p95 = c.get("val_mean_p95_d16_d64")
        med = c.get("val_median_d64")
        zv = c.get("max_zero_vec_rate")
        if p95 is None or med is None or zv is None:
            continue
        p95_f = _require_finite_range(p95, 0.0, 180.0, "val_mean_p95_d16_d64")
        _require_finite_range(med, 0.0, 180.0, "val_median_d64")
        zv_f = _require_finite_range(zv, 0.0, 1.0, "max_zero_vec_rate")
        if require_v2:
            _require_finite_range(c.get("val_worst_v2_p95"), 0.0, 180.0, "val_worst_v2_p95")
        if zv_f != 0.0:
            continue
        _ = p95_f
        eligible.append(c)
    if not eligible:
        raise ValueError(
            "All continuous validation candidates ineligible (zero_vec_rate > 0 or non-finite)"
        )

    def _key(c: dict[str, Any]) -> tuple[Any, ...]:
        return (
            float(c["val_mean_p95_d16_d64"]),
            float(c["val_median_d64"]),
            _require_strict_int(c["model_bytes"], "model_bytes"),
            str(c["arch_id"]),
            float(c["lr"]),
        )

    return min(eligible, key=_key)


def select_best_t3_config(
    candidates: list[dict[str, Any]],
    *,
    n_mod: int | None = None,
    cap: str | None = None,
    arm: str | None = None,
    bits: int | None = None,
) -> dict[str, Any]:
    """Rank 6 T3 configs on strict int counts, unrounded BCE, and bypass/struct bounds (#6407)."""
    if not candidates:
        raise ValueError("Empty T3 validation candidate list")
    eligible: list[dict[str, Any]] = []
    for idx, c in enumerate(candidates):
        clab = f"t3_val_cand[{idx}]({c.get('arch_id')})"
        if bool(c.get("bypass_detected", False)) or bool(
            c.get("structural_bound_violation", False)
        ):
            raise ValueError(f"INVALID_BYPASS_DETECTED in {clab}: flagged bypass/structural bound")
        for ev in c.get("val_seed_evals", []):
            if bool(ev.get("bypass_detected", False)) or bool(
                ev.get("structural_bound_violation", False)
            ):
                raise ValueError(f"INVALID_BYPASS_DETECTED in {clab}: raw val_seed_evals bypass")

        if "val_seed_ids" in c:
            sids = [_require_strict_int(s, f"{clab}.val_seed_ids") for s in c["val_seed_ids"]]
            if sids != list(pre.VAL_SEEDS):
                raise ValueError(f"{clab}: val_seed_ids {sids} != {list(pre.VAL_SEEDS)}")

        if c.get("nonfinite_detected", False):
            # Still bound-check any finite seed count on a mixed-failure candidate (#6413)!
            cnts_mix = c.get("val_exact_correct_per_seed")
            nevals_mix = c.get("val_n_eval_per_seed")
            if isinstance(cnts_mix, list) and isinstance(nevals_mix, list):
                if len(cnts_mix) != len(nevals_mix):
                    raise ValueError(f"{clab}: mismatched mixed-failure count/n_eval lengths")
                for s_idx, (raw_ct, raw_ne) in enumerate(zip(cnts_mix, nevals_mix)):
                    if raw_ct is None:
                        continue
                    ct = _require_strict_int(raw_ct, f"{clab}.exact_correct[{s_idx}]")
                    ne = _require_strict_int(raw_ne, f"{clab}.n_eval[{s_idx}]")
                    if ne <= 0 or ct < 0 or ct > ne:
                        raise ValueError(f"{clab}: impossible mixed count {ct}/{ne}")
                    if n_mod is not None and bits is not None:
                        if pre.v3_bypass_detected(n_mod, bits, ct, n_test=ne):
                            raise ValueError(
                                f"INVALID_BYPASS_DETECTED in {clab}: mixed seed {ct}/{ne} "
                                f"exceeds pigeonhole for Z_{n_mod} b={bits}"
                            )
                    if (
                        n_mod is not None
                        and cap is not None
                        and arm is not None
                        and bits is not None
                    ):
                        max_st = pre.t3_structural_max_correct(
                            n_mod, cap, arm, bits, n_test=ne, arch_id=c.get("arch_id")
                        )
                        if ct > max_st:
                            raise ValueError(
                                f"INVALID_BYPASS_DETECTED in {clab}: mixed seed {ct}/{ne} "
                                f"exceeds structural ceiling {max_st}"
                            )
            continue

        bce_raw = c.get("val_mean_bce_loss")
        if (
            bce_raw is None
            or isinstance(bce_raw, bool)
            or not isinstance(bce_raw, (int, float, np.integer, np.floating))
            or not math.isfinite(float(bce_raw))
            or float(bce_raw) < 0.0
        ):
            raise ValueError(f"{clab}: invalid val_mean_bce_loss={bce_raw!r}")

        cnts_raw = c.get("val_exact_correct_per_seed")
        nevals_raw = c.get("val_n_eval_per_seed")
        if not isinstance(cnts_raw, list) or not isinstance(nevals_raw, list):
            raise ValueError(
                f"{clab}: val_exact_correct_per_seed and val_n_eval_per_seed lists required"
            )
        if len(cnts_raw) != len(pre.VAL_SEEDS) or len(nevals_raw) != len(pre.VAL_SEEDS):
            raise ValueError(f"{clab}: expected {len(pre.VAL_SEEDS)} validation seed entries")

        cnts: list[int] = []
        nevals: list[int] = []
        for s_idx, (raw_ct, raw_ne) in enumerate(zip(cnts_raw, nevals_raw)):
            ct = _require_strict_int(raw_ct, f"{clab}.exact_correct[{s_idx}]")
            ne = _require_strict_int(raw_ne, f"{clab}.n_eval[{s_idx}]")
            if ne <= 0:
                raise ValueError(f"{clab}: non-positive n_eval={ne}")
            if n_mod is not None and ne % n_mod != 0:
                raise ValueError(f"{clab}: n_eval={ne} not divisible by n_mod={n_mod}")
            if ct < 0 or ct > ne:
                raise ValueError(f"{clab}: impossible exact_correct={ct} outside [0, {ne}]")
            if n_mod is not None and bits is not None:
                if pre.v3_bypass_detected(n_mod, bits, ct, n_test=ne):
                    raise ValueError(
                        f"INVALID_BYPASS_DETECTED in {clab}: {ct}/{ne} exceeds pigeonhole "
                        f"for Z_{n_mod} b={bits}"
                    )
            if n_mod is not None and cap is not None and arm is not None and bits is not None:
                max_st = pre.t3_structural_max_correct(
                    n_mod, cap, arm, bits, n_test=ne, arch_id=c.get("arch_id")
                )
                if ct > max_st:
                    raise ValueError(
                        f"INVALID_BYPASS_DETECTED in {clab}: {ct}/{ne} exceeds structural "
                        f"ceiling {max_st} for {cap}/{arm}/Z_{n_mod}/b={bits}"
                    )
            cnts.append(ct)
            nevals.append(ne)
        eligible.append(c)

    if not eligible:
        raise ValueError("All T3 validation candidates diverged (non-finite outputs or losses)")

    def _key(c: dict[str, Any]) -> tuple[Any, ...]:
        cnts = c["val_exact_correct_per_seed"]
        nevals = c["val_n_eval_per_seed"]
        both_99 = all(ct * 100 >= 99 * ne for ct, ne in zip(cnts, nevals))
        exact_frac = Fraction(sum(cnts), sum(nevals))
        return (
            0 if both_99 else 1,
            -exact_frac,
            float(c["val_mean_bce_loss"]),
            _require_strict_int(c["model_bytes"], "model_bytes"),
            str(c["arch_id"]),
            float(c["lr"]),
        )

    return min(eligible, key=_key)


def select_primary_l_arm(l_val_summaries: dict[str, dict[str, Any]]) -> str:
    """Pre-select ONE primary L* arm on validation seeds before deciding seeds."""
    eligible: list[str] = []
    for arm in L_ARMS:
        s = l_val_summaries.get(arm)
        if not s or s.get("nonfinite_detected", False):
            continue
        _require_finite_range(s.get("val_worst_v2_p95"), 0.0, 180.0, f"L_val[{arm}].worst_v2")
        eligible.append(arm)
    if not eligible:
        raise ValueError("No finite eligible L arm available for V2 primary selection")

    def _key(arm: str) -> tuple[Any, ...]:
        s = l_val_summaries[arm]
        return (float(s["val_worst_v2_p95"]), _require_strict_int(s["model_bytes"], "bytes"), arm)

    return min(eligible, key=_key)


# ---------------------------------------------------------------------------
# Persistent-state STE audit helper (#6398)
# ---------------------------------------------------------------------------


def audit_persistent_state_quantizers() -> dict[str, Any]:
    """Verify bit-exact cardinality, within-bin equality, and U reachability (#6398)."""
    # 1. R-q S^1: 16,384 evenly spaced fp32 unit-circle inputs -> exact <= 2^b distinct rows!
    angles = torch.linspace(0.0, 2.0 * math.pi, steps=16385, dtype=torch.float32)[:-1]
    u_circle = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
    rq_s1_counts: dict[str, dict[str, Any]] = {}
    rq_s1_ok = True
    for b in (2, 3, 4, 6, 8, 9):
        _, archs = pre.t3_v3_arch_specs("C_small", "R-q", b)
        m = mod.build_ec7_model("R-q", "T3_Z512", archs[0], seed=891701)
        q_st = m._restrict_state(u_circle)
        uniq = torch.unique(q_st, dim=0)
        n_uniq = int(uniq.shape[0])
        # Verify exact bit-for-bit equality within bin 0 and multi-step cardinality <= 2^b.
        torch.manual_seed(891701 + b)
        op_var = torch.randn((256, 10), dtype=torch.float32)
        st_multi = q_st[::64]
        for _ in range(4):
            st_multi = m.step_state(st_multi, op_var)
        n_multi = int(torch.unique(st_multi, dim=0).shape[0])
        ok_b = (n_uniq == (1 << b)) and (1 <= n_multi <= (1 << b))
        rq_s1_ok = rq_s1_ok and ok_b
        rq_s1_counts[str(b)] = {
            "distinct_single_step": n_uniq,
            "distinct_after_4_steps": n_multi,
            "limit": 1 << b,
            "ok": ok_b,
        }

    # 2. R-q S^3 Hopf: 4,096 random fp32 unit quaternions at b=12 -> <= 4096 distinct states.
    torch.manual_seed(891701)
    q_s3 = torch.randn((4096, 4), dtype=torch.float32)
    q_s3 = q_s3 / q_s3.norm(dim=-1, keepdim=True)
    m_rq_s3 = mod.build_ec7_model(
        "R-q", "T2_SU2", pre.locked_t1_t2_arch_specs()["C_small"]["R-q"][0], seed=891701
    )
    q_s3_out = m_rq_s3._restrict_state(q_s3)
    rq_s3_uniq = int(torch.unique(q_s3_out, dim=0).shape[0])
    rq_s3_ok = rq_s3_uniq <= (1 << 12)

    # 3. U T3 reachability across EVERY layout (d, q_bits): verify all 2^q levels reachable
    #    after GRUCell step_state (especially Z_512 b=9: d=3, q=3 -> 8 levels/dim -> 512 states).
    u_reach: dict[str, dict[str, Any]] = {}
    u_reach_ok = True
    for b, (d, qb) in pre.U_V3_QUANT_LAYOUT.items():
        _, archs = pre.t3_v3_arch_specs("C_mid", "U", b)
        m_u = mod.build_ec7_model("U", "T3_Z512", archs[0], seed=891701)
        # Sweep candidate pre-activations in [-12, 12] via synthetic large GRU drive so every
        # reachable GRUCell output in (-1, 1) is probed after step_state.
        with torch.no_grad():
            m_u.gru.weight_ih.zero_()
            m_u.gru.weight_hh.zero_()
            m_u.gru.bias_ih.zero_()
            m_u.gru.bias_hh.zero_()
            # Set update gate z ~ 0 (bias_z = -15) and reset gate r ~ 0 so h_t = tanh(w_n * u).
            m_u.gru.bias_ih[d : 2 * d].fill_(-15.0)
            m_u.gru.weight_ih[2 * d : 3 * d, 0].fill_(1.0)
            u_probe = torch.zeros((4096, m_u.gru.input_size), dtype=torch.float32)
            u_probe[:, 0] = torch.linspace(-10.0, 10.0, steps=4096)
            h_prev = torch.zeros((4096, d), dtype=torch.float32)
            h_next = m_u._quantize_bounded_state(m_u.gru(u_probe, h_prev))
            uniq_c0 = torch.unique(h_next[:, 0])
            n_levels = int(uniq_c0.shape[0])
            min_v = float(uniq_c0.min().item())
            max_v = float(uniq_c0.max().item())
            expected_lvls = 1 << qb
            if qb <= 4:
                ok_u = (n_levels == expected_lvls) and (abs(min_v + 1.0) < 1e-6) and (
                    abs(max_v - 1.0) < 1e-6
                )
            else:
                ok_u = (
                    (n_levels <= expected_lvls)
                    and (n_levels >= min(256, expected_lvls))
                    and (abs(min_v + 1.0) < 1e-6)
                    and (abs(max_v - 1.0) < 1e-6)
                )
            u_reach_ok = u_reach_ok and ok_u
            u_reach[str(b)] = {
                "d": d,
                "q_bits": qb,
                "reached_levels_per_dim": n_levels,
                "expected_levels_per_dim": expected_lvls,
                "min_val": round(min_v, 6),
                "max_val": round(max_v, 6),
                "ok": ok_u,
            }

    resolution_notes = {
        f"S1_b{b}": mod.rq_resolution_info("T3_Z512", b) for b in (2, 3, 6, 9, 16, 32, 64)
    }
    resolution_notes["S3_b48"] = mod.rq_resolution_info("T2_SU2", 48)
    return {
        "all_ok": bool(rq_s1_ok and rq_s3_ok and u_reach_ok),
        "rq_s1_cardinality": rq_s1_counts,
        "rq_s3_b12_distinct": rq_s3_uniq,
        "u_step_reachability": u_reach,
        "rq_resolution_notes": resolution_notes,
    }


# ---------------------------------------------------------------------------
# Subcommands: calibrate-cpu, project, run-cont, run-t3, verify
# ---------------------------------------------------------------------------


def cmd_calibrate_cpu(seed: int = 891701) -> dict[str, Any]:
    """CPU exact calibration: preflight + 1,008 parity + STE audit + smoke + JSON."""
    t0 = perf_counter()
    pf = pre.run_preflight(seed=seed)
    parity = mod.verify_all_1008_model_parity()
    ste_audit = audit_persistent_state_quantizers()
    z8 = pre.get_canonical_z8_splits()

    t1_specs = pre.locked_t1_t2_arch_specs()["C_mid"]
    smoke_t1: dict[str, Any] = {}
    smoke_t2: dict[str, Any] = {}
    for arm in T1_T2_ARMS:
        arch = t1_specs[arm][0]
        m1, meta1 = train_ec7_arm(
            arm,
            "C_mid",
            "T1_SO2",
            arch["arch_id"],
            arch,
            lr=3e-3,
            seed=seed,
            steps=8,
            batch_size=32,
        )
        ev1 = evaluate_t1_model(m1, seed, eval_split="val", device="cpu", n_eval=32, n_v2_ctrl=16)
        smoke_t1[arm] = {
            "model_bytes": meta1["model_bytes"],
            "d4_unseen_p95": ev1["grid"]["unseen-all"]["d4"]["p95_deg"],
            "v2_subsets": sorted(ev1["v2"].keys()),
            "d4_traj_len": len(ev1["drift_vs_restart"]["d4"]["step_p95_deg"]),
        }
        m2, meta2 = train_ec7_arm(
            arm,
            "C_mid",
            "T2_SU2",
            arch["arch_id"],
            arch,
            lr=3e-3,
            seed=seed,
            steps=8,
            batch_size=32,
        )
        ev2 = evaluate_t2_model(m2, seed, eval_split="val", device="cpu", n_eval=32, n_v2_ctrl=16)
        smoke_t2[arm] = {
            "model_bytes": meta2["model_bytes"],
            "d4_su2_p95": ev2["grid"]["unseen-all"]["d4"]["SU2"]["p95_deg"],
            "v2_subsets": sorted(ev2["v2_SU2"].keys()),
            "d4_traj_len": len(ev2["drift_vs_restart"]["d4"]["SU2_step_p95_deg"]),
        }

    t3_bypass_checks: dict[str, Any] = {}
    t3_phys_ok = True
    for arm in ("D-best", "R-q", "U"):
        _, archs = pre.t3_v3_arch_specs("C_small", arm, 2)
        m3, _ = train_ec7_arm(
            arm,
            "C_small",
            "T3_Z8",
            archs[0]["arch_id"],
            archs[0],
            lr=3e-3,
            seed=seed,
            steps=12,
            batch_size=32,
            z8_canonical=z8,
        )
        ev3 = evaluate_t3_all_depths(
            m3,
            8,
            2,
            seed,
            eval_split="test",
            device="cpu",
            n_eval=64,
            z8_canonical=z8,
            cap="C_small",
            arm=arm,
            arch_id=archs[0]["arch_id"],
        )
        t3_bypass_checks[arm] = ev3
        if ev3["any_bypass_detected"] or ev3["any_nonfinite_detected"]:
            t3_phys_ok = False
        for dk in ("d4", "d16", "d64"):
            if ev3["depths"][dk]["exact_correct"] > 32:
                t3_phys_ok = False

    manifest_d = pre.expected_t3_bit_manifest("C_mid", "D-best")
    sample_sweep = {
        str(b): (
            {"status": manifest_d["excluded_bits"][b]}
            if b in manifest_d["excluded_bits"]
            else {
                "exact_correct": [2048 if b >= 9 else 0] * 8,
                "seed_ids": list(pre.DECIDING_SEEDS),
                "arch_id": "a1",
            }
        )
        for b in pre.V3_BIT_SWEEP
    }
    rt = pre.deserialize_v3_sweep(json.loads(json.dumps(sample_sweep)))
    v3_rt = pre.evaluate_v3_sweep(
        512, "C_mid", "C_mid", "D-best", "D-best", pre.DECIDING_SEEDS, rt, rt
    )
    json_rt_ok = v3_rt["verdict"] == "TIE_EQUAL_STORAGE"

    cal_ok = bool(
        pf["preflight_ok"]
        and parity["all_exact_parity"]
        and ste_audit["all_ok"]
        and t3_phys_ok
        and json_rt_ok
    )
    return {
        "schema": "slrn.ec7.calibrate_cpu.v2",
        "calibration_ok": cal_ok,
        "elapsed_s": round(perf_counter() - t0, 2),
        "code_hashes": _code_hashes(),
        "preflight_ok": pf["preflight_ok"],
        "model_parity": parity,
        "ste_quantizer_audit": ste_audit,
        "t3_physical_pigeonhole_ok": t3_phys_ok,
        "t3_b2_z8_checks": t3_bypass_checks,
        "json_roundtrip_ok": json_rt_ok,
        "smoke_t1": smoke_t1,
        "smoke_t2": smoke_t2,
        "deferred_non_gating_panels": list(DEFERRED_NON_GATING_PANELS),
    }


def cmd_project(
    device: str = "cpu", bench_steps: int = 20, eval_bench_n: int = 256
) -> dict[str, Any]:
    """Measure per-cap training, eval, and verify latencies across ALL 3 caps + all T3 arms."""
    t0 = perf_counter()
    z8 = pre.get_canonical_z8_splits()
    specs = pre.locked_t1_t2_arch_specs()
    eval_scale_cont = 2048.0 / float(eval_bench_n)
    t3_eval_n = max(512, (eval_bench_n // 512) * 512)
    eval_scale_t3 = 2048.0 / float(t3_eval_n)

    per_cap_cont: dict[str, Any] = {}
    per_cap_t3: dict[str, Any] = {}
    stage_mins: dict[str, float] = {}

    for cap in CAPS_ORDER:
        t1_arm_ms: dict[str, float] = {}
        t2_arm_ms: dict[str, float] = {}
        t2_mem: dict[str, dict[str, int | None]] = {}
        t1_eval_s_full: dict[str, float] = {}
        t2_eval_s_full: dict[str, float] = {}
        for arm in T1_T2_ARMS:
            arch = specs[cap][arm][2]  # representative a3 arch (not always max-byte, #6408)
            m1, meta1 = train_ec7_arm(
                arm,
                cap,
                "T1_SO2",
                arch["arch_id"],
                arch,
                lr=1e-3,
                seed=891791,
                steps=bench_steps,
                batch_size=BATCH_SIZE,
                device=device,
            )
            t1_arm_ms[arm] = meta1["ms_per_step"]
            te0 = perf_counter()
            evaluate_t1_model(
                m1,
                891791,
                eval_split="val",
                device=device,
                n_eval=eval_bench_n,
                n_v2_ctrl=max(16, eval_bench_n // 4),
                include_v2=(arm in (L_ARMS + ("U", "R"))),
            )
            t1_eval_s_full[arm] = round((perf_counter() - te0) * eval_scale_cont, 4)

            m2, meta2 = train_ec7_arm(
                arm,
                cap,
                "T2_SU2",
                arch["arch_id"],
                arch,
                lr=1e-3,
                seed=891791,
                steps=bench_steps,
                batch_size=BATCH_SIZE,
                device=device,
            )
            t2_arm_ms[arm] = meta2["ms_per_step"]
            t2_mem[arm] = {
                "param_bytes": meta2["param_bytes"],
                "optimizer_state_bytes": meta2["optimizer_state_bytes"],
                "cuda_baseline_bytes": meta2["cuda_baseline_bytes"],
                "peak_cuda_total_bytes": meta2["peak_cuda_total_bytes"],
                "peak_cuda_delta_bytes": meta2["peak_cuda_delta_bytes"],
                "peak_cuda_scratch_bytes": meta2["peak_cuda_scratch_bytes"],
            }
            te1 = perf_counter()
            evaluate_t2_model(
                m2,
                891791,
                eval_split="val",
                device=device,
                n_eval=eval_bench_n,
                n_v2_ctrl=max(16, eval_bench_n // 4),
                include_v2=(arm in (L_ARMS + ("U", "R"))),
            )
            t2_eval_s_full[arm] = round((perf_counter() - te1) * eval_scale_cont, 4)

        # Each arm on a task: 12 val runs + 8 deciding runs = 20 train runs,
        # 12 val evals (~0.5x n_test) + 8 test evals + 8 verify replays = 22 full-test eval equivs.
        cont_train_s = 20.0 * TRAIN_STEPS_FULL / 1000.0 * (
            sum(t1_arm_ms.values()) + sum(t2_arm_ms.values())
        )
        cont_eval_s = 14.0 * (sum(t1_eval_s_full.values()) + sum(t2_eval_s_full.values()))
        cont_verify_s = 8.0 * (sum(t1_eval_s_full.values()) + sum(t2_eval_s_full.values()))
        per_cap_cont[cap] = {
            "t1_ms_per_step": t1_arm_ms,
            "t2_ms_per_step": t2_arm_ms,
            "t2_memory_breakdown": t2_mem,
            "t1_eval_s_per_2048": t1_eval_s_full,
            "t2_eval_s_per_2048": t2_eval_s_full,
            "train_min": round(cont_train_s / 60.0, 2),
            "eval_min": round(cont_eval_s / 60.0, 2),
            "verify_replay_min": round(cont_verify_s / 60.0, 2),
            "total_min": round((cont_train_s + cont_eval_s + cont_verify_s) / 60.0, 2),
        }

        # T3: measure ALL 4 T3 arms (D-best, R-q, U at b=9; R at b=32) at Z_512 for THIS cap.
        t3_arm_ms: dict[str, float] = {}
        t3_eval_s_full: dict[str, float] = {}
        t3_mem: dict[str, dict[str, int | None]] = {}
        t3_train_s = 0.0
        t3_eval_s = 0.0
        t3_verify_s = 0.0
        for arm in T3_ARMS:
            rep_b = 32 if arm == "R" else 9
            _, archs = pre.t3_v3_arch_specs(cap, arm, rep_b)
            m3, meta3 = train_ec7_arm(
                arm,
                cap,
                "T3_Z512",
                archs[2]["arch_id"],
                archs[2],
                lr=1e-3,
                seed=891791,
                steps=bench_steps,
                batch_size=BATCH_SIZE,
                device=device,
                z8_canonical=z8,
            )
            t3_arm_ms[arm] = meta3["ms_per_step"]
            t3_mem[arm] = {
                "param_bytes": meta3["param_bytes"],
                "optimizer_state_bytes": meta3["optimizer_state_bytes"],
                "cuda_baseline_bytes": meta3["cuda_baseline_bytes"],
                "peak_cuda_total_bytes": meta3["peak_cuda_total_bytes"],
                "peak_cuda_delta_bytes": meta3["peak_cuda_delta_bytes"],
                "peak_cuda_scratch_bytes": meta3["peak_cuda_scratch_bytes"],
            }
            te3 = perf_counter()
            evaluate_t3_all_depths(
                m3,
                512,
                rep_b,
                891791,
                eval_split="val",
                device=device,
                n_eval=t3_eval_n,
                z8_canonical=z8,
                cap=cap,
                arm=arm,
                arch_id=archs[2]["arch_id"],
            )
            ev3_s = round((perf_counter() - te3) * eval_scale_t3, 4)
            t3_eval_s_full[arm] = ev3_s
            n_pts = len(pre.expected_t3_bit_manifest(cap, arm)["required_bits"]) * 3  # Z8/Z64/Z512
            t3_train_s += n_pts * 20.0 * (meta3["ms_per_step"] * TRAIN_STEPS_FULL / 1000.0)
            # 12 val d64 (~0.33 of 3-depth eval) + 8 deciding 3-depth evals = 12 full equivs
            t3_eval_s += n_pts * 12.0 * ev3_s
            t3_verify_s += n_pts * 8.0 * ev3_s

        per_cap_t3[cap] = {
            "t3_z512_ms_per_step": t3_arm_ms,
            "t3_memory_breakdown": t3_mem,
            "t3_eval_3depth_s_per_2048": t3_eval_s_full,
            "train_min": round(t3_train_s / 60.0, 2),
            "eval_min": round(t3_eval_s / 60.0, 2),
            "verify_replay_min": round(t3_verify_s / 60.0, 2),
            "total_min": round((t3_train_s + t3_eval_s + t3_verify_s) / 60.0, 2),
        }

    stage_mins["stage1_primary_cmid_t1_t2_total_min"] = per_cap_cont["C_mid"]["total_min"]
    stage_mins["stage2_secondary_caps_t1_t2_total_min"] = round(
        per_cap_cont["C_small"]["total_min"] + per_cap_cont["C_large"]["total_min"], 2
    )
    stage_mins["stage3_t3_v3_cmid_total_min"] = per_cap_t3["C_mid"]["total_min"]
    stage_mins["stage3_t3_v3_all3caps_total_min"] = round(
        sum(per_cap_t3[c]["total_min"] for c in CAPS_ORDER), 2
    )
    stage_mins["total_all_stages_incl_eval_verify_min"] = round(
        stage_mins["stage1_primary_cmid_t1_t2_total_min"]
        + stage_mins["stage2_secondary_caps_t1_t2_total_min"]
        + stage_mins["stage3_t3_v3_all3caps_total_min"],
        2,
    )

    return {
        "schema": "slrn.ec7.project.v2",
        "device": device,
        "bench_steps": bench_steps,
        "eval_bench_n": eval_bench_n,
        "t3_eval_bench_n": t3_eval_n,
        "elapsed_s": round(perf_counter() - t0, 2),
        "code_hashes": _code_hashes(),
        "projection_scope": (
            "Measured per-cap using representative a3 arch per arm (not always maximum-byte, e.g. "
            "C_mid T2 D-best a2=15,824 B vs a3=14,880 B) on T1_SO2, T2_SU2 (all 9 arms), and "
            "T3_Z512 (all 4 T3 arms: D-best/R-q/U at b=9, R at b=32), including training "
            "(10,000 steps x 20 runs/cell) and in-memory evaluation scaled by actual bench N "
            "(eval_bench_n for T1/T2, t3_eval_bench_n for T3). verify_replay_min is extrapolated "
            "from in-memory evaluation timings and excludes checkpoint disk I/O and SHA-256 "
            "hashing overhead; CUDA replay verification should run on the producing backend "
            "first (`verify --device cuda`). Deferred non-gating panels are excluded."
        ),
        "deferred_non_gating_panels": list(DEFERRED_NON_GATING_PANELS),
        "per_cap_continuous": per_cap_cont,
        "per_cap_t3_v3": per_cap_t3,
        "projected_minutes": stage_mins,
    }


# ---------------------------------------------------------------------------
# Verdict recomputation & strict schema/config builders
# ---------------------------------------------------------------------------


def _expected_cont_run_config(smoke: bool) -> dict[str, Any]:
    return {
        "steps": TRAIN_STEPS_SMOKE if smoke else TRAIN_STEPS_FULL,
        "batch_size": BATCH_SIZE_SMOKE if smoke else BATCH_SIZE,
        "n_val": 16 if smoke else 1024,
        "n_test": 16 if smoke else 2048,
        "n_v2_ctrl": 8 if smoke else 512,
        "val_seeds": list(pre.VAL_SEEDS),
        "deciding_seeds": list(pre.DECIDING_SEEDS),
    }


def _expected_t3_run_config(smoke: bool) -> dict[str, Any]:
    return {
        "steps": TRAIN_STEPS_SMOKE if smoke else TRAIN_STEPS_FULL,
        "batch_size": BATCH_SIZE_SMOKE if smoke else BATCH_SIZE,
        "n_val_by_mod": {
            "8": 16 if smoke else 1024,
            "64": 128 if smoke else 2048,
            "512": 1024 if smoke else 2048,
        },
        "n_test": 2048,
        "test_depths": list(T3_TEST_DEPTHS),
        "val_seeds": list(pre.VAL_SEEDS),
        "deciding_seeds": list(pre.DECIDING_SEEDS),
    }


def _stack_v2_cells_across_seeds(
    seed_v2_list: list[dict[str, dict[int, dict[str, float]]]],
) -> dict[str, dict[int, dict[str, list[float]]]]:
    out: dict[str, dict[int, dict[str, list[float]]]] = {}
    for sname in seed_v2_list[0]:
        out[sname] = {}
        for k in pre.V2_SUFFIX_DEPTHS:
            out[sname][k] = {
                metric: [float(d[sname][k][metric]) for d in seed_v2_list]
                for metric in pre.V2_REQUIRED_METRICS
            }
    return out


_CANONICAL_V2_SUFFIX_STRS: frozenset[str] = frozenset(
    str(k) for k in pre.V2_SUFFIX_DEPTHS
)


def _unstringify_v2_cells(
    raw: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[int, dict[str, Any]]]:
    """Restore V2 suffix keys strictly requiring canonical strings {'0','1','4','16'} (#6414)."""
    if not isinstance(raw, dict):
        raise ValueError("V2 cells map must be a dict")
    out: dict[str, dict[int, dict[str, Any]]] = {}
    for sname, kmap in raw.items():
        if not isinstance(kmap, dict):
            raise ValueError(f"V2 subset {sname!r} must map suffix keys to dicts")
        conv: dict[int, dict[str, Any]] = {}
        for raw_k, metrics in kmap.items():
            if isinstance(raw_k, bool):
                raise ValueError(f"V2 subset {sname!r}: boolean suffix key forbidden")
            if isinstance(raw_k, int):
                k_int = raw_k
            elif isinstance(raw_k, str):
                if raw_k not in _CANONICAL_V2_SUFFIX_STRS:
                    raise ValueError(
                        f"V2 subset {sname!r}: non-canonical suffix key {raw_k!r} "
                        f"(expected one of {sorted(_CANONICAL_V2_SUFFIX_STRS)})"
                    )
                k_int = int(raw_k)
            else:
                raise ValueError(f"V2 subset {sname!r}: invalid suffix key type {raw_k!r}")
            if k_int in conv:
                raise ValueError(f"V2 subset {sname!r}: duplicate suffix key {k_int}")
            conv[k_int] = metrics
        out[sname] = conv
    return out


def _recompute_cont_verdicts(
    cap: str, task: str, per_arm_deciding: dict[str, Any], preselected_l: str
) -> dict[str, Any]:
    """Recompute V1 overall and V2 all-L verdicts strictly from raw deciding metrics."""
    sids = pre.DECIDING_SEEDS
    if task == "T1_SO2":
        scored_tasks = (("T1_SO2", None, "SO2_5deg"),)
    else:
        scored_tasks = (("T2_SU2", "SU2", "SU2_10deg"), ("T2_SO3", "SO3", "SO3_10deg"))

    d_cfg = per_arm_deciding["D-best"]["selected_config"]
    d_res = pre.compute_arm_resources("D-best", cap, task, d_cfg["arch_id"], d_cfg["spec"])

    def _arm_nonfinite(arm: str) -> bool:
        ad = per_arm_deciding[arm]
        return any(bool(m.get("nonfinite_detected")) for m in ad["train_metas"]) or any(
            bool(ev.get("nonfinite_detected")) for ev in ad["seed_evals"]
        )

    out: dict[str, Any] = {}
    for sc_task, man, cov_key in scored_tasks:
        v1_nf_arms = [a for a in ("R", "D-best", "U") if _arm_nonfinite(a)]
        if v1_nf_arms:
            v1: dict[str, Any] = {
                "verdict": "INVALID_NONFINITE",
                "seed_ids": list(sids),
                "nonfinite_arms": v1_nf_arms,
            }
        else:
            def _depth_dict(arm: str) -> dict[int, dict[str, list[float]]]:
                res: dict[int, dict[str, list[float]]] = {}
                for d in (16, 64):
                    rows = per_arm_deciding[arm]["seed_evals"]
                    if man is None:
                        p95 = [r["grid"]["unseen-all"][f"d{d}"]["p95_deg"] for r in rows]
                        zv = [r["grid"]["unseen-all"][f"d{d}"]["zero_vec_rate"] for r in rows]
                    else:
                        p95 = [r["grid"]["unseen-all"][f"d{d}"][man]["p95_deg"] for r in rows]
                        zv = [r["grid"]["unseen-all"][f"d{d}"][man]["zero_vec_rate"] for r in rows]
                    res[d] = {"p95": p95, "zero_vec": zv}
                return res

            def _seen_d4(arm: str) -> list[float]:
                rows = per_arm_deciding[arm]["seed_evals"]
                if man is None:
                    return [r["grid"]["seen-op"]["d4"]["p95_deg"] for r in rows]
                return [r["grid"]["seen-op"]["d4"][man]["p95_deg"] for r in rows]

            d_cov_ok = (
                d_res.within_cap
                and d_res.coverage_by_metric.get(cov_key) == "FEASIBLE_NECESSARY_ONLY"
            )
            v1 = pre.evaluate_v1_overall(
                sc_task,
                sids,
                _depth_dict("R"),
                _depth_dict("D-best"),
                _depth_dict("U"),
                _seen_d4("D-best"),
                _seen_d4("U"),
                d_cov_feasible=d_cov_ok,
            )

        v2_nf_arms = [a for a in (L_ARMS + ("U", "R")) if _arm_nonfinite(a)]
        if v2_nf_arms:
            v2: dict[str, Any] = {
                "verdict": "INVALID_NONFINITE",
                "seed_ids": list(sids),
                "nonfinite_arms": v2_nf_arms,
            }
        else:
            v2_key = "v2" if man is None else f"v2_{man}"
            l_cells = {
                arm: _stack_v2_cells_across_seeds(
                    [r[v2_key] for r in per_arm_deciding[arm]["seed_evals"]]
                )
                for arm in L_ARMS
            }
            u_cells = _stack_v2_cells_across_seeds(
                [r[v2_key] for r in per_arm_deciding["U"]["seed_evals"]]
            )
            r_cells = _stack_v2_cells_across_seeds(
                [r[v2_key] for r in per_arm_deciding["R"]["seed_evals"]]
            )
            v2 = pre.evaluate_v2_all_l(
                sc_task, sids, preselected_l, l_cells, u_cells, r_cells=r_cells
            )
        out[sc_task] = {"v1_overall": v1, "v2_all_l": v2}
    return out


def _summarize_cont_val_candidate(
    arm: str,
    task: str,
    arch: dict[str, Any],
    lr: float,
    val_metas: list[dict[str, Any]],
    val_evals: list[dict[str, Any]],
) -> dict[str, Any]:
    """Recompute continuous validation candidate summary strictly from raw metrics (#6407)."""
    if len(val_metas) != len(pre.VAL_SEEDS) or len(val_evals) != len(pre.VAL_SEEDS):
        raise ValueError(f"val/{arm}/{task}: expected {len(pre.VAL_SEEDS)} val seeds")
    val_sids = [_require_strict_int(m.get("seed"), f"val/{arm}.meta.seed") for m in val_metas]
    eval_sids = [_require_strict_int(e.get("seed"), f"val/{arm}.eval.seed") for e in val_evals]
    if val_sids != list(pre.VAL_SEEDS) or eval_sids != list(pre.VAL_SEEDS):
        raise ValueError(f"val/{arm}/{task}: seed IDs must equal {list(pre.VAL_SEEDS)}")

    any_nf = any(bool(m.get("nonfinite_detected")) for m in val_metas) or any(
        bool(ev.get("nonfinite_detected")) for ev in val_evals
    )
    inc_v2 = arm in L_ARMS
    m_bytes = _require_strict_int(val_metas[0].get("model_bytes"), f"val/{arm}.model_bytes")
    if any_nf:
        return {
            "arch_id": arch["arch_id"],
            "spec": arch,
            "lr": float(lr),
            "model_bytes": m_bytes,
            "val_seed_ids": val_sids,
            "max_zero_vec_rate": None,
            "val_mean_p95_d16_d64": None,
            "val_median_d64": None,
            "val_worst_v2_p95": None,
            "nonfinite_detected": True,
            "val_train_metas": val_metas,
            "val_seed_evals": val_evals,
        }

    p95s: list[float] = []
    med64s: list[float] = []
    z_max = 0.0
    worst_v2 = -1.0
    for s_idx, ev in enumerate(val_evals):
        lab = f"val/{arm}/{task}/{arch['arch_id']}/s{val_sids[s_idx]}"
        if ev.get("eval_split") != "val":
            raise ValueError(f"{lab}: eval_split must be 'val'")
        if task == "T1_SO2":
            d16 = ev["grid"]["unseen-all"]["d16"]
            d64 = ev["grid"]["unseen-all"]["d64"]
        else:
            d16 = ev["grid"]["unseen-all"]["d16"]["SU2"]
            d64 = ev["grid"]["unseen-all"]["d64"]["SU2"]
        p16 = _require_finite_range(d16.get("p95_deg"), 0.0, 180.0, f"{lab}.d16.p95")
        p64 = _require_finite_range(d64.get("p95_deg"), 0.0, 180.0, f"{lab}.d64.p95")
        m64 = _require_finite_range(d64.get("median_deg"), 0.0, 180.0, f"{lab}.d64.med")
        z16 = _require_finite_range(d16.get("zero_vec_rate"), 0.0, 1.0, f"{lab}.d16.zv")
        z64 = _require_finite_range(d64.get("zero_vec_rate"), 0.0, 1.0, f"{lab}.d64.zv")
        p95s.append(0.5 * (p16 + p64))
        med64s.append(m64)
        z_max = max(z_max, z16, z64)
        if inc_v2:
            if task == "T1_SO2":
                w_seed = _validate_cont_val_v2_map(ev.get("v2"), "T1_SO2", f"{lab}.v2")
            else:
                w_seed = _validate_cont_val_v2_map(ev.get("v2_SU2"), "T2_SU2", f"{lab}.v2_SU2")
                _validate_cont_val_v2_map(ev.get("v2_SO3"), "T2_SO3", f"{lab}.v2_SO3")
            worst_v2 = max(worst_v2, w_seed)
    return {
        "arch_id": arch["arch_id"],
        "spec": arch,
        "lr": float(lr),
        "model_bytes": m_bytes,
        "val_seed_ids": val_sids,
        "max_zero_vec_rate": z_max,
        "val_mean_p95_d16_d64": float(np.mean(p95s)),
        "val_median_d64": float(np.mean(med64s)),
        "val_worst_v2_p95": worst_v2 if inc_v2 else None,
        "nonfinite_detected": False,
        "val_train_metas": val_metas,
        "val_seed_evals": val_evals,
    }


def _strip_val_cand_summary(cand: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v for k, v in cand.items() if k not in ("val_train_metas", "val_seed_evals")
    }


def run_cont_stage(
    out_dir: Path,
    cap: str,
    tasks: tuple[str, ...] = ("T1_SO2", "T2_SU2"),
    *,
    device: str = "cpu",
    smoke: bool = False,
) -> dict[str, Any]:
    """Run locked validation selection (2 seeds) + deciding eval (8 seeds) for T1/T2."""
    if cap not in CAPS_ORDER:
        raise ValueError(f"Unknown cap: {cap!r}")
    if (
        not tasks
        or len(set(tasks)) != len(tasks)
        or any(t not in ("T1_SO2", "T2_SU2") for t in tasks)
    ):
        raise ValueError(f"Invalid continuous tasks scope: {tasks!r}")
    _prepare_fresh_out_dir(out_dir)

    cfg = _expected_cont_run_config(smoke)
    steps = cfg["steps"]
    bsz = cfg["batch_size"]
    n_val = cfg["n_val"]
    n_test = cfg["n_test"]
    n_v2_ctrl = cfg["n_v2_ctrl"]
    specs = pre.locked_t1_t2_arch_specs()[cap]
    sealed_files: dict[str, str] = {}
    stage_results: dict[str, Any] = {}

    for task in tasks:
        val_candidates_all: dict[str, list[dict[str, Any]]] = {}
        val_selected: dict[str, Any] = {}
        l_val_v2: dict[str, dict[str, Any]] = {}
        for arm in T1_T2_ARMS:
            cands: list[dict[str, Any]] = []
            for arch in specs[arm]:
                for lr in pre.LRS:
                    val_metas: list[dict[str, Any]] = []
                    val_evals: list[dict[str, Any]] = []
                    inc_v2 = arm in L_ARMS
                    for vseed in pre.VAL_SEEDS:
                        m, meta = train_ec7_arm(
                            arm,
                            cap,
                            task,
                            arch["arch_id"],
                            arch,
                            lr=lr,
                            seed=vseed,
                            steps=steps,
                            batch_size=bsz,
                            device=device,
                        )
                        val_metas.append(meta)
                        if task == "T1_SO2":
                            ev = evaluate_t1_model(
                                m,
                                vseed,
                                eval_split="val",
                                device=device,
                                n_eval=n_val,
                                n_v2_ctrl=n_v2_ctrl,
                                include_v2=inc_v2,
                            )
                        else:
                            ev = evaluate_t2_model(
                                m,
                                vseed,
                                eval_split="val",
                                device=device,
                                n_eval=n_val,
                                n_v2_ctrl=n_v2_ctrl,
                                include_v2=inc_v2,
                            )
                        val_evals.append(ev)
                    cands.append(
                        _summarize_cont_val_candidate(arm, task, arch, lr, val_metas, val_evals)
                    )
            val_candidates_all[arm] = cands
            best = _strip_val_cand_summary(
                select_best_cont_config(cands, require_v2=(arm in L_ARMS))
            )
            val_selected[arm] = best
            if arm in L_ARMS:
                l_val_v2[arm] = best

        preselected_l = select_primary_l_arm(l_val_v2)

        per_arm_deciding: dict[str, Any] = {}
        for arm in T1_T2_ARMS:
            chosen = val_selected[arm]
            seed_evals: list[dict[str, Any]] = []
            train_metas: list[dict[str, Any]] = []
            inc_v2 = arm in (L_ARMS + ("U", "R"))
            for dseed in pre.DECIDING_SEEDS:
                m, meta = train_ec7_arm(
                    arm,
                    cap,
                    task,
                    chosen["arch_id"],
                    chosen["spec"],
                    lr=chosen["lr"],
                    seed=dseed,
                    steps=steps,
                    batch_size=bsz,
                    device=device,
                )
                train_metas.append(meta)
                ckpt_name = f"{cap}_{task}_{arm}_{dseed}.pt"
                ckpt_path = out_dir / ckpt_name
                torch.save(m.state_dict(), ckpt_path)
                sealed_files[ckpt_name] = _sha256_file(ckpt_path)
                if task == "T1_SO2":
                    ev = evaluate_t1_model(
                        m,
                        dseed,
                        eval_split="test",
                        device=device,
                        n_eval=n_test,
                        n_v2_ctrl=n_v2_ctrl,
                        include_v2=inc_v2,
                    )
                else:
                    ev = evaluate_t2_model(
                        m,
                        dseed,
                        eval_split="test",
                        device=device,
                        n_eval=n_test,
                        n_v2_ctrl=n_v2_ctrl,
                        include_v2=inc_v2,
                    )
                seed_evals.append(ev)
            per_arm_deciding[arm] = {
                "selected_config": chosen,
                "seed_ids": list(pre.DECIDING_SEEDS),
                "train_metas": train_metas,
                "seed_evals": seed_evals,
            }

        verdicts = _recompute_cont_verdicts(cap, task, per_arm_deciding, preselected_l)
        task_payload = {
            "task": task,
            "cap": cap,
            "preselected_l_arm": preselected_l,
            "val_candidates": val_candidates_all,
            "val_selected": val_selected,
            "deciding": per_arm_deciding,
            "verdicts": verdicts,
        }
        fname = f"cont_{cap}_{task}.json"
        fpath = out_dir / fname
        fpath.write_text(json.dumps(task_payload, indent=2, sort_keys=True) + "\n")
        sealed_files[fname] = _sha256_file(fpath)
        stage_results[task] = verdicts

    manifest = {
        "schema": "slrn.ec7.stage_manifest.v2",
        "stage_type": "continuous",
        "cap": cap,
        "tasks": list(tasks),
        "smoke": bool(smoke),
        "run_config": cfg,
        "device": device,
        "deferred_non_gating_panels": list(DEFERRED_NON_GATING_PANELS),
        "code_hashes": _code_hashes(),
        "files": sealed_files,
        "verdicts": stage_results,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _summarize_t3_val_candidate(
    n_mod: int,
    cap: str,
    arm: str,
    bits: int,
    arch: dict[str, Any],
    lr: float,
    val_metas: list[dict[str, Any]],
    val_evals: list[dict[str, Any]],
    *,
    expected_n_val: int | None = None,
) -> dict[str, Any]:
    """Validate & summarize T3 val evidence per seed without short-circuiting bounds (#6413)."""
    if len(val_metas) != len(pre.VAL_SEEDS) or len(val_evals) != len(pre.VAL_SEEDS):
        raise ValueError(f"val/{cap}/{arm}/Z{n_mod}/b{bits}: expected 2 val seeds")
    val_sids = [_require_strict_int(m.get("seed"), "t3.val_meta.seed") for m in val_metas]
    ev_sids = [_require_strict_int(e.get("seed"), "t3.val_eval.seed") for e in val_evals]
    if val_sids != list(pre.VAL_SEEDS) or ev_sids != list(pre.VAL_SEEDS):
        raise ValueError(f"val/{cap}/{arm}/Z{n_mod}/b{bits}: seed IDs must equal VAL_SEEDS")

    m_bytes = _require_strict_int(val_metas[0].get("model_bytes"), "t3.val.model_bytes")
    nevals: list[int] = []
    cnts_out: list[int | None] = []
    finite_cnts: list[int] = []
    bces: list[float] = []
    any_nf = False
    any_bypass = False
    any_struct = False

    for s_idx, (vm, ev) in enumerate(zip(val_metas, val_evals)):
        lab = f"val/{cap}/{arm}/Z{n_mod}/b{bits}/{arch['arch_id']}/s{val_sids[s_idx]}"
        if ev.get("eval_split") != "val" or ev.get("depth") != 64:
            raise ValueError(f"{lab}: expected eval_split='val' and depth=64")
        ne = _require_strict_int(ev.get("n_eval"), f"{lab}.n_eval")
        if ne <= 0 or ne % n_mod != 0:
            raise ValueError(f"{lab}: invalid n_eval={ne} for Z_{n_mod}")
        if expected_n_val is not None and ne != expected_n_val:
            raise ValueError(f"{lab}: n_eval={ne} != expected {expected_n_val}")
        nevals.append(ne)

        ev_nf = ev.get("nonfinite_detected")
        raw_bypass = ev.get("bypass_detected", False)
        raw_struct = ev.get("structural_bound_violation", False)
        if not (
            isinstance(ev_nf, bool)
            and isinstance(raw_bypass, bool)
            and isinstance(raw_struct, bool)
        ):
            raise ValueError(f"{lab}: eval boolean flags must be bool")
        vm_nf = bool(vm.get("nonfinite_detected"))
        seed_nf = vm_nf or ev_nf
        any_nf = any_nf or seed_nf
        if raw_bypass or raw_struct:
            any_bypass = True
        if raw_struct:
            any_struct = True

        # Check EVERY finite observation independently, even when another seed is non-finite!
        if ev_nf:
            if ev.get("exact_correct") is not None or ev.get("bce_loss") is not None:
                raise ValueError(f"{lab}: nonfinite eval must have exact_correct=None, bce=None")
            cnts_out.append(None)
        else:
            ct = _require_strict_int(ev.get("exact_correct"), f"{lab}.exact_correct")
            if ct < 0 or ct > ne:
                raise ValueError(f"{lab}: impossible exact_correct={ct} outside [0, {ne}]")
            bce_val = _require_finite_range(ev.get("bce_loss"), 0.0, 1e9, f"{lab}.bce_loss")
            max_st = pre.t3_structural_max_correct(
                n_mod, cap, arm, bits, n_test=ne, arch_id=arch["arch_id"]
            )
            pigeon_bad = pre.v3_bypass_detected(n_mod, bits, ct, n_test=ne)
            struct_bad = ct > max_st
            if pigeon_bad or struct_bad:
                any_bypass = True
            if struct_bad:
                any_struct = True
            cnts_out.append(ct)
            finite_cnts.append(ct)
            bces.append(bce_val)

    if any_nf:
        return {
            "arch_id": arch["arch_id"],
            "spec": arch,
            "lr": float(lr),
            "model_bytes": m_bytes,
            "val_seed_ids": val_sids,
            "val_exact_correct_per_seed": cnts_out,
            "val_n_eval_per_seed": nevals,
            "both_val_seeds_ge_99": False,
            "val_mean_exact_acc": None,
            "val_mean_bce_loss": None,
            "bypass_detected": any_bypass,
            "structural_bound_violation": any_struct,
            "nonfinite_detected": True,
            "val_train_metas": val_metas,
            "val_seed_evals": val_evals,
        }

    return {
        "arch_id": arch["arch_id"],
        "spec": arch,
        "lr": float(lr),
        "model_bytes": m_bytes,
        "val_seed_ids": val_sids,
        "val_exact_correct_per_seed": finite_cnts,
        "val_n_eval_per_seed": nevals,
        "both_val_seeds_ge_99": all(c * 100 >= 99 * n for c, n in zip(finite_cnts, nevals)),
        "val_mean_exact_acc": float(sum(finite_cnts)) / float(sum(nevals)),
        "val_mean_bce_loss": float(np.mean(bces)),
        "bypass_detected": any_bypass,
        "structural_bound_violation": any_struct,
        "nonfinite_detected": False,
        "val_train_metas": val_metas,
        "val_seed_evals": val_evals,
    }


def _build_t3_sweep_entry(
    best: dict[str, Any],
    train_metas: list[dict[str, Any]],
    seed_evals: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build T3 deciding sweep entry; INVALID_BYPASS_DETECTED takes precedence (#6413)."""
    any_nf = any(bool(m.get("nonfinite_detected")) for m in train_metas) or any(
        bool(ev.get("any_nonfinite_detected")) for ev in seed_evals
    )
    any_bypass = any(bool(ev.get("any_bypass_detected")) for ev in seed_evals)
    any_struct = any(bool(ev.get("any_structural_bound_violation")) for ev in seed_evals)
    nf_seeds = [
        int(m["seed"])
        for m, ev in zip(train_metas, seed_evals)
        if m.get("nonfinite_detected") or ev.get("any_nonfinite_detected")
    ]
    if any_nf:
        if any_bypass:
            return {
                "status": "INVALID_BYPASS_DETECTED",
                "bypass_detected": True,
                "structural_bound_violation": any_struct,
                "nonfinite_detected": True,
                "nonfinite_seeds": nf_seeds,
                "seed_ids": list(pre.DECIDING_SEEDS),
                "arch_id": best["arch_id"],
                "lr": best["lr"],
            }
        return {
            "status": "INVALID_NONFINITE",
            "nonfinite_detected": True,
            "nonfinite_seeds": nf_seeds,
            "bypass_detected": False,
            "structural_bound_violation": False,
            "seed_ids": list(pre.DECIDING_SEEDS),
            "arch_id": best["arch_id"],
            "lr": best["lr"],
        }
    return {
        "exact_correct": [int(ev["d64_exact_correct"]) for ev in seed_evals],
        "seed_ids": list(pre.DECIDING_SEEDS),
        "arch_id": best["arch_id"],
        "lr": best["lr"],
        "bypass_detected": any_bypass,
        "structural_bound_violation": any_struct,
    }


def run_t3_v3_stage(
    out_dir: Path,
    cap: str,
    moduli: tuple[int, ...] = (8, 64, 512),
    *,
    device: str = "cpu",
    smoke: bool = False,
) -> dict[str, Any]:
    """Run locked T3 V3 per-(n, arm, cap, b) val selection + 8 deciding seeds + d4/16/64 checks."""
    if cap not in CAPS_ORDER:
        raise ValueError(f"Unknown cap: {cap!r}")
    if not moduli or len(set(moduli)) != len(moduli) or any(m not in (8, 64, 512) for m in moduli):
        raise ValueError(f"Invalid T3 moduli scope: {moduli!r}")
    _prepare_fresh_out_dir(out_dir)

    cfg = _expected_t3_run_config(smoke)
    steps = cfg["steps"]
    bsz = cfg["batch_size"]
    n_test = cfg["n_test"]  # ALWAYS 2048 at the V3 deciding boundary!
    z8 = pre.get_canonical_z8_splits()
    sealed_files: dict[str, str] = {}
    all_v3_verdicts: dict[str, Any] = {}

    for n_mod in moduli:
        task = f"T3_Z{n_mod}"
        n_val = int(cfg["n_val_by_mod"][str(n_mod)])
        arm_sweeps: dict[str, dict[str, Any]] = {}
        deciding_evidence: dict[str, dict[str, Any]] = {}

        for arm in T3_ARMS:
            manifest_arm = pre.expected_t3_bit_manifest(cap, arm)
            sweep_json: dict[str, Any] = {}
            ev_arm: dict[str, Any] = {}
            for b in pre.V3_BIT_SWEEP:
                if b in manifest_arm["excluded_bits"]:
                    sweep_json[str(b)] = {"status": manifest_arm["excluded_bits"][b]}
                    continue
                _, archs = pre.t3_v3_arch_specs(cap, arm, b)
                cands: list[dict[str, Any]] = []
                for arch in archs:
                    for lr in pre.LRS:
                        val_metas: list[dict[str, Any]] = []
                        val_evals: list[dict[str, Any]] = []
                        for vseed in pre.VAL_SEEDS:
                            m, meta = train_ec7_arm(
                                arm,
                                cap,
                                task,
                                arch["arch_id"],
                                arch,
                                lr=lr,
                                seed=vseed,
                                steps=steps,
                                batch_size=bsz,
                                device=device,
                                z8_canonical=z8,
                            )
                            ev = evaluate_t3_model(
                                m,
                                n_mod,
                                b,
                                vseed,
                                depth=64,
                                eval_split="val",
                                device=device,
                                n_eval=n_val,
                                z8_canonical=z8,
                                cap=cap,
                                arm=arm,
                                arch_id=arch["arch_id"],
                            )
                            val_metas.append(meta)
                            val_evals.append(ev)
                        cands.append(
                            _summarize_t3_val_candidate(
                                n_mod,
                                cap,
                                arm,
                                b,
                                arch,
                                lr,
                                val_metas,
                                val_evals,
                                expected_n_val=n_val,
                            )
                        )
                if any(
                    bool(c.get("bypass_detected")) or bool(c.get("structural_bound_violation"))
                    for c in cands
                ):
                    any_st = any(bool(c.get("structural_bound_violation")) for c in cands)
                    any_v_nf = any(bool(c.get("nonfinite_detected")) for c in cands)
                    sweep_json[str(b)] = {
                        "status": "INVALID_BYPASS_DETECTED",
                        "bypass_detected": True,
                        "structural_bound_violation": any_st,
                        "nonfinite_detected": any_v_nf,
                        "val_bypass": True,
                        "seed_ids": list(pre.DECIDING_SEEDS),
                    }
                    ev_arm[str(b)] = {
                        "status": "INVALID_BYPASS_DETECTED",
                        "bypass_detected": True,
                        "structural_bound_violation": any_st,
                        "nonfinite_detected": any_v_nf,
                        "val_candidates": cands,
                        "selected_config": None,
                        "seed_ids": list(pre.DECIDING_SEEDS),
                        "train_metas": [],
                        "seed_evals": [],
                    }
                    continue

                best_full = select_best_t3_config(
                    cands, n_mod=n_mod, cap=cap, arm=arm, bits=b
                )
                best = _strip_val_cand_summary(best_full)

                dec_metas: list[dict[str, Any]] = []
                dec_evals: list[dict[str, Any]] = []
                for dseed in pre.DECIDING_SEEDS:
                    m, meta = train_ec7_arm(
                        arm,
                        cap,
                        task,
                        best["arch_id"],
                        best["spec"],
                        lr=best["lr"],
                        seed=dseed,
                        steps=steps,
                        batch_size=bsz,
                        device=device,
                        z8_canonical=z8,
                    )
                    dec_metas.append(meta)
                    ckpt_name = f"{cap}_{task}_{arm}_b{b}_{dseed}.pt"
                    ckpt_path = out_dir / ckpt_name
                    torch.save(m.state_dict(), ckpt_path)
                    sealed_files[ckpt_name] = _sha256_file(ckpt_path)
                    ev_all = evaluate_t3_all_depths(
                        m,
                        n_mod,
                        b,
                        dseed,
                        eval_split="test",
                        device=device,
                        n_eval=n_test,
                        z8_canonical=z8,
                        cap=cap,
                        arm=arm,
                        arch_id=best["arch_id"],
                    )
                    dec_evals.append(ev_all)

                sweep_json[str(b)] = _build_t3_sweep_entry(best, dec_metas, dec_evals)
                ev_arm[str(b)] = {
                    "val_candidates": cands,
                    "selected_config": best,
                    "seed_ids": list(pre.DECIDING_SEEDS),
                    "train_metas": dec_metas,
                    "seed_evals": dec_evals,
                }
            arm_sweeps[arm] = sweep_json
            deciding_evidence[arm] = ev_arm

        pair_verdicts: dict[str, Any] = {}
        deser = {a: pre.deserialize_v3_sweep(arm_sweeps[a]) for a in T3_ARMS}
        for i, a1 in enumerate(T3_ARMS):
            for a2 in T3_ARMS[i + 1 :]:
                pair_verdicts[f"{a1}_vs_{a2}"] = pre.evaluate_v3_sweep(
                    n_mod, cap, cap, a1, a2, pre.DECIDING_SEEDS, deser[a1], deser[a2]
                )
        t3_payload = {
            "n_mod": n_mod,
            "cap": cap,
            "arm_sweeps": arm_sweeps,
            "deciding_evidence": deciding_evidence,
            "verdicts": pair_verdicts,
        }
        fname = f"t3_{cap}_Z{n_mod}.json"
        fpath = out_dir / fname
        fpath.write_text(json.dumps(t3_payload, indent=2, sort_keys=True) + "\n")
        sealed_files[fname] = _sha256_file(fpath)
        all_v3_verdicts[f"Z_{n_mod}"] = pair_verdicts

    manifest = {
        "schema": "slrn.ec7.stage_manifest.v2",
        "stage_type": "t3_v3",
        "cap": cap,
        "moduli": list(moduli),
        "smoke": bool(smoke),
        "run_config": cfg,
        "device": device,
        "deferred_non_gating_panels": list(DEFERRED_NON_GATING_PANELS),
        "code_hashes": _code_hashes(),
        "files": sealed_files,
        "verdicts": all_v3_verdicts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


# ---------------------------------------------------------------------------
# Hardened Offline Verifier with Checkpoint Replay (#6399)
# ---------------------------------------------------------------------------


def _assert_close_nested(a: Any, b: Any, label: str, *, atol: float = 1e-4) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            raise ValueError(f"{label}: key mismatch {sorted(a.keys())} != {sorted(b.keys())}")
        for k in a:
            _assert_close_nested(a[k], b[k], f"{label}.{k}", atol=atol)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(f"{label}: length mismatch {len(a)} != {len(b)}")
        for i, (va, vb) in enumerate(zip(a, b)):
            _assert_close_nested(va, vb, f"{label}[{i}]", atol=atol)
        return
    if isinstance(a, bool) or isinstance(b, bool):
        if type(a) is not type(b) or a != b:
            raise ValueError(f"{label}: bool mismatch {a!r} != {b!r}")
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) or isinstance(b, int):
            if type(a) is not type(b) or a != b:
                raise ValueError(f"{label}: strict int mismatch {a!r} != {b!r}")
            return
        if not (math.isfinite(float(a)) and math.isfinite(float(b))):
            raise ValueError(f"{label}: non-finite value {a!r} vs {b!r}")
        if abs(float(a) - float(b)) > atol:
            raise ValueError(f"{label}: float mismatch {a} != {b} (atol={atol})")
        return
    if a != b:
        raise ValueError(f"{label}: value mismatch {a!r} != {b!r}")


def _verify_train_meta(
    meta: dict[str, Any],
    *,
    arm: str,
    cap: str,
    task: str,
    arch_id: str,
    spec: dict[str, Any],
    lr: float,
    seed: int,
    steps: int,
    batch_size: int,
    label: str,
) -> None:
    res = pre.compute_arm_resources(arm, cap, task, arch_id, spec)
    checks = {
        "arm": arm,
        "cap": cap,
        "task": task,
        "arch_id": arch_id,
        "lr": float(lr),
        "seed": int(seed),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "param_count": res.param_count,
        "model_bytes": res.model_bytes,
        "param_bytes": res.model_bytes,
        "persistent_bits": res.persistent_bits,
    }
    for k, exp in checks.items():
        if meta.get(k) != exp:
            raise ValueError(f"{label}: train_meta.{k}={meta.get(k)!r} != expected {exp!r}")

    # Strict training completion & failure-field consistency (#6408).
    nf_det = meta.get("nonfinite_detected")
    nf_loss = meta.get("nonfinite_train_loss")
    nf_params = meta.get("nonfinite_params")
    nf_step = meta.get("nonfinite_step")
    if not (isinstance(nf_det, bool) and isinstance(nf_loss, bool) and isinstance(nf_params, bool)):
        raise ValueError(f"{label}: nonfinite_* flags must be bools")
    if nf_det != (nf_loss or nf_params):
        raise ValueError(
            f"{label}: inconsistent nonfinite flags "
            f"(detected={nf_det}, loss={nf_loss}, params={nf_params})"
        )
    comp = _require_strict_int(meta.get("completed_steps"), f"{label}.completed_steps")
    fin_loss = meta.get("final_train_loss")
    if not nf_det:
        if comp != int(steps):
            raise ValueError(
                f"{label}: successful run must have completed_steps=={steps}, got {comp}"
            )
        if nf_step is not None:
            raise ValueError(f"{label}: successful run must have nonfinite_step=None")
        _require_finite_range(fin_loss, 0.0, 1e12, f"{label}.final_train_loss")
    else:
        if nf_loss == nf_params:
            raise ValueError(
                f"{label}: diverged run must have exactly one cause "
                f"(loss={nf_loss}, params={nf_params})"
            )
        nf_s_int = _require_strict_int(nf_step, f"{label}.nonfinite_step")
        if nf_s_int < 1 or nf_s_int > int(steps):
            raise ValueError(f"{label}: nonfinite_step={nf_s_int} outside [1, {steps}]")
        exp_comp = (nf_s_int - 1) if nf_loss else nf_s_int
        if comp != exp_comp:
            raise ValueError(
                f"{label}: completed_steps={comp} != expected {exp_comp} "
                f"for nonfinite_step={nf_s_int} (loss={nf_loss}, params={nf_params})"
            )
        if fin_loss is not None:
            raise ValueError(f"{label}: diverged run must have final_train_loss=None")


def _load_and_check_ckpt(
    ckpt_path: Path,
    arm: str,
    cap: str,
    task: str,
    arch_id: str,
    spec: dict[str, Any],
    device: str,
    *,
    expect_nonfinite_params: bool = False,
) -> mod.BaseEC7Arm:
    """Validate serialized state_dict keys/shapes/dtypes/bytes/finiteness BEFORE load (#6408)."""
    res = pre.compute_arm_resources(arm, cap, task, arch_id, spec)
    model = mod.build_ec7_model(arm, task, spec, seed=891701).to(device)
    ref_sd = model.state_dict()
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    if not isinstance(sd, dict):
        raise ValueError(f"Invalid checkpoint state_dict in {ckpt_path}")
    if set(sd.keys()) != set(ref_sd.keys()):
        raise ValueError(f"Checkpoint state_dict keys mismatch in {ckpt_path}")

    raw_elems = 0
    raw_bytes = 0
    any_nonfinite_tensor = False
    for k, ref_t in ref_sd.items():
        ser_t = sd[k]
        if not torch.is_tensor(ser_t):
            raise ValueError(f"Checkpoint entry {k!r} is not a tensor in {ckpt_path}")
        if ser_t.layout != torch.strided or ser_t.is_sparse:
            raise ValueError(f"Checkpoint tensor {k!r} has non-strided layout in {ckpt_path}")
        if tuple(ser_t.shape) != tuple(ref_t.shape):
            raise ValueError(
                f"Checkpoint tensor {k!r} shape {tuple(ser_t.shape)} != {tuple(ref_t.shape)}"
            )
        if ser_t.dtype != ref_t.dtype:
            raise ValueError(
                f"Checkpoint tensor {k!r} dtype {ser_t.dtype} != expected {ref_t.dtype}"
            )
        if not bool(torch.isfinite(ser_t).all().item()):
            any_nonfinite_tensor = True
            if not expect_nonfinite_params:
                raise ValueError(
                    f"Checkpoint tensor {k!r} contains non-finite values in {ckpt_path}"
                )
        raw_elems += int(ser_t.numel())
        raw_bytes += int(ser_t.numel() * ser_t.element_size())

    if expect_nonfinite_params and not any_nonfinite_tensor:
        raise ValueError(
            f"Checkpoint {ckpt_path} claims nonfinite_params=True but all tensors are finite"
        )
    if raw_elems != res.param_count:
        raise ValueError(
            f"Serialized checkpoint elem count {raw_elems} != expected {res.param_count}"
        )
    if raw_bytes != res.model_bytes:
        raise ValueError(
            f"Serialized checkpoint byte count {raw_bytes} != expected {res.model_bytes}"
        )

    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def _verify_continuous_stage(
    out_dir: Path, manifest: dict[str, Any], replay_device: str
) -> dict[str, Any]:
    cap = manifest.get("cap")
    smoke = manifest.get("smoke")
    tasks = manifest.get("tasks")
    if cap not in CAPS_ORDER:
        raise ValueError(f"Invalid cap in manifest: {cap!r}")
    if not isinstance(smoke, bool):
        raise ValueError("manifest.smoke must be bool")
    if (
        not isinstance(tasks, list)
        or not tasks
        or len(set(tasks)) != len(tasks)
        or any(t not in ("T1_SO2", "T2_SU2") for t in tasks)
    ):
        raise ValueError(f"Invalid continuous manifest.tasks: {tasks!r}")

    exp_cfg = _expected_cont_run_config(smoke)
    if manifest.get("run_config") != exp_cfg:
        raise ValueError("manifest.run_config does not match locked continuous settings")

    # Derive EXACT required files independently of manifest["files"]!
    derived_files: set[str] = set()
    for task in tasks:
        derived_files.add(f"cont_{cap}_{task}.json")
        for arm in T1_T2_ARMS:
            for dseed in pre.DECIDING_SEEDS:
                derived_files.add(f"{cap}_{task}_{arm}_{dseed}.pt")

    if set(manifest["files"].keys()) != derived_files:
        raise ValueError("manifest.files does not match derived required continuous files")
    actual_entries = {p.name for p in out_dir.iterdir()}
    if actual_entries != (derived_files | {"manifest.json"}):
        raise ValueError(f"Unexpected directory entries in {out_dir}")
    for fname in sorted(derived_files):
        fpath = out_dir / fname
        if not fpath.is_file():
            raise ValueError(f"Missing sealed file: {fpath}")
        if _sha256_file(fpath) != manifest["files"][fname]:
            raise ValueError(f"SHA-256 mismatch on {fpath}")

    specs = pre.locked_t1_t2_arch_specs()[cap]
    re_stage: dict[str, Any] = {}
    replayed_ckpts = 0

    for task in tasks:
        fname = f"cont_{cap}_{task}.json"
        data = load_json_strict(out_dir / fname)
        if data.get("cap") != cap or data.get("task") != task:
            raise ValueError(f"{fname}: cap/task mismatch")

        val_cands = data.get("val_candidates")
        val_sel = data.get("val_selected")
        dec = data.get("deciding")
        if (
            not isinstance(val_cands, dict)
            or set(val_cands.keys()) != set(T1_T2_ARMS)
            or not isinstance(val_sel, dict)
            or set(val_sel.keys()) != set(T1_T2_ARMS)
            or not isinstance(dec, dict)
            or set(dec.keys()) != set(T1_T2_ARMS)
        ):
            raise ValueError(f"{fname}: missing arms in val_candidates/val_selected/deciding")

        l_val_re: dict[str, dict[str, Any]] = {}
        for arm in T1_T2_ARMS:
            expected_grid = [(a["arch_id"], a, lr) for a in specs[arm] for lr in pre.LRS]
            c_list = val_cands[arm]
            if not isinstance(c_list, list) or len(c_list) != len(expected_grid):
                raise ValueError(f"{fname}/{arm}: expected {len(expected_grid)} val_candidates")
            re_cands: list[dict[str, Any]] = []
            for cand, (exp_aid, exp_spec, exp_lr) in zip(c_list, expected_grid):
                if (
                    cand.get("arch_id") != exp_aid
                    or cand.get("spec") != exp_spec
                    or float(cand.get("lr")) != float(exp_lr)
                ):
                    raise ValueError(f"{fname}/{arm}: val candidate grid mismatch")
                vmetas = cand.get("val_train_metas", [])
                vevals = cand.get("val_seed_evals", [])
                if len(vmetas) != len(pre.VAL_SEEDS) or len(vevals) != len(pre.VAL_SEEDS):
                    raise ValueError(f"{fname}/{arm}/{exp_aid}: missing VAL_SEEDS evidence")
                for vm, ve, vseed in zip(vmetas, vevals, pre.VAL_SEEDS):
                    _verify_train_meta(
                        vm,
                        arm=arm,
                        cap=cap,
                        task=task,
                        arch_id=exp_aid,
                        spec=exp_spec,
                        lr=exp_lr,
                        seed=vseed,
                        steps=exp_cfg["steps"],
                        batch_size=exp_cfg["batch_size"],
                        label=f"{fname}/val/{arm}/{exp_aid}/{vseed}",
                    )
                    if ve.get("seed") != vseed or ve.get("eval_split") != "val":
                        raise ValueError(f"{fname}/val/{arm}: val_seed_evals seed/split mismatch")
                    if (
                        ve.get("n_eval") != exp_cfg["n_val"]
                        or ve.get("n_v2_ctrl") != exp_cfg["n_v2_ctrl"]
                    ):
                        raise ValueError(f"{fname}/val/{arm}: val n_eval/n_v2_ctrl mismatch")
                    for vkey in ("v2", "v2_SU2", "v2_SO3"):
                        if vkey in ve and ve[vkey]:
                            ve[vkey] = _unstringify_v2_cells(ve[vkey])
                re_c = _summarize_cont_val_candidate(arm, task, exp_spec, exp_lr, vmetas, vevals)
                _assert_close_nested(
                    _strip_val_cand_summary(re_c),
                    _strip_val_cand_summary(cand),
                    f"{fname}/val_cand/{arm}/{exp_aid}",
                    atol=1e-9,
                )
                re_cands.append(re_c)

            re_best = _strip_val_cand_summary(
                select_best_cont_config(re_cands, require_v2=(arm in L_ARMS))
            )
            _assert_close_nested(re_best, val_sel[arm], f"{fname}/val_selected/{arm}", atol=1e-9)
            _assert_close_nested(
                re_best, dec[arm]["selected_config"], f"{fname}/deciding_sel/{arm}", atol=1e-9
            )
            if arm in L_ARMS:
                l_val_re[arm] = re_best

        re_pre_l = select_primary_l_arm(l_val_re)
        if re_pre_l != data.get("preselected_l_arm"):
            raise ValueError(
                f"{fname}: recomputed preselected_l_arm={re_pre_l!r} != "
                f"{data.get('preselected_l_arm')!r}"
            )

        replayed_deciding: dict[str, Any] = {}
        for arm in T1_T2_ARMS:
            arm_d = dec[arm]
            if arm_d.get("seed_ids") != list(pre.DECIDING_SEEDS):
                raise ValueError(f"{fname}/{arm}: deciding seed_ids must equal DECIDING_SEEDS")
            tmetas = arm_d.get("train_metas", [])
            sevals = arm_d.get("seed_evals", [])
            if len(tmetas) != 8 or len(sevals) != 8:
                raise ValueError(f"{fname}/{arm}: must have 8 train_metas and 8 seed_evals")
            chosen = val_sel[arm]
            inc_v2 = arm in (L_ARMS + ("U", "R"))
            re_evals: list[dict[str, Any]] = []

            for dseed, tm, sev in zip(pre.DECIDING_SEEDS, tmetas, sevals):
                _verify_train_meta(
                    tm,
                    arm=arm,
                    cap=cap,
                    task=task,
                    arch_id=chosen["arch_id"],
                    spec=chosen["spec"],
                    lr=chosen["lr"],
                    seed=dseed,
                    steps=exp_cfg["steps"],
                    batch_size=exp_cfg["batch_size"],
                    label=f"{fname}/dec/{arm}/{dseed}",
                )
                for vkey in ("v2", "v2_SU2", "v2_SO3"):
                    if vkey in sev and sev[vkey]:
                        sev[vkey] = _unstringify_v2_cells(sev[vkey])
                ckpt_path = out_dir / f"{cap}_{task}_{arm}_{dseed}.pt"
                model = _load_and_check_ckpt(
                    ckpt_path,
                    arm,
                    cap,
                    task,
                    chosen["arch_id"],
                    chosen["spec"],
                    replay_device,
                    expect_nonfinite_params=bool(tm["nonfinite_params"]),
                )
                if task == "T1_SO2":
                    rev = evaluate_t1_model(
                        model,
                        dseed,
                        eval_split="test",
                        device=replay_device,
                        n_eval=exp_cfg["n_test"],
                        n_v2_ctrl=exp_cfg["n_v2_ctrl"],
                        include_v2=inc_v2,
                    )
                else:
                    rev = evaluate_t2_model(
                        model,
                        dseed,
                        eval_split="test",
                        device=replay_device,
                        n_eval=exp_cfg["n_test"],
                        n_v2_ctrl=exp_cfg["n_v2_ctrl"],
                        include_v2=inc_v2,
                    )
                _assert_close_nested(rev, sev, f"{fname}/replay/{arm}/{dseed}", atol=1e-4)
                re_evals.append(rev)
                replayed_ckpts += 1

            replayed_deciding[arm] = {
                "selected_config": chosen,
                "seed_ids": list(pre.DECIDING_SEEDS),
                "train_metas": tmetas,
                "seed_evals": re_evals,
            }

        re_v = _recompute_cont_verdicts(cap, task, replayed_deciding, re_pre_l)
        if re_v != data.get("verdicts"):
            raise ValueError(f"Recomputed continuous verdicts mismatch in {fname}")
        re_stage[task] = re_v

    if re_stage != manifest.get("verdicts"):
        raise ValueError("Manifest continuous verdicts mismatch")
    return {
        "verify_ok": True,
        "stage_type": "continuous",
        "cap": cap,
        "smoke": smoke,
        "verified_files": len(derived_files),
        "replayed_checkpoints": replayed_ckpts,
    }


def _verify_t3_v3_stage(
    out_dir: Path, manifest: dict[str, Any], replay_device: str
) -> dict[str, Any]:
    cap = manifest.get("cap")
    smoke = manifest.get("smoke")
    moduli = manifest.get("moduli")
    if cap not in CAPS_ORDER:
        raise ValueError(f"Invalid cap in manifest: {cap!r}")
    if not isinstance(smoke, bool):
        raise ValueError("manifest.smoke must be bool")
    if (
        not isinstance(moduli, list)
        or not moduli
        or len(set(moduli)) != len(moduli)
        or any(isinstance(m, bool) or m not in (8, 64, 512) for m in moduli)
    ):
        raise ValueError(f"Invalid T3 manifest.moduli: {moduli!r}")

    exp_cfg = _expected_t3_run_config(smoke)
    if manifest.get("run_config") != exp_cfg:
        raise ValueError("manifest.run_config does not match locked T3 settings")

    # Check JSON files first so any genuine val_bypass cell can be verified before ckpt inventory.
    expected_json_files = {f"t3_{cap}_Z{n_mod}.json" for n_mod in moduli}
    for jname in sorted(expected_json_files):
        if jname not in manifest["files"]:
            raise ValueError(f"Missing required T3 JSON in manifest.files: {jname}")
        jpath = out_dir / jname
        if not jpath.is_file():
            raise ValueError(f"Missing sealed T3 JSON file: {jpath}")
        if _sha256_file(jpath) != manifest["files"][jname]:
            raise ValueError(f"SHA-256 mismatch on {jpath}")

    z8 = pre.get_canonical_z8_splits()
    re_stage_t3: dict[str, Any] = {}
    derived_files: set[str] = set(expected_json_files)
    replayed_ckpts = 0

    for n_mod in moduli:
        task = f"T3_Z{n_mod}"
        fname = f"t3_{cap}_Z{n_mod}.json"
        n_val = int(exp_cfg["n_val_by_mod"][str(n_mod)])
        data = load_json_strict(out_dir / fname)
        if data.get("cap") != cap or data.get("n_mod") != n_mod:
            raise ValueError(f"{fname}: cap/n_mod mismatch")

        arm_sweeps = data.get("arm_sweeps")
        dec_ev = data.get("deciding_evidence")
        if (
            not isinstance(arm_sweeps, dict)
            or set(arm_sweeps.keys()) != set(T3_ARMS)
            or not isinstance(dec_ev, dict)
            or set(dec_ev.keys()) != set(T3_ARMS)
        ):
            raise ValueError(f"{fname}: missing arms in arm_sweeps/deciding_evidence")

        rebuilt_sweeps: dict[str, dict[int, dict[str, Any]]] = {}
        for arm in T3_ARMS:
            man_arm = pre.expected_t3_bit_manifest(cap, arm)
            sw_raw = pre.deserialize_v3_sweep(arm_sweeps[arm])
            if set(sw_raw.keys()) != set(pre.V3_BIT_SWEEP):
                raise ValueError(f"{fname}/{arm}: sweep bit keys mismatch")
            ev_arm = dec_ev[arm]
            expected_ev_keys = {str(b) for b in man_arm["required_bits"]}
            if not isinstance(ev_arm, dict) or set(ev_arm.keys()) != expected_ev_keys:
                raise ValueError(f"{fname}/{arm}: deciding_evidence bit keys mismatch")

            re_sw_arm: dict[int, dict[str, Any]] = {}
            for b in pre.V3_BIT_SWEEP:
                if b in man_arm["excluded_bits"]:
                    if sw_raw[b] != {"status": man_arm["excluded_bits"][b]}:
                        raise ValueError(f"{fname}/{arm}/b={b}: invalid excluded cell")
                    re_sw_arm[b] = {"status": man_arm["excluded_bits"][b]}
                    continue

                _, archs = pre.t3_v3_arch_specs(cap, arm, b)
                expected_grid = [(a["arch_id"], a, lr) for a in archs for lr in pre.LRS]
                ev_b = ev_arm[str(b)]
                c_list = ev_b.get("val_candidates", [])
                if len(c_list) != len(expected_grid):
                    raise ValueError(f"{fname}/{arm}/b={b}: expected 6 val_candidates")

                re_cands: list[dict[str, Any]] = []
                for cand, (exp_aid, exp_spec, exp_lr) in zip(c_list, expected_grid):
                    if (
                        cand.get("arch_id") != exp_aid
                        or cand.get("spec") != exp_spec
                        or float(cand.get("lr")) != float(exp_lr)
                    ):
                        raise ValueError(f"{fname}/{arm}/b={b}: val candidate grid mismatch")
                    vmetas = cand.get("val_train_metas", [])
                    vevals = cand.get("val_seed_evals", [])
                    if len(vmetas) != len(pre.VAL_SEEDS) or len(vevals) != len(pre.VAL_SEEDS):
                        raise ValueError(f"{fname}/{arm}/b={b}: missing VAL_SEEDS evidence")
                    for vm, ve, vseed in zip(vmetas, vevals, pre.VAL_SEEDS):
                        _verify_train_meta(
                            vm,
                            arm=arm,
                            cap=cap,
                            task=task,
                            arch_id=exp_aid,
                            spec=exp_spec,
                            lr=exp_lr,
                            seed=vseed,
                            steps=exp_cfg["steps"],
                            batch_size=exp_cfg["batch_size"],
                            label=f"{fname}/val/{arm}/b={b}/{exp_aid}/{vseed}",
                        )
                        if (
                            ve.get("seed") != vseed
                            or ve.get("eval_split") != "val"
                            or ve.get("depth") != 64
                            or ve.get("n_eval") != n_val
                        ):
                            raise ValueError(f"{fname}/val/{arm}/b={b}: val eval metadata mismatch")
                    re_c = _summarize_t3_val_candidate(
                        n_mod,
                        cap,
                        arm,
                        b,
                        exp_spec,
                        exp_lr,
                        vmetas,
                        vevals,
                        expected_n_val=n_val,
                    )
                    _assert_close_nested(
                        _strip_val_cand_summary(re_c),
                        _strip_val_cand_summary(cand),
                        f"{fname}/val_cand/{arm}/b={b}/{exp_aid}",
                        atol=1e-9,
                    )
                    re_cands.append(re_c)

                val_has_bypass = any(
                    bool(c.get("bypass_detected")) or bool(c.get("structural_bound_violation"))
                    for c in re_cands
                )
                if val_has_bypass:
                    any_st = any(bool(c.get("structural_bound_violation")) for c in re_cands)
                    any_v_nf = any(bool(c.get("nonfinite_detected")) for c in re_cands)
                    exp_sw = {
                        "status": "INVALID_BYPASS_DETECTED",
                        "bypass_detected": True,
                        "structural_bound_violation": any_st,
                        "nonfinite_detected": any_v_nf,
                        "val_bypass": True,
                        "seed_ids": list(pre.DECIDING_SEEDS),
                    }
                    if (
                        sw_raw[b] != exp_sw
                        or ev_b.get("status") != "INVALID_BYPASS_DETECTED"
                        or bool(ev_b.get("nonfinite_detected", False)) != any_v_nf
                    ):
                        raise ValueError(
                            f"{fname}/{arm}/b={b}: validation bypass not properly invalidated"
                        )
                    re_sw_arm[b] = exp_sw
                    continue
                if ev_b.get("status") == "INVALID_BYPASS_DETECTED":
                    raise ValueError(
                        f"{fname}/{arm}/b={b}: forged INVALID_BYPASS_DETECTED without val bypass"
                    )

                re_best = _strip_val_cand_summary(
                    select_best_t3_config(re_cands, n_mod=n_mod, cap=cap, arm=arm, bits=b)
                )
                _assert_close_nested(
                    re_best, ev_b.get("selected_config"), f"{fname}/sel/{arm}/b={b}", atol=1e-9
                )

                if ev_b.get("seed_ids") != list(pre.DECIDING_SEEDS):
                    raise ValueError(f"{fname}/{arm}/b={b}: deciding seed_ids mismatch")
                tmetas = ev_b.get("train_metas", [])
                sevals = ev_b.get("seed_evals", [])
                if len(tmetas) != 8 or len(sevals) != 8:
                    raise ValueError(f"{fname}/{arm}/b={b}: must have 8 train_metas and 8 evals")

                re_dec_evals: list[dict[str, Any]] = []
                for dseed, tm, sev in zip(pre.DECIDING_SEEDS, tmetas, sevals):
                    _verify_train_meta(
                        tm,
                        arm=arm,
                        cap=cap,
                        task=task,
                        arch_id=re_best["arch_id"],
                        spec=re_best["spec"],
                        lr=re_best["lr"],
                        seed=dseed,
                        steps=exp_cfg["steps"],
                        batch_size=exp_cfg["batch_size"],
                        label=f"{fname}/dec/{arm}/b={b}/{dseed}",
                    )
                    ckpt_name = f"{cap}_{task}_{arm}_b{b}_{dseed}.pt"
                    derived_files.add(ckpt_name)
                    if ckpt_name not in manifest["files"]:
                        raise ValueError(f"Missing required T3 checkpoint in manifest: {ckpt_name}")
                    ckpt_path = out_dir / ckpt_name
                    if not ckpt_path.is_file():
                        raise ValueError(f"Missing sealed T3 checkpoint: {ckpt_path}")
                    if _sha256_file(ckpt_path) != manifest["files"][ckpt_name]:
                        raise ValueError(f"SHA-256 mismatch on {ckpt_path}")
                    model = _load_and_check_ckpt(
                        ckpt_path,
                        arm,
                        cap,
                        task,
                        re_best["arch_id"],
                        re_best["spec"],
                        replay_device,
                        expect_nonfinite_params=bool(tm["nonfinite_params"]),
                    )
                    rev = evaluate_t3_all_depths(
                        model,
                        n_mod,
                        b,
                        dseed,
                        eval_split="test",
                        device=replay_device,
                        n_eval=exp_cfg["n_test"],
                        z8_canonical=z8,
                        cap=cap,
                        arm=arm,
                        arch_id=re_best["arch_id"],
                    )
                    _assert_close_nested(rev, sev, f"{fname}/replay/{arm}/b={b}/{dseed}", atol=1e-5)
                    re_dec_evals.append(rev)
                    replayed_ckpts += 1

                re_entry = _build_t3_sweep_entry(re_best, tmetas, re_dec_evals)
                if re_entry != sw_raw[b]:
                    raise ValueError(
                        f"{fname}/{arm}/b={b}: replayed sweep entry mismatches arm_sweeps"
                    )
                re_sw_arm[b] = re_entry
            rebuilt_sweeps[arm] = re_sw_arm

        re_v: dict[str, Any] = {}
        for i, a1 in enumerate(T3_ARMS):
            for a2 in T3_ARMS[i + 1 :]:
                re_v[f"{a1}_vs_{a2}"] = pre.evaluate_v3_sweep(
                    n_mod,
                    cap,
                    cap,
                    a1,
                    a2,
                    pre.DECIDING_SEEDS,
                    rebuilt_sweeps[a1],
                    rebuilt_sweeps[a2],
                )
        if re_v != data.get("verdicts"):
            raise ValueError(f"Recomputed T3 V3 verdicts mismatch in {fname}")
        re_stage_t3[f"Z_{n_mod}"] = re_v

    if set(manifest["files"].keys()) != derived_files:
        raise ValueError("manifest.files does not match derived required T3 files")
    actual_entries = {p.name for p in out_dir.iterdir()}
    if actual_entries != (derived_files | {"manifest.json"}):
        raise ValueError(f"Unexpected directory entries in {out_dir}")

    if re_stage_t3 != manifest.get("verdicts"):
        raise ValueError("Manifest T3 V3 verdicts mismatch")
    return {
        "verify_ok": True,
        "stage_type": "t3_v3",
        "cap": cap,
        "smoke": smoke,
        "verified_files": len(derived_files),
        "replayed_checkpoints": replayed_ckpts,
    }


def cmd_verify(out_dir: Path, *, replay_device: str = "cpu") -> dict[str, Any]:
    """Offline verifier: reject dup keys, derive files from scope, replay ckpts, recompute."""
    man_path = out_dir / "manifest.json"
    if not man_path.is_file():
        raise ValueError(f"Missing manifest.json in {out_dir}")
    manifest = load_json_strict(man_path)
    if not isinstance(manifest, dict):
        raise ValueError("manifest.json must contain a JSON object")
    if manifest.get("schema") != "slrn.ec7.stage_manifest.v2":
        raise ValueError(f"Unsupported manifest schema: {manifest.get('schema')!r}")
    if manifest.get("code_hashes") != _code_hashes():
        raise ValueError("Code hash mismatch against current slrn/ec7_*.py")
    if not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise ValueError("Manifest files map must be a non-empty object")
    if not isinstance(manifest.get("verdicts"), dict) or not manifest["verdicts"]:
        raise ValueError("Manifest verdicts map must be a non-empty object")

    stype = manifest.get("stage_type")
    if stype == "continuous":
        return _verify_continuous_stage(out_dir, manifest, replay_device)
    if stype == "t3_v3":
        return _verify_t3_v3_stage(out_dir, manifest, replay_device)
    raise ValueError(f"Unknown stage_type in manifest: {stype!r}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="I-035 (X5) Geometry Discriminator runner.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate-cpu")
    p_cal.add_argument("--seed", type=int, default=891701)
    p_cal.add_argument("--out", type=Path, default=None)

    p_proj = sub.add_parser("project")
    p_proj.add_argument("--device", type=str, default="cpu")
    p_proj.add_argument("--bench-steps", type=int, default=20)
    p_proj.add_argument("--eval-bench-n", type=int, default=256)
    p_proj.add_argument("--out", type=Path, default=None)

    p_cont = sub.add_parser("run-cont")
    p_cont.add_argument("--cap", type=str, default="C_mid", choices=CAPS_ORDER)
    p_cont.add_argument("--tasks", type=str, nargs="+", default=["T1_SO2", "T2_SU2"])
    p_cont.add_argument("--device", type=str, default="cpu")
    p_cont.add_argument("--smoke", action="store_true")
    p_cont.add_argument("--out", type=Path, required=True)

    p_t3 = sub.add_parser("run-t3")
    p_t3.add_argument("--cap", type=str, default="C_mid", choices=CAPS_ORDER)
    p_t3.add_argument("--moduli", type=int, nargs="+", default=[8, 64, 512])
    p_t3.add_argument("--device", type=str, default="cpu")
    p_t3.add_argument("--smoke", action="store_true")
    p_t3.add_argument("--out", type=Path, required=True)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--out", type=Path, required=True)
    p_ver.add_argument("--device", type=str, default="cpu")

    args = parser.parse_args(argv)
    if args.cmd == "calibrate-cpu":
        rep = cmd_calibrate_cpu(seed=args.seed)
        ok = bool(rep["calibration_ok"])
        out_p = args.out
    elif args.cmd == "project":
        rep = cmd_project(
            device=args.device, bench_steps=args.bench_steps, eval_bench_n=args.eval_bench_n
        )
        ok = True
        out_p = args.out
    elif args.cmd == "run-cont":
        rep = run_cont_stage(
            args.out, args.cap, tasks=tuple(args.tasks), device=args.device, smoke=args.smoke
        )
        ok = True
        out_p = None
    elif args.cmd == "run-t3":
        rep = run_t3_v3_stage(
            args.out, args.cap, moduli=tuple(args.moduli), device=args.device, smoke=args.smoke
        )
        ok = True
        out_p = None
    elif args.cmd == "verify":
        rep = cmd_verify(args.out, replay_device=args.device)
        ok = bool(rep["verify_ok"])
        out_p = None
    else:
        raise ValueError(f"Unknown subcommand: {args.cmd}")

    blob = json.dumps(rep, indent=2, sort_keys=True)
    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(blob + "\n")
    else:
        print(blob)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
