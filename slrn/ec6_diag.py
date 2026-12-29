"""CPU-only 4-part diagnostic for Exp E-C Phase D (I-034 / X4, e70b768).

Strictly train-family data only; zero edits to locked e70b768 run code paths.
Establishes no capability verdict and no rerun clearance (#6359, #6363).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from . import ec6

DIAG_PRIMARY_SEED: int = 891601
DIAG_CHECK_SEED: int = 891699
DIAG_PART3_ARM: str = "transformer-inducer"
CORE_NEURAL_ARMS: tuple[str, ...] = (
    "set-inducer",
    "transformer-inducer",
    "gru-inducer",
    "flat-mlp-inducer",
)
PART3_CHECKPOINTS: tuple[int, ...] = (
    1,
    500,
    1000,
    2000,
    4000,
    8000,
    12000,
    16000,
    20000,
    28000,
    40000,
)
PART3_REWEIGHT_CHECKPOINTS: tuple[int, ...] = (
    1,
    500,
    1000,
    2000,
    4000,
    8000,
    12000,
    16000,
    20000,
)
SMOKE_CHECKPOINTS: tuple[int, ...] = (1, 10, 20, 40)


def _assert_train_family_only(episodes: list[ec6.Episode]) -> None:
    """Enforce strict train-family-only data invariant across every episode."""
    for ep in episodes:
        if ep.family != "train":
            raise ValueError(f"Non-train episode forbidden in ec6_diag: family={ep.family!r}")


def _pool_prior_ce(targets: np.ndarray) -> float:
    """Cross-entropy of predicting the empirical 9-class marginal distribution."""
    counts = np.bincount(targets, minlength=ec6.N_STATES + 1).astype(np.float64)
    probs = counts / max(float(np.sum(counts)), 1.0)
    nz = probs > 0.0
    return float(-np.sum(probs[nz] * np.log(probs[nz])))


def _batch_metrics(
    logits: torch.Tensor, targets: torch.Tensor, pool_prior_probs: np.ndarray | None = None
) -> dict[str, Any]:
    """Compute pre-update argmax counts, 2x2 confusion, commit rate, forced 8-way acc, CE."""
    with torch.no_grad():
        loss = float(F.cross_entropy(logits, targets).item())
        preds = logits.argmax(dim=-1).cpu().numpy()
        tgt = targets.cpu().numpy()
        argmax_counts = np.bincount(preds, minlength=ec6.N_STATES + 1).tolist()
        tgt_counts = np.bincount(tgt, minlength=ec6.N_STATES + 1).tolist()

        is_det = tgt < ec6.ABSTAIN_CLASS
        pred_commit = preds < ec6.ABSTAIN_CLASS
        tp_commit = int(np.sum(is_det & pred_commit))
        fp_commit = int(np.sum((~is_det) & pred_commit))
        fn_abstain = int(np.sum(is_det & (~pred_commit)))
        tn_abstain = int(np.sum((~is_det) & (~pred_commit)))

        forced_8way = logits[:, : ec6.N_STATES].argmax(dim=-1).cpu().numpy()
        if int(np.sum(is_det)) > 0:
            forced_8way_acc = float(np.mean(forced_8way[is_det] == tgt[is_det]))
            det_exact_acc = float(np.mean(preds[is_det] == tgt[is_det]))
        else:
            forced_8way_acc = None
            det_exact_acc = None

        abstain_share = float(np.mean(~is_det))
        batch_prior_ce = _pool_prior_ce(tgt)
        if pool_prior_probs is not None:
            p_safe = np.clip(pool_prior_probs, 1e-12, 1.0)
            pool_prior_ce = float(np.mean(-np.log(p_safe[tgt])))
        else:
            pool_prior_ce = batch_prior_ce

        return {
            "loss": round(loss, 5),
            "acc": round(float(np.mean(preds == tgt)), 4),
            "abstain_share": round(abstain_share, 4),
            "commit_rate": round(float(np.mean(pred_commit)), 4),
            "abstain_pred_rate": round(float(np.mean(~pred_commit)), 4),
            "forced_8way_value_acc": (
                round(forced_8way_acc, 4) if forced_8way_acc is not None else None
            ),
            "det_exact_acc": round(det_exact_acc, 4) if det_exact_acc is not None else None,
            "argmax_counts": argmax_counts,
            "target_counts": tgt_counts,
            "confusion_2x2": {
                "tp_commit": tp_commit,
                "fp_commit": fp_commit,
                "fn_abstain": fn_abstain,
                "tn_abstain": tn_abstain,
            },
            "batch_prior_ce": round(batch_prior_ce, 5),
            "pool_prior_ce": round(pool_prior_ce, 5),
            "ce_minus_pool_prior": round(loss - pool_prior_ce, 5),
        }


def _eval_model_on_encoded(
    model: torch.nn.Module,
    obs_x: np.ndarray,
    obs_m: np.ndarray,
    q_x: np.ndarray,
    tgt: np.ndarray,
    pool_prior_probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate model on pre-encoded numpy tensors without modifying model mode."""
    was_train = model.training
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.from_numpy(obs_x),
            torch.from_numpy(obs_m),
            torch.from_numpy(q_x),
        )
        res = _batch_metrics(logits, torch.from_numpy(tgt), pool_prior_probs)
    if was_train:
        model.train()
    return res


def _build_fresh_train_check(
    seed: int,
    per_slice: int,
    *,
    slice_only: str | None = None,
) -> tuple[list[ec6.Episode], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build strictly train-family fresh check episodes (never touches test/val tables)."""
    rng = np.random.default_rng(seed * 73 + 91123)
    stats: dict[str, Any] = {}
    eps: list[ec6.Episode] = []
    if slice_only is not None:
        total = per_slice * 6
        for i in range(total):
            ep = ec6._gen_single_episode(slice_only, "train", rng, i % ec6.N_STATES, stats)
            eps.append(ep)
    else:
        for sname in ("depth0_direct", "d1_7of8", "d1_partial_line", "d1_partial_ambig"):
            for i in range(per_slice):
                ep = ec6._gen_single_episode(sname, "train", rng, i % ec6.N_STATES, stats)
                eps.append(ep)
        f_tw, a_tw, _ = ec6._sample_balanced_d2_twins(1, "train", per_slice, rng, stats)
        eps.extend(f_tw)
        eps.extend(a_tw)
    _assert_train_family_only(eps)
    return eps, ec6.encode_episodes(eps)


def _load_trace_file(path: Path) -> dict[int, dict[str, Any]]:
    """Load step -> record map from an ec6_run trace JSONL file."""
    out: dict[int, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        out[int(rec["step"])] = rec
    return out


# ---------------------------------------------------------------------------
# Part 1: Exact pool, index, and relabel-RNG replay + primary seed full log
# ---------------------------------------------------------------------------


def run_part1_replay(
    *,
    smoke: bool = False,
    trace_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replay exact pools/RNG draws across seeds + full 4k replay on primary seed.

    Returns (part1_report, replay_state) where replay_state holds the trained
    seed-891601 models, optimizers, pools, and RNG states for Part 3b & Part 4.
    """
    t0 = perf_counter()
    seeds = (DIAG_PRIMARY_SEED,) if smoke else ec6.SEEDS
    per_slice = ec6.SMOKE_POOL_PER_SLICE if smoke else ec6.TRAIN_POOL_PER_SLICE
    steps = 40 if smoke else ec6.TRAIN_STEPS
    batch_size = 16 if smoke else ec6.BATCH_SIZE
    trace_steps = {1, 20, steps} if smoke else ({1, steps} | set(range(400, steps + 1, 400)))

    # Part 1a: Exact RNG + pool + relabel replay across all seeds & both pool variants.
    streams: dict[str, Any] = {}
    cached_pools: dict[tuple[int, bool], list[ec6.Episode]] = {}
    for seed in seeds:
        for group_only in (False, True):
            pool, _ = ec6.generate_train_pool(seed, per_slice=per_slice, group_only=group_only)
            _assert_train_family_only(pool)
            if seed == DIAG_PRIMARY_SEED:
                cached_pools[(seed, group_only)] = pool
            pool_tgts = np.array([e.target for e in pool], dtype=np.int64)
            pool_prior = np.bincount(pool_tgts, minlength=ec6.N_STATES + 1).astype(np.float64)
            pool_prior /= float(len(pool))

            rng = np.random.default_rng(seed * 53 + 17001)
            n_pool = len(pool)
            step_rows: list[dict[str, Any]] = []
            for step in range(1, steps + 1):
                idxs = rng.integers(0, n_pool, size=batch_size)
                batch_eps = [ec6.relabel_episode(pool[int(k)], rng) for k in idxs]
                if step in trace_steps:
                    tgts = np.array([e.target for e in batch_eps], dtype=np.int64)
                    ab_share = float(np.mean(tgts == ec6.ABSTAIN_CLASS))
                    step_rows.append(
                        {
                            "step": step,
                            "abstain_share": round(ab_share, 4),
                            "batch_prior_ce": round(_pool_prior_ce(tgts), 5),
                            "target_counts": np.bincount(
                                tgts, minlength=ec6.N_STATES + 1
                            ).tolist(),
                        }
                    )

            tag = f"{seed}:{'group_only' if group_only else 'full'}"
            trace_diffs: dict[str, Any] = {}
            if trace_root is not None:
                arms_check = (
                    ("set-inducer-group-only",) if group_only else CORE_NEURAL_ARMS
                )
                for arm in arms_check:
                    slug = arm.replace("-", "_")
                    tr_path = trace_root / f"ec6-x4-{seed}-B6b-B" / f"{slug}_trace.jsonl"
                    if tr_path.is_file():
                        tr_map = _load_trace_file(tr_path)
                        diffs = []
                        for row in step_rows:
                            st = row["step"]
                            if st in tr_map:
                                diffs.append(
                                    {
                                        "step": st,
                                        "trace_acc": tr_map[st]["acc"],
                                        "replayed_abstain_share": row["abstain_share"],
                                        "abs_diff": round(
                                            abs(tr_map[st]["acc"] - row["abstain_share"]), 6
                                        ),
                                    }
                                )
                        trace_diffs[arm] = {
                            "n_compared": len(diffs),
                            "max_abs_diff": max((d["abs_diff"] for d in diffs), default=None),
                            "final_step": diffs[-1] if diffs else None,
                        }

            streams[tag] = {
                "seed": seed,
                "group_only": group_only,
                "pool_size": n_pool,
                "pool_abstain_share": round(float(pool_prior[ec6.ABSTAIN_CLASS]), 4),
                "pool_prior_ce": round(_pool_prior_ce(pool_tgts), 5),
                "final_step_abstain_share": step_rows[-1]["abstain_share"],
                "steps": step_rows,
                "trace_comparison": trace_diffs,
            }

    # Part 1b: Full CPU training replay on primary seed across all 5 neural arms.
    arm_replays: dict[str, Any] = {}
    replay_models: dict[str, torch.nn.Module] = {}
    replay_opts: dict[str, torch.optim.Optimizer] = {}
    replay_rngs: dict[str, np.random.Generator] = {}

    for arm in ec6.NEURAL_ARMS:
        group_only = arm == "set-inducer-group-only"
        pool = cached_pools[(DIAG_PRIMARY_SEED, group_only)]
        pool_tgts = np.array([e.target for e in pool], dtype=np.int64)
        pool_prior = np.bincount(pool_tgts, minlength=ec6.N_STATES + 1).astype(np.float64)
        pool_prior /= float(len(pool))

        model = ec6.build_inducer(arm, DIAG_PRIMARY_SEED, "cpu")
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        rng = np.random.default_rng(DIAG_PRIMARY_SEED * 53 + 17001)
        n_pool = len(pool)
        logs: list[dict[str, Any]] = []
        t_arm = perf_counter()

        for step in range(1, steps + 1):
            idxs = rng.integers(0, n_pool, size=batch_size)
            batch_eps = [ec6.relabel_episode(pool[int(k)], rng) for k in idxs]
            obs_x, obs_m, q_x, tgt = ec6.encode_episodes(batch_eps)
            tgt_t = torch.from_numpy(tgt)
            logits = model(
                torch.from_numpy(obs_x),
                torch.from_numpy(obs_m),
                torch.from_numpy(q_x),
            )
            if step in trace_steps:
                rec = _batch_metrics(logits, tgt_t, pool_prior)
                rec["step"] = step
                logs.append(rec)
            loss = F.cross_entropy(logits, tgt_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        arm_replays[arm] = {
            "seed": DIAG_PRIMARY_SEED,
            "steps": steps,
            "elapsed_s": round(perf_counter() - t_arm, 2),
            "final": logs[-1],
            "trace": logs,
        }
        replay_models[arm] = model
        replay_opts[arm] = opt
        replay_rngs[arm] = rng

    report = {
        "caveat": (
            "Matching old trace acc alone proves consistency only unless predictions were saved; "
            "part1b logs direct pre-update argmax counts and confusion on CPU replay."
        ),
        "elapsed_s": round(perf_counter() - t0, 2),
        "part1a_streams": streams,
        "part1b_primary_seed_replay": arm_replays,
    }
    state = {
        "pool_full": cached_pools[(DIAG_PRIMARY_SEED, False)],
        "pool_group": cached_pools[(DIAG_PRIMARY_SEED, True)],
        "models": replay_models,
        "opts": replay_opts,
        "rngs": replay_rngs,
        "completed_steps": steps,
        "batch_size": batch_size,
    }
    return report, state


# ---------------------------------------------------------------------------
# Part 2: Frozen 256-episode fit (tiny-16 -> frozen-256 -> relabel-256)
# ---------------------------------------------------------------------------


def _select_balanced_256(pool: list[ec6.Episode], target_n: int = 256) -> list[ec6.Episode]:
    """Deterministically pick balanced episodes across the 6 training slices."""
    by_slice: dict[str, list[ec6.Episode]] = {s: [] for s in ec6.SLICES_TRAIN}
    for ep in pool:
        by_slice[ep.slice_name].append(ep)
    base_k = target_n // len(ec6.SLICES_TRAIN)
    rem = target_n % len(ec6.SLICES_TRAIN)
    out: list[ec6.Episode] = []
    for i, sname in enumerate(ec6.SLICES_TRAIN):
        take = base_k + (1 if i < rem else 0)
        out.extend(by_slice[sname][:take])
    _assert_train_family_only(out)
    return out


def run_part2_overfit(
    pool_full: list[ec6.Episode],
    fresh_check_enc: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    smoke: bool = False,
) -> tuple[dict[str, Any], dict[str, torch.nn.Module]]:
    """Run 2a (tiny-16 fixed), 2b (frozen-256 fixed), and 2c (256 + relabeling)."""
    t0 = perf_counter()
    n_frozen = 48 if smoke else 256
    steps_tiny = 30 if smoke else 300
    steps_256 = 40 if smoke else 1200
    batch_size = 16 if smoke else ec6.BATCH_SIZE

    frozen_eps = _select_balanced_256(pool_full, target_n=n_frozen)
    fx_ox, fx_om, fx_qx, fx_tgt = ec6.encode_episodes(frozen_eps)
    t16_ox, t16_om, t16_qx, t16_tgt = fx_ox[:16], fx_om[:16], fx_qx[:16], fx_tgt[:16]
    ck_ox, ck_om, ck_qx, ck_tgt = fresh_check_enc

    results: dict[str, Any] = {}
    post_2b_models: dict[str, torch.nn.Module] = {}

    for arm in CORE_NEURAL_ARMS:
        t_arm = perf_counter()

        # 2a: Tiny-16 fixed encoding, no relabeling.
        m_tiny = ec6.build_inducer(arm, DIAG_PRIMARY_SEED, "cpu")
        m_tiny.train()
        opt_tiny = torch.optim.AdamW(m_tiny.parameters(), lr=3e-3, weight_decay=1e-4)
        ox_t, om_t = torch.from_numpy(t16_ox), torch.from_numpy(t16_om)
        qx_t, tg_t = torch.from_numpy(t16_qx), torch.from_numpy(t16_tgt)
        for _ in range(steps_tiny):
            loss = F.cross_entropy(m_tiny(ox_t, om_t, qx_t), tg_t)
            opt_tiny.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_tiny.parameters(), 1.0)
            opt_tiny.step()
        res_2a = {
            "train": _eval_model_on_encoded(m_tiny, t16_ox, t16_om, t16_qx, t16_tgt),
            "fresh_train_family": _eval_model_on_encoded(m_tiny, ck_ox, ck_om, ck_qx, ck_tgt),
        }

        # 2b: Frozen-256 fixed encoding, fixed order, fixed labels, no relabeling.
        m_256 = ec6.build_inducer(arm, DIAG_PRIMARY_SEED, "cpu")
        m_256.train()
        opt_256 = torch.optim.AdamW(m_256.parameters(), lr=3e-3, weight_decay=1e-4)
        rng_2b = np.random.default_rng(DIAG_PRIMARY_SEED * 59 + 22001)
        for _ in range(steps_256):
            idx = rng_2b.integers(0, n_frozen, size=batch_size)
            logits = m_256(
                torch.from_numpy(fx_ox[idx]),
                torch.from_numpy(fx_om[idx]),
                torch.from_numpy(fx_qx[idx]),
            )
            loss = F.cross_entropy(logits, torch.from_numpy(fx_tgt[idx]))
            opt_256.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_256.parameters(), 1.0)
            opt_256.step()
        res_2b = {
            "train": _eval_model_on_encoded(m_256, fx_ox, fx_om, fx_qx, fx_tgt),
            "fresh_train_family": _eval_model_on_encoded(m_256, ck_ox, ck_om, ck_qx, ck_tgt),
        }
        post_2b_models[arm] = m_256

        # 2c: Same 256-episode pool, fresh relabel_episode re-enabled every draw.
        m_rel = ec6.build_inducer(arm, DIAG_PRIMARY_SEED, "cpu")
        m_rel.train()
        opt_rel = torch.optim.AdamW(m_rel.parameters(), lr=3e-3, weight_decay=1e-4)
        rng_2c = np.random.default_rng(DIAG_PRIMARY_SEED * 59 + 22001)
        for _ in range(steps_256):
            idx = rng_2c.integers(0, n_frozen, size=batch_size)
            be = [ec6.relabel_episode(frozen_eps[int(k)], rng_2c) for k in idx]
            bx, bm, bq, bt = ec6.encode_episodes(be)
            logits = m_rel(torch.from_numpy(bx), torch.from_numpy(bm), torch.from_numpy(bq))
            loss = F.cross_entropy(logits, torch.from_numpy(bt))
            opt_rel.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_rel.parameters(), 1.0)
            opt_rel.step()
        res_2c = {
            "train_unrelabeled_snapshot": _eval_model_on_encoded(
                m_rel, fx_ox, fx_om, fx_qx, fx_tgt
            ),
            "fresh_train_family": _eval_model_on_encoded(m_rel, ck_ox, ck_om, ck_qx, ck_tgt),
        }

        results[arm] = {
            "elapsed_s": round(perf_counter() - t_arm, 2),
            "part2a_tiny16_fixed": res_2a,
            "part2b_frozen256_fixed": res_2b,
            "part2c_256_relabel_enabled": res_2c,
        }

    return {
        "caveat": "Failure at 256 alone does not establish a wiring bug.",
        "seed": DIAG_PRIMARY_SEED,
        "n_frozen": n_frozen,
        "steps_tiny16": steps_tiny,
        "steps_256": steps_256,
        "elapsed_s": round(perf_counter() - t0, 2),
        "arms": results,
    }, post_2b_models


# ---------------------------------------------------------------------------
# Part 3: d1_7of8 plain CE + 4k->40k exact continuation + separate reweight
# ---------------------------------------------------------------------------


def _eval_mixed_with_d1_7of8(
    model: torch.nn.Module,
    check_eps: list[ec6.Episode],
    check_enc: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, Any]:
    """Evaluate mixed check set overall AND isolate d1_7of8 slice exactness."""
    ox, om, qx, tgt = check_enc
    overall = _eval_model_on_encoded(model, ox, om, qx, tgt)
    d1_idx = np.array([i for i, e in enumerate(check_eps) if e.slice_name == "d1_7of8"])
    if d1_idx.size > 0:
        d1_res = _eval_model_on_encoded(model, ox[d1_idx], om[d1_idx], qx[d1_idx], tgt[d1_idx])
        overall["d1_7of8_exact_acc"] = d1_res["acc"]
        overall["d1_7of8_forced_8way_acc"] = d1_res["forced_8way_value_acc"]
        overall["d1_7of8_commit_rate"] = d1_res["commit_rate"]
    return overall


def run_part3_curves(
    replay_state: dict[str, Any],
    fresh_mix_eps: list[ec6.Episode],
    fresh_mix_enc: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    arm: str = DIAG_PART3_ARM,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run 3a (d1_7of8 plain CE 40k), 3b (exact 4k->40k), and 3c (reweight 20k)."""
    t0 = perf_counter()
    if arm not in CORE_NEURAL_ARMS:
        raise ValueError(f"Unsupported Part 3 arm: {arm}")

    total_steps = 40 if smoke else 40000
    reweight_steps = 40 if smoke else 20000
    ckpts_40k = set(SMOKE_CHECKPOINTS if smoke else PART3_CHECKPOINTS)
    ckpts_rw = set(SMOKE_CHECKPOINTS if smoke else PART3_REWEIGHT_CHECKPOINTS)
    batch_size = 16 if smoke else ec6.BATCH_SIZE
    d1_pool_n = 48 if smoke else 2400

    # 3a: d1_7of8 only, 100% determinate, balanced symbols, plain CE, fresh relabeling.
    t_3a = perf_counter()
    rng_gen = np.random.default_rng(DIAG_PRIMARY_SEED * 97 + 33001)
    stats_d1: dict[str, Any] = {}
    d1_pool = [
        ec6._gen_single_episode("d1_7of8", "train", rng_gen, i % ec6.N_STATES, stats_d1)
        for i in range(d1_pool_n)
    ]
    _assert_train_family_only(d1_pool)
    d1_tgts = np.array([e.target for e in d1_pool], dtype=np.int64)
    d1_counts = np.bincount(d1_tgts, minlength=ec6.N_STATES + 1).tolist()
    if d1_counts[ec6.ABSTAIN_CLASS] != 0:
        raise RuntimeError("d1_7of8 must be 100% determinate with zero abstain episodes")
    _, d1_check_enc = _build_fresh_train_check(
        DIAG_CHECK_SEED + 1, 8 if smoke else 85, slice_only="d1_7of8"
    )

    m_3a = ec6.build_inducer(arm, DIAG_PRIMARY_SEED, "cpu")
    m_3a.train()
    opt_3a = torch.optim.AdamW(m_3a.parameters(), lr=3e-3, weight_decay=1e-4)
    rng_3a = np.random.default_rng(DIAG_PRIMARY_SEED * 53 + 33001)
    curve_3a: list[dict[str, Any]] = []
    for step in range(1, total_steps + 1):
        idx = rng_3a.integers(0, len(d1_pool), size=batch_size)
        be = [ec6.relabel_episode(d1_pool[int(k)], rng_3a) for k in idx]
        bx, bm, bq, bt = ec6.encode_episodes(be)
        logits = m_3a(torch.from_numpy(bx), torch.from_numpy(bm), torch.from_numpy(bq))
        loss = F.cross_entropy(logits, torch.from_numpy(bt))
        if step in ckpts_40k:
            ev = _eval_model_on_encoded(m_3a, *d1_check_enc)
            curve_3a.append(
                {
                    "step": step,
                    "batch_loss": round(float(loss.item()), 5),
                    "fresh_d1_acc": ev["acc"],
                    "fresh_d1_forced_8way_acc": ev["forced_8way_value_acc"],
                    "fresh_d1_commit_rate": ev["commit_rate"],
                    "fresh_d1_loss": ev["loss"],
                }
            )
        opt_3a.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_3a.parameters(), 1.0)
        opt_3a.step()
    el_3a = round(perf_counter() - t_3a, 2)

    # 3b: Exact 4k -> 40k continuation of original mixture/augmentation/AdamW/plain-CE.
    t_3b = perf_counter()
    pool_full = replay_state["pool_full"]
    m_3b = replay_state["models"][arm]
    opt_3b = replay_state["opts"][arm]
    rng_3b = replay_state["rngs"][arm]
    start_step = int(replay_state["completed_steps"])
    m_3b.train()
    curve_3b: list[dict[str, Any]] = [
        {
            "step": start_step,
            "fresh_mixed": _eval_mixed_with_d1_7of8(m_3b, fresh_mix_eps, fresh_mix_enc),
        }
    ]
    # In smoke mode, continue another 40 steps past start_step so continuation is tested.
    end_step_3b = (start_step + 40) if smoke else total_steps
    ckpts_3b = ({start_step + 20, end_step_3b}) if smoke else ckpts_40k
    for step in range(start_step + 1, end_step_3b + 1):
        idx = rng_3b.integers(0, len(pool_full), size=batch_size)
        be = [ec6.relabel_episode(pool_full[int(k)], rng_3b) for k in idx]
        bx, bm, bq, bt = ec6.encode_episodes(be)
        logits = m_3b(torch.from_numpy(bx), torch.from_numpy(bm), torch.from_numpy(bq))
        loss = F.cross_entropy(logits, torch.from_numpy(bt))
        opt_3b.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_3b.parameters(), 1.0)
        opt_3b.step()
        if step in ckpts_3b:
            curve_3b.append(
                {
                    "step": step,
                    "batch_loss": round(float(loss.item()), 5),
                    "fresh_mixed": _eval_mixed_with_d1_7of8(m_3b, fresh_mix_eps, fresh_mix_enc),
                }
            )
    el_3b = round(perf_counter() - t_3b, 2)

    # 3c: Separate mixed-pool inverse-prior class reweighting (w_sym=1.0, w_abstain=0.25).
    t_3c = perf_counter()
    class_w = torch.tensor([1.0] * ec6.N_STATES + [0.25], dtype=torch.float32)
    m_3c = ec6.build_inducer(arm, DIAG_PRIMARY_SEED, "cpu")
    m_3c.train()
    opt_3c = torch.optim.AdamW(m_3c.parameters(), lr=3e-3, weight_decay=1e-4)
    rng_3c = np.random.default_rng(DIAG_PRIMARY_SEED * 53 + 17001)
    curve_3c: list[dict[str, Any]] = []
    for step in range(1, reweight_steps + 1):
        idx = rng_3c.integers(0, len(pool_full), size=batch_size)
        be = [ec6.relabel_episode(pool_full[int(k)], rng_3c) for k in idx]
        bx, bm, bq, bt = ec6.encode_episodes(be)
        logits = m_3c(torch.from_numpy(bx), torch.from_numpy(bm), torch.from_numpy(bq))
        loss = F.cross_entropy(logits, torch.from_numpy(bt), weight=class_w)
        if step in ckpts_rw:
            curve_3c.append(
                {
                    "step": step,
                    "weighted_batch_loss": round(float(loss.item()), 5),
                    "fresh_mixed": _eval_mixed_with_d1_7of8(m_3c, fresh_mix_eps, fresh_mix_enc),
                }
            )
        opt_3c.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_3c.parameters(), 1.0)
        opt_3c.step()
    el_3c = round(perf_counter() - t_3c, 2)

    return {
        "preselected_arm": arm,
        "preselected_seed": DIAG_PRIMARY_SEED,
        "elapsed_s": round(perf_counter() - t0, 2),
        "part3a_d1_7of8_plain_ce": {
            "pool_size": len(d1_pool),
            "pool_target_counts": d1_counts,
            "loss_type": "plain_ce_no_reweighting",
            "steps": total_steps,
            "elapsed_s": el_3a,
            "curve": curve_3a,
        },
        "part3b_exact_continuation_original_recipe": {
            "start_step": start_step,
            "end_step": end_step_3b,
            "elapsed_s": el_3b,
            "curve": curve_3b,
        },
        "part3c_mixed_inverse_prior_reweight_separate": {
            "class_weights": [1.0] * ec6.N_STATES + [0.25],
            "steps": reweight_steps,
            "elapsed_s": el_3c,
            "curve": curve_3c,
        },
    }


# ---------------------------------------------------------------------------
# Part 4: Wiring, order, zero/swap, gradients, matched pair, masked-padding
# ---------------------------------------------------------------------------


def _probe_single_model(
    arm: str,
    model: torch.nn.Module,
    obs_x: np.ndarray,
    obs_m: np.ndarray,
    q_x: np.ndarray,
    tgt: np.ndarray,
    pair_a_enc: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    pair_b_enc: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run all 6 wiring/sensitivity/gradient/negative-control probes on one model."""
    was_train = model.training
    model.eval()

    ox_t = torch.from_numpy(obs_x)
    om_t = torch.from_numpy(obs_m)
    qx_t = torch.from_numpy(q_x)
    tg_t = torch.from_numpy(tgt)

    with torch.no_grad():
        base_logits = model(ox_t, om_t, qx_t)
        base_arg = base_logits.argmax(dim=-1)

        # 1. Permute valid records WITH their masks (keep valid contiguous or scattered).
        ox_perm = obs_x.copy()
        om_perm = obs_m.copy()
        for i in range(obs_x.shape[0]):
            valid = np.flatnonzero(obs_m[i])
            if valid.size > 1:
                p = rng.permutation(valid)
                ox_perm[i, valid] = obs_x[i, p]
        perm_logits = model(torch.from_numpy(ox_perm), torch.from_numpy(om_perm), qx_t)
        perm_diff = (base_logits - perm_logits).abs()

        # 2. Zero observation outputs (channels 44..51) at fixed query & mask.
        ox_zero_y = obs_x.copy()
        ox_zero_y[:, :, 44:52] = 0.0
        zero_y_logits = model(torch.from_numpy(ox_zero_y), om_t, qx_t)
        zero_y_diff = (base_logits - zero_y_logits).abs()

        # 3. Swap observation values (y channels 44..51) across valid records at fixed query/mask.
        ox_swap_y = obs_x.copy()
        for i in range(obs_x.shape[0]):
            valid = np.flatnonzero(obs_m[i])
            if valid.size > 1:
                rolled = np.roll(valid, 1)
                ox_swap_y[i, valid, 44:52] = obs_x[i, rolled, 44:52]
        swap_y_logits = model(torch.from_numpy(ox_swap_y), om_t, qx_t)
        swap_y_diff = (base_logits - swap_y_logits).abs()

        # 4. Masked-padding negative control: perturb ~obs_mask slots with 10 * N(0, 1).
        ox_pad = obs_x.copy()
        pad_noise = rng.normal(0.0, 10.0, size=obs_x.shape).astype(np.float32)
        ox_pad[~obs_m] = pad_noise[~obs_m]
        pad_logits = model(torch.from_numpy(ox_pad), om_t, qx_t)
        pad_diff = (base_logits - pad_logits).abs()

        # 5. Target-changing matched pair (pair_cf_changed, train-family only).
        pa_ox, pa_om, pa_qx, pa_tg = pair_a_enc
        pb_ox, pb_om, pb_qx, pb_tg = pair_b_enc
        la = model(torch.from_numpy(pa_ox), torch.from_numpy(pa_om), torch.from_numpy(pa_qx))
        lb = model(torch.from_numpy(pb_ox), torch.from_numpy(pb_om), torch.from_numpy(pb_qx))
        pair_diff = (la - lb).abs()
        pair_flip = float((la.argmax(dim=-1) != lb.argmax(dim=-1)).float().mean().item())
        pair_tgt_diff_rate = float(np.mean(pa_tg != pb_tg))

    # 6. Observation input gradients on valid records vs masked padding.
    ox_req = ox_t.clone().detach().requires_grad_(True)
    logits_g = model(ox_req, om_t, qx_t)
    loss_g = F.cross_entropy(logits_g, tg_t)
    loss_g.backward()
    grad = ox_req.grad.detach()
    valid_grad_norm = float(grad[om_t].norm().item()) if bool(om_t.any()) else 0.0
    pad_grad_norm = float(grad[~om_t].norm().item()) if bool((~om_t).any()) else 0.0

    if was_train:
        model.train()

    return {
        "expected_order_invariant": arm == "set-inducer",
        "permute_valid_max_logit_diff": float(perm_diff.max().item()),
        "permute_valid_mean_logit_diff": float(perm_diff.mean().item()),
        "zero_outputs_max_logit_diff": float(zero_y_diff.max().item()),
        "zero_outputs_mean_logit_diff": float(zero_y_diff.mean().item()),
        "zero_outputs_argmax_flip_rate": float(
            (zero_y_logits.argmax(dim=-1) != base_arg).float().mean().item()
        ),
        "swap_values_max_logit_diff": float(swap_y_diff.max().item()),
        "swap_values_mean_logit_diff": float(swap_y_diff.mean().item()),
        "swap_values_argmax_flip_rate": float(
            (swap_y_logits.argmax(dim=-1) != base_arg).float().mean().item()
        ),
        "masked_padding_neg_ctrl_max_logit_diff": float(pad_diff.max().item()),
        "grad_norm_valid_obs": valid_grad_norm,
        "grad_norm_masked_padding": pad_grad_norm,
        "matched_pair_target_diff_rate": pair_tgt_diff_rate,
        "matched_pair_max_logit_diff": float(pair_diff.max().item()),
        "matched_pair_mean_logit_diff": float(pair_diff.mean().item()),
        "matched_pair_argmax_flip_rate": pair_flip,
    }


def run_part4_wiring(
    fresh_check_enc: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    post_2b_models: dict[str, torch.nn.Module],
    post_4k_models: dict[str, torch.nn.Module],
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run all 6 wiring & negative-control probes at init, post-256, and post-4k."""
    t0 = perf_counter()
    n_probe = 16 if smoke else 64
    n_pairs = 8 if smoke else 32
    ox, om, qx, tgt = (arr[:n_probe] for arr in fresh_check_enc)

    # Generate train-family-only target-changing matched pairs (pair_cf_changed).
    rng_pair = np.random.default_rng(DIAG_PRIMARY_SEED * 137 + 44001)
    pair_stats: dict[str, Any] = {}
    side_a_eps: list[ec6.Episode] = []
    side_b_eps: list[ec6.Episode] = []
    for i in range(n_pairs):
        pe = ec6._gen_pair_episode(
            "pair_cf_changed", "train", rng_pair, i % ec6.N_STATES, pair_stats
        )
        side_a_eps.extend(pe.side_a)
        side_b_eps.extend(pe.side_b)
    _assert_train_family_only(side_a_eps)
    _assert_train_family_only(side_b_eps)
    pair_a_enc = ec6.encode_episodes(side_a_eps)
    pair_b_enc = ec6.encode_episodes(side_b_eps)

    arms_out: dict[str, Any] = {}
    all_checks_ok = True
    for arm in CORE_NEURAL_ARMS:
        m_init = ec6.build_inducer(arm, DIAG_PRIMARY_SEED, "cpu")
        snapshots = {
            "init": m_init,
            "post_overfit_256": post_2b_models[arm],
            "post_4k_replay": post_4k_models[arm],
        }
        arm_snaps: dict[str, Any] = {}
        for snap_name, model in snapshots.items():
            rng_p = np.random.default_rng(DIAG_PRIMARY_SEED * 139 + 44009)
            res = _probe_single_model(
                arm, model, ox, om, qx, tgt, pair_a_enc, pair_b_enc, rng_p
            )
            arm_snaps[snap_name] = res
            if res["masked_padding_neg_ctrl_max_logit_diff"] >= 1e-4:
                all_checks_ok = False
            if res["grad_norm_masked_padding"] >= 1e-6:
                all_checks_ok = False
            if arm == "set-inducer" and res["permute_valid_max_logit_diff"] >= 1e-4:
                all_checks_ok = False
            if res["grad_norm_valid_obs"] <= 0.0:
                all_checks_ok = False
        arms_out[arm] = arm_snaps

    return {
        "wiring_invariants_ok": all_checks_ok,
        "n_probe_episodes": n_probe,
        "n_matched_pairs": n_pairs,
        "elapsed_s": round(perf_counter() - t0, 2),
        "arms": arms_out,
    }


def run_all_diagnostics(
    *,
    smoke: bool = False,
    part3_arm: str = DIAG_PART3_ARM,
    trace_root: Path | None = None,
) -> dict[str, Any]:
    """Execute all 4 CPU diagnostic parts on strictly train-family data."""
    t_start = perf_counter()
    fresh_mix_eps, fresh_mix_enc = _build_fresh_train_check(
        DIAG_CHECK_SEED, 8 if smoke else 85, slice_only=None
    )

    part1, replay_state = run_part1_replay(smoke=smoke, trace_root=trace_root)
    part2, post_2b_models = run_part2_overfit(
        replay_state["pool_full"], fresh_mix_enc, smoke=smoke
    )
    # Run Part 4 BEFORE Part 3b mutates replay_state['models'][part3_arm] past step 4k!
    part4 = run_part4_wiring(
        fresh_mix_enc, post_2b_models, replay_state["models"], smoke=smoke
    )
    part3 = run_part3_curves(
        replay_state, fresh_mix_eps, fresh_mix_enc, arm=part3_arm, smoke=smoke
    )

    return {
        "schema": "slrn.ec6.diag.v1",
        "device": "cpu",
        "smoke": bool(smoke),
        "data_scope": "train_family_only",
        "capability_verdict_claimed": False,
        "rerun_clearance_claimed": False,
        "total_elapsed_s": round(perf_counter() - t_start, 2),
        "part1_replay": part1,
        "part2_overfit": part2,
        "part3_curves": part3,
        "part4_wiring": part4,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="I-034 (X4) CPU-only 4-part diagnostic (train-family only)."
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--part3-arm", type=str, default=DIAG_PART3_ARM)
    parser.add_argument("--trace-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    rep = run_all_diagnostics(
        smoke=args.smoke,
        part3_arm=args.part3_arm,
        trace_root=args.trace_root,
    )
    blob = json.dumps(rep, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(blob + "\n")
    else:
        print(blob)


if __name__ == "__main__":
    main()
