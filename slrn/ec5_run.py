"""CLI runner, projector, frozen-analysis fallback, and verifier for E-C Phase C (I-033 / X1)."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import ec2, ec2_run, ec4, ec4_run, ec5

EVAL_MODES_FULL = (
    "gold-sym",
    "decoded-sym",
    "H-count",
    "H-count-zero-goal",
    "H-sem",
    "GRU-sem",
    "GRU-sem-exec-ceiling",
)
EVAL_MODES_FROZEN = ("gold-sym", "decoded-sym")
REACHABLE_GATE_PANELS = (
    "budget-ladder",
    "pair-same-path-diff-goal",
    "pair-same-goal-diff-path",
    "long-hit-16",
    "long-hit-32",
    "adv-goal-eq-start",
    "adv-midword-hit",
)


def sha256_file(path):
    return ec2_run.sha256_file(path)


def _code_hashes():
    return {
        "ec2_sha256": sha256_file(Path(ec2.__file__)),
        "ec4_sha256": sha256_file(Path(ec4.__file__)),
        "ec4_run_sha256": sha256_file(Path(ec4_run.__file__)),
        "ec5_sha256": sha256_file(Path(ec5.__file__)),
        "ec5_run_sha256": sha256_file(Path(__file__)),
    }


def eval_panels(seed, smoke):
    """Build all 10 deterministic unseen-algebra / held-out-goal X1 evaluation panels."""
    sn = ec5.SMOKE_STRATUM_N if smoke else ec5.STRATUM_N
    pn = ec5.SMOKE_PANEL_N if smoke else ec5.PANEL_N
    return {
        "budget-ladder": ("ladder", ec5.generate_budget_ladder_batch(seed, stratum_n=sn, k=20)),
        "pair-same-path-diff-goal": (
            "pair",
            ec5.generate_pair_same_path_diff_goal(seed, n_pairs=pn, k=20),
        ),
        "pair-same-goal-diff-path": (
            "pair",
            ec5.generate_pair_same_goal_diff_path(seed, n_pairs=pn, k=20),
        ),
        "long-hit-16": (
            "single",
            ec5.generate_exact_hit_panel(
                seed, 9914, n=pn, k=36, horizon=32, hit_lo=16, hit_hi=16, goal_pool=ec5.TEST_GOALS
            ),
        ),
        "long-hit-32": (
            "single",
            ec5.generate_exact_hit_panel(
                seed, 9915, n=pn, k=36, horizon=32, hit_lo=32, hit_hi=32, goal_pool=ec5.TEST_GOALS
            ),
        ),
        "adv-goal-eq-start": (
            "single",
            ec5.generate_exact_hit_panel(
                seed, 9917, n=pn, k=20, horizon=16, hit_lo=2, hit_hi=16, goal_pool=(0,)
            ),
        ),
        "adv-midword-hit": ("single", ec5.generate_midword_hit_panel(seed, n=pn, k=20)),
        "adv-unreachable-t16": (
            "unreach",
            ec5.generate_unreachable_panel(seed, 9918, n=pn, k=20, horizon=16),
        ),
        "adv-unreachable-t32": (
            "unreach",
            ec5.generate_unreachable_panel(seed, 9919, n=pn, k=36, horizon=32),
        ),
        "diag-seen-goals": (
            "diag",
            ec5.generate_exact_hit_panel(
                seed, 9920, n=pn, k=20, horizon=16, hit_lo=1, hit_hi=16, goal_pool=ec5.TRAIN_GOALS
            ),
        ),
    }


def _panel_max_t(pname):
    if pname in ("long-hit-16", "long-hit-32", "adv-unreachable-t32"):
        return 32
    return 16


def seed_plan(
    seed,
    core_arm,
    device,
    smoke,
    *,
    core_final_sha256,
    stage1_manifest_sha256=None,
    frozen_only=False,
):
    arm_meta = ec4.arm_metadata(core_arm)
    return {
        "stage": "ec5_x1_frozen_only" if frozen_only else "ec5_x1",
        "name": f"ec5-x1-{'frozen-' if frozen_only else ''}{seed}-{core_arm}",
        "seed": seed,
        "core_arm": core_arm,
        "core_arm_meta": arm_meta,
        "core_final_sha256": core_final_sha256,
        "stage1_manifest_sha256": stage1_manifest_sha256,
        "device": device,
        "smoke": smoke,
        "frozen_only": frozen_only,
        "train_goals": list(ec5.TRAIN_GOALS),
        "test_goals": list(ec5.TEST_GOALS),
        "trace_batches": ec5.SMOKE_TRACE_BATCHES if smoke else ec5.TRACE_BATCHES,
        "trace_batch_size": ec5.SMOKE_TRACE_BATCH_SIZE if smoke else ec5.TRACE_BATCH_SIZE,
        "head_steps": ec5.SMOKE_HEAD_STEPS if smoke else ec5.HEAD_STEPS,
        "head_batch": ec5.SMOKE_HEAD_BATCH if smoke else ec5.HEAD_BATCH,
        "gru_steps": ec5.SMOKE_GRU_STEPS if smoke else ec5.GRU_STEPS,
        "gru_batch": ec5.SMOKE_GRU_BATCH if smoke else ec5.GRU_BATCH,
        "h_sem_interaction_prior": (
            "learned scalar function/threshold of cosine similarity via MLP(2->8->1, 33 params) "
            "on [<h_t, g_lat>, ||h_t - g_lat||_2^2 = 2 - 2<h_t, g_lat>] with "
            "g_lat = normalize(core.state_embed(goal_oh))"
        ),
        **_code_hashes(),
    }


def _load_frozen_core(core_root, core_arm, seed, expected_sha256, device):
    ckpt = core_root / f"ec4-s2-{seed}-{core_arm}" / "final.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"missing Stage 2 core checkpoint: {ckpt}")
    if sha256_file(ckpt) != expected_sha256:
        raise ValueError(f"core final.pt SHA-256 mismatch: {ckpt}")
    model = ec4.build_model(core_arm, seed, device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def _eval_one_mode_on_panels(panels, core, mode, device, *, halt_head=None, gru_core=None):
    """Evaluate a single arm across all 10 panels; return metrics dict and raw arrays per panel."""
    use_core = gru_core if mode in ("GRU-sem", "GRU-sem-exec-ceiling") else core
    roll_mode = "decoded-sym" if mode == "GRU-sem-exec-ceiling" else mode
    use_head = halt_head if mode in ("H-sem", "H-count", "H-count-zero-goal") else None

    out_metrics = {}
    out_arrays = {}
    for pname, (kind, obj) in panels.items():
        if kind == "ladder":
            runs_by_t = {}
            arrs = {}
            for t_cap in ec5.BUDGET_CAPS:
                r = ec5.rollout_capped(
                    use_core, roll_mode, obj, device, max_reads_t=t_cap, halt_head=use_head
                )
                runs_by_t[t_cap] = r
                for k, v in r.items():
                    arrs[f"T{t_cap}_{k}"] = v
            out_metrics[pname] = ec5.score_budget_ladder(runs_by_t, obj)
            out_arrays[pname] = arrs
        elif kind == "pair":
            t_cap = _panel_max_t(pname)
            ra = ec5.rollout_capped(
                use_core, roll_mode, obj.side_a, device, max_reads_t=t_cap, halt_head=use_head
            )
            rb = ec5.rollout_capped(
                use_core, roll_mode, obj.side_b, device, max_reads_t=t_cap, halt_head=use_head
            )
            ma, fa = ec5.score_ec5_arrays(
                ra["stopped"],
                ra["stop_step"],
                ra["realized_reads"],
                ra["pred"],
                ra["addr"],
                obj.side_a,
                t_cap,
            )
            mb, fb = ec5.score_ec5_arrays(
                rb["stopped"],
                rb["stop_step"],
                rb["realized_reads"],
                rb["pred"],
                rb["addr"],
                obj.side_b,
                t_cap,
            )
            pj = int((fa["exact_joint"] & fb["exact_joint"]).sum())
            out_metrics[pname] = {
                "a": ma,
                "b": mb,
                "pair_exact_joint": pj,
                "n_pairs": ma["n"],
                "pass": ec5.pair_panel_pass(ma, mb, pj),
            }
            arrs = {}
            for k, v in ra.items():
                arrs[f"a_{k}"] = v
            for k, v in rb.items():
                arrs[f"b_{k}"] = v
            out_arrays[pname] = arrs
        else:
            t_cap = _panel_max_t(pname)
            r = ec5.rollout_capped(
                use_core, roll_mode, obj, device, max_reads_t=t_cap, halt_head=use_head
            )
            met, _ = ec5.score_ec5_arrays(
                r["stopped"], r["stop_step"], r["realized_reads"], r["pred"], r["addr"], obj, t_cap
            )
            out_metrics[pname] = met
            out_arrays[pname] = r
    return out_metrics, out_arrays


def _eval_hbit_zero_reachable(panels, core, device):
    """Run H-bit-zero sanity check across ALL 7 registered reachable panels (#6182)."""
    hbit_metrics = {}
    hbit_arrays = {}
    for pname in REACHABLE_GATE_PANELS:
        kind, obj = panels[pname]
        t_cap = _panel_max_t(pname)
        if kind == "ladder":
            r = ec5.rollout_capped(core, "H-bit-zero", obj, device, max_reads_t=16)
            met, _ = ec5.score_ec5_arrays(
                r["stopped"], r["stop_step"], r["realized_reads"], r["pred"], r["addr"], obj, 16
            )
            hbit_metrics[pname] = met
            hbit_arrays[pname] = {f"T16_{k}": v for k, v in r.items()}
        elif kind == "pair":
            ra = ec5.rollout_capped(core, "H-bit-zero", obj.side_a, device, max_reads_t=t_cap)
            rb = ec5.rollout_capped(core, "H-bit-zero", obj.side_b, device, max_reads_t=t_cap)
            ma, _ = ec5.score_ec5_arrays(
                ra["stopped"],
                ra["stop_step"],
                ra["realized_reads"],
                ra["pred"],
                ra["addr"],
                obj.side_a,
                t_cap,
            )
            mb, _ = ec5.score_ec5_arrays(
                rb["stopped"],
                rb["stop_step"],
                rb["realized_reads"],
                rb["pred"],
                rb["addr"],
                obj.side_b,
                t_cap,
            )
            hbit_metrics[pname] = {"a": ma, "b": mb, "n_stopped": ma["n_stopped"] + mb["n_stopped"]}
            arrs = {}
            for k, v in ra.items():
                arrs[f"a_{k}"] = v
            for k, v in rb.items():
                arrs[f"b_{k}"] = v
            hbit_arrays[pname] = arrs
        else:
            r = ec5.rollout_capped(core, "H-bit-zero", obj, device, max_reads_t=t_cap)
            met, _ = ec5.score_ec5_arrays(
                r["stopped"], r["stop_step"], r["realized_reads"], r["pred"], r["addr"], obj, t_cap
            )
            hbit_metrics[pname] = met
            hbit_arrays[pname] = r
    return hbit_metrics, hbit_arrays


def _save_panel_npz(out_dir, pname, kind, obj, arrays_by_mode):
    saved = {}
    if kind == "pair":
        for side_tag, side in (("a", obj.side_a), ("b", obj.side_b)):
            saved[f"gt_{side_tag}_goal"] = side.goal
            saved[f"gt_{side_tag}_first_hit"] = side.first_hit
            saved[f"gt_{side_tag}_route"] = side.route_gt.astype(np.int8)
    else:
        saved["gt_goal"] = obj.goal
        saved["gt_first_hit"] = obj.first_hit
        saved["gt_route"] = obj.route_gt.astype(np.int8)
        if obj.stratum is not None:
            saved["gt_stratum"] = obj.stratum
    for mode, arrs in arrays_by_mode.items():
        for k, v in arrs.items():
            saved[f"{mode}__{k}"] = v
    path = out_dir / f"{pname}.npz"
    np.savez_compressed(path, **saved)
    return path


def _score_seed_arm_gate(arm_metrics):
    """Evaluate all Phase C gate requirements for one seed and one arm."""
    ladder = arm_metrics["budget-ladder"]
    t16_ok = ec5.reachable_panel_pass(ladder["per_T"]["T16"])
    ladder_ok = bool(ladder["ladder_pass"] and t16_ok)
    p1_ok = bool(arm_metrics["pair-same-path-diff-goal"]["pass"])
    p2_ok = bool(arm_metrics["pair-same-goal-diff-path"]["pass"])
    l16_ok = ec5.reachable_panel_pass(arm_metrics["long-hit-16"])
    l32_ok = ec5.reachable_panel_pass(arm_metrics["long-hit-32"])
    g0_ok = ec5.reachable_panel_pass(arm_metrics["adv-goal-eq-start"])
    mw_ok = ec5.reachable_panel_pass(arm_metrics["adv-midword-hit"])
    unreach_ok = ec5.unreachable_panel_pass(
        arm_metrics["adv-unreachable-t16"], arm_metrics["adv-unreachable-t32"]
    )
    return {
        "budget_ladder_ok": ladder_ok,
        "pair_same_path_ok": p1_ok,
        "pair_same_goal_ok": p2_ok,
        "long_hit_16_ok": l16_ok,
        "long_hit_32_ok": l32_ok,
        "adv_goal_eq_start_ok": g0_ok,
        "adv_midword_hit_ok": mw_ok,
        "adv_unreachable_ok": unreach_ok,
        "seed_pass": bool(
            ladder_ok and p1_ok and p2_ok and l16_ok and l32_ok and g0_ok and mw_ok and unreach_ok
        ),
    }


def gold_sym_perfect_seed(gold_metrics):
    """Require strict 100.0% per-trial perfection across every panel, cap, and timeout (#6182)."""
    ladder = gold_metrics["budget-ladder"]
    if not ladder["reads_strictly_increasing"]:
        return False
    for t_cap in ec5.BUDGET_CAPS:
        m = ladder["per_T"][f"T{t_cap}"]
        if not (
            m["premature"] == 0
            and m["missed"] == 0
            and m["exact_joint"] == m["n_reachable_in_t"]
            and m["timeout_ok"] == m["n_unreachable_or_gt_t"]
            and m["unreachable_joint"] == m["n_unreachable_or_gt_t"]
        ):
            return False
    for tr in ladder["transitions"].values():
        if not (
            tr["low_exact_joint"] == 0
            and tr["low_premature"] == 0
            and tr["low_timeout_ok"] == tr["n_matched"]
            and tr["low_prefix_timeout_ok"] == tr["n_matched"]
            and tr["high_exact_joint"] == tr["n_matched"]
            and tr["high_premature"] == 0
            and tr["high_missed"] == 0
            and tr["retention_exact"]
        ):
            return False
    for pname in ("pair-same-path-diff-goal", "pair-same-goal-diff-path"):
        pm = gold_metrics[pname]
        if pm["pair_exact_joint"] != pm["n_pairs"]:
            return False
        for side in ("a", "b"):
            sm = pm[side]
            if sm["premature"] != 0 or sm["missed"] != 0 or sm["exact_joint"] != sm["n"]:
                return False
    for pname in (
        "long-hit-16",
        "long-hit-32",
        "adv-goal-eq-start",
        "adv-midword-hit",
        "diag-seen-goals",
    ):
        m = gold_metrics[pname]
        if m["premature"] != 0 or m["missed"] != 0 or m["exact_joint"] != m["n"]:
            return False
    for pname in ("adv-unreachable-t16", "adv-unreachable-t32"):
        m = gold_metrics[pname]
        if m["premature"] != 0 or m["timeout_ok"] != m["n"] or m["unreachable_joint"] != m["n"]:
            return False
    return True


def _check_finite_scalar_close(reported, recomputed, label, tol=1e-5):
    if isinstance(reported, bool) or not isinstance(reported, (int, float)):
        raise ValueError(f"non-numeric scalar in {label}")
    val = float(reported)
    ref = float(recomputed)
    if not (math.isfinite(val) and math.isfinite(ref)) or abs(val - ref) > tol:
        raise ValueError(f"scalar mismatch in {label}: {val} vs {ref}")


def _check_8x8_matrix_close(reported, recomputed, label, tol=1e-5):
    if not isinstance(reported, list) or len(reported) != 8:
        raise ValueError(f"bad 8x8 row count in {label}")
    for i in range(8):
        row = reported[i]
        if not isinstance(row, list) or len(row) != 8:
            raise ValueError(f"bad 8x8 col count in {label}[{i}]")
        for j in range(8):
            v = row[j]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"non-numeric entry in {label}[{i}][{j}]")
            fv = float(v)
            ref = float(recomputed[i][j])
            if not (math.isfinite(fv) and math.isfinite(ref)) or abs(fv - ref) > tol:
                raise ValueError(f"entry mismatch in {label}[{i}][{j}]: {fv} vs {ref}")


def _assert_sim_probe_close(recomputed, reported, label, tol=1e-5):
    if not isinstance(reported, dict):
        raise ValueError(f"sim probe is not a dict on {label}")
    _check_8x8_matrix_close(
        reported.get("similarity_8x8"),
        recomputed["similarity_8x8"],
        f"{label}.similarity_8x8",
        tol=tol,
    )
    for k in ("min_match_sim", "max_nonmatch_sim", "sim_margin"):
        _check_finite_scalar_close(reported.get(k), recomputed[k], f"{label}.{k}", tol=tol)
    if (recomputed["h_sem"] is None) != (reported.get("h_sem") is None):
        raise ValueError(f"sim probe h_sem presence mismatch on {label}")
    if recomputed["h_sem"] is not None:
        ah, eh = recomputed["h_sem"], reported["h_sem"]
        if not isinstance(eh, dict):
            raise ValueError(f"h_sem probe is not a dict on {label}")
        _check_8x8_matrix_close(
            eh.get("logits_8x8"),
            ah["logits_8x8"],
            f"{label}.h_sem.logits_8x8",
            tol=tol,
        )
        for k in ("min_match_logit", "max_nonmatch_logit", "logit_margin"):
            _check_finite_scalar_close(eh.get(k), ah[k], f"{label}.h_sem.{k}", tol=tol)
        for k in (
            "decisions_8x8",
            "match_acc",
            "nonmatch_reject",
            "train_goals_match_acc",
            "test_goals_match_acc",
            "exact_8x8",
        ):
            if eh.get(k) != ah[k]:
                raise ValueError(f"h_sem probe decision mismatch {label}.{k}")


def run_seed_cell(root, core_root, plan):
    out = root / plan["name"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    device = plan["device"]
    seed = plan["seed"]
    core_arm = plan["core_arm"]
    frozen_only = plan["frozen_only"]
    core = _load_frozen_core(core_root, core_arm, seed, plan["core_final_sha256"], device)

    file_hashes = {}
    timings = {
        "trace_extraction_s": 0.0,
        "h_sem_train_s": 0.0,
        "h_count_train_s": 0.0,
        "gru_train_s": 0.0,
    }
    trace_cache_digest = None
    gru_stream_digest = None
    h_sem = h_count = gru_model = None

    if not frozen_only:
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = perf_counter()
        cache, trace_cache_digest = ec5.extract_frozen_traces(
            core, seed, plan["trace_batches"], plan["trace_batch_size"], device
        )
        if device == "cuda":
            torch.cuda.synchronize()
        timings["trace_extraction_s"] = perf_counter() - t0

        torch.manual_seed(seed + 10001)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed + 10001)
        h_sem = ec5.SemanticHaltHead()
        t0 = perf_counter()
        with open(out / "h_sem_trace.jsonl", "w") as tf:
            ec5.fit_cached_head(
                h_sem,
                "H-sem",
                cache,
                seed,
                plan["head_steps"],
                plan["head_batch"],
                device,
                lambda row: tf.write(json.dumps(row, sort_keys=True) + "\n"),
            )
        if device == "cuda":
            torch.cuda.synchronize()
        timings["h_sem_train_s"] = perf_counter() - t0
        torch.save(h_sem.state_dict(), out / "h_sem.pt")
        file_hashes["h_sem.pt"] = sha256_file(out / "h_sem.pt")
        file_hashes["h_sem_trace.jsonl"] = sha256_file(out / "h_sem_trace.jsonl")

        torch.manual_seed(seed + 20001)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed + 20001)
        h_count = ec5.CountHaltHead()
        t0 = perf_counter()
        with open(out / "h_count_trace.jsonl", "w") as tf:
            ec5.fit_cached_head(
                h_count,
                "H-count",
                cache,
                seed,
                plan["head_steps"],
                plan["head_batch"],
                device,
                lambda row: tf.write(json.dumps(row, sort_keys=True) + "\n"),
            )
        if device == "cuda":
            torch.cuda.synchronize()
        timings["h_count_train_s"] = perf_counter() - t0
        torch.save(h_count.state_dict(), out / "h_count.pt")
        file_hashes["h_count.pt"] = sha256_file(out / "h_count.pt")
        file_hashes["h_count_trace.jsonl"] = sha256_file(out / "h_count_trace.jsonl")

        torch.manual_seed(seed + 30001)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed + 30001)
        gru_model = ec5.GRUSemCore(forced_start=plan["core_arm_meta"]["forced_start"])
        t0 = perf_counter()
        with open(out / "gru_sem_trace.jsonl", "w") as tf:
            gru_stream_digest = ec5.fit_gru_sem(
                gru_model,
                seed,
                plan["gru_steps"],
                plan["gru_batch"],
                device,
                lambda row: tf.write(json.dumps(row, sort_keys=True) + "\n"),
            )
        if device == "cuda":
            torch.cuda.synchronize()
        timings["gru_train_s"] = perf_counter() - t0
        torch.save(gru_model.state_dict(), out / "gru_sem.pt")
        file_hashes["gru_sem.pt"] = sha256_file(out / "gru_sem.pt")
        file_hashes["gru_sem_trace.jsonl"] = sha256_file(out / "gru_sem_trace.jsonl")

    if device == "cuda":
        torch.cuda.synchronize()
    t_eval = perf_counter()
    panels = eval_panels(seed, plan["smoke"])
    modes = EVAL_MODES_FROZEN if frozen_only else EVAL_MODES_FULL
    metrics_by_mode = {}
    arrays_by_panel = {pname: {} for pname in panels}
    for mode in modes:
        head = (
            h_sem
            if mode == "H-sem"
            else (h_count if mode in ("H-count", "H-count-zero-goal") else None)
        )
        m_dict, a_dict = _eval_one_mode_on_panels(
            panels, core, mode, device, halt_head=head, gru_core=gru_model
        )
        metrics_by_mode[mode] = m_dict
        for pname, arrs in a_dict.items():
            arrays_by_panel[pname][mode] = arrs

    hbit_metrics, hbit_arrays = _eval_hbit_zero_reachable(panels, core, device)
    for pname, arrs in hbit_arrays.items():
        arrays_by_panel[pname]["H-bit-zero"] = arrs

    sim_probe = ec5.probe_frozen_similarity_and_hsem(core, h_sem)

    for pname, (kind, obj) in panels.items():
        npz_path = _save_panel_npz(out, pname, kind, obj, arrays_by_panel[pname])
        file_hashes[npz_path.name] = sha256_file(npz_path)

    if device == "cuda":
        torch.cuda.synchronize()
    timings["eval_s"] = perf_counter() - t_eval

    gates_by_mode = {m: _score_seed_arm_gate(metrics_by_mode[m]) for m in modes}
    param_counts = {
        "frozen_core": sum(p.numel() for p in core.parameters()),
        "H-sem": 0 if h_sem is None else sum(p.numel() for p in h_sem.parameters()),
        "H-count": 0 if h_count is None else sum(p.numel() for p in h_count.parameters()),
        "GRU-sem": 0 if gru_model is None else sum(p.numel() for p in gru_model.parameters()),
    }
    report = {
        "plan": plan,
        "trace_cache_digest": trace_cache_digest,
        "gru_stream_digest": gru_stream_digest,
        "param_counts": param_counts,
        "timings": timings,
        "sim_probe_8x8": sim_probe,
        "h_bit_zero_reachable": hbit_metrics,
        "modes": metrics_by_mode,
        "gates": gates_by_mode,
        "files": file_hashes,
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def recount_seed_cell(out, core_root, plan):
    """Tamper-proof recount: hashes, streams, 8x8 probe, padding/truncation, and all metrics."""
    saved_plan = json.loads((out / "plan.json").read_text())
    if saved_plan != plan:
        raise ValueError(f"plan mismatch in {out}")
    report = json.loads((out / "report.json").read_text())
    if report.get("plan") != plan:
        raise ValueError(f"report plan mismatch in {out}")

    core = _load_frozen_core(
        core_root, plan["core_arm"], plan["seed"], plan["core_final_sha256"], "cpu"
    )

    panels = eval_panels(plan["seed"], plan["smoke"])
    frozen_only = plan["frozen_only"]
    modes = EVAL_MODES_FROZEN if frozen_only else EVAL_MODES_FULL
    expected_hashed = {f"{p}.npz" for p in panels}
    if not frozen_only:
        expected_hashed |= {
            "h_sem.pt",
            "h_sem_trace.jsonl",
            "h_count.pt",
            "h_count_trace.jsonl",
            "gru_sem.pt",
            "gru_sem_trace.jsonl",
        }
    if set(report["files"].keys()) != expected_hashed:
        raise ValueError(f"unexpected file hash set in {out}")
    if {p.name for p in out.iterdir()} != (expected_hashed | {"plan.json", "report.json"}):
        raise ValueError(f"unexpected directory entries in {out}")
    for fname, exp_sha in report["files"].items():
        if sha256_file(out / fname) != exp_sha:
            raise ValueError(f"file hash mismatch {out / fname}")

    h_sem_loaded = None
    if not frozen_only:
        exp_seals = [
            ec5.digest_ec5_batch(
                ec5.generate_training_d2_batch(
                    plan["seed"], s, size=plan["trace_batch_size"], k=12
                )
            )
            for s in range(plan["trace_batches"])
        ]
        if report["trace_cache_digest"] != hashlib.sha256(b"".join(exp_seals)).hexdigest():
            raise ValueError(f"trace_cache_digest mismatch in {out}")
        exp_gru_dig = ec5.expected_gru_stream_digest(
            plan["seed"], plan["gru_steps"], plan["gru_batch"]
        )
        if report["gru_stream_digest"] != exp_gru_dig:
            raise ValueError(f"gru_stream_digest mismatch in {out}")

        for tname, exp_step in (
            ("h_sem_trace.jsonl", plan["head_steps"]),
            ("h_count_trace.jsonl", plan["head_steps"]),
            ("gru_sem_trace.jsonl", plan["gru_steps"]),
        ):
            lines = [ln for ln in (out / tname).read_text().splitlines() if ln.strip()]
            exp_cadence = [
                s for s in range(1, exp_step + 1) if s == 1 or s % 200 == 0 or s == exp_step
            ]
            if [json.loads(ln)["step"] for ln in lines] != exp_cadence:
                raise ValueError(f"{tname} step cadence mismatch in {out}")
        exp_params = {
            "frozen_core": plan["core_arm_meta"]["params"],
            "H-sem": 33,
            "H-count": 233,
            "GRU-sem": 1053,
        }
        if report["param_counts"] != exp_params:
            raise ValueError(f"param_counts mismatch in {out}: {report['param_counts']}")
        h_sem_loaded = ec5.SemanticHaltHead()
        h_sem_loaded.load_state_dict(
            torch.load(out / "h_sem.pt", map_location="cpu", weights_only=True), strict=True
        )
        ec5.CountHaltHead().load_state_dict(
            torch.load(out / "h_count.pt", map_location="cpu", weights_only=True), strict=True
        )
        ec5.GRUSemCore(forced_start=plan["core_arm_meta"]["forced_start"]).load_state_dict(
            torch.load(out / "gru_sem.pt", map_location="cpu", weights_only=True), strict=True
        )
    else:
        if report["trace_cache_digest"] is not None or report["gru_stream_digest"] is not None:
            raise ValueError(f"unexpected training digests in frozen-only {out}")

    re_sim_probe = ec5.probe_frozen_similarity_and_hsem(core, h_sem_loaded)
    _assert_sim_probe_close(re_sim_probe, report["sim_probe_8x8"], str(out))

    recomputed_modes = {m: {} for m in modes}
    recomputed_hbit = {}
    for pname, (kind, obj) in panels.items():
        with np.load(out / f"{pname}.npz") as z:
            if kind == "pair":
                for stag, side in (("a", obj.side_a), ("b", obj.side_b)):
                    ec2_run._check_gt_array(z[f"gt_{stag}_goal"], side.goal, f"{pname} {stag} goal")
                    ec2_run._check_gt_array(
                        z[f"gt_{stag}_first_hit"], side.first_hit, f"{pname} {stag} first_hit"
                    )
                    ec2_run._check_gt_array(
                        z[f"gt_{stag}_route"], side.route_gt, f"{pname} {stag} route"
                    )
            else:
                ec2_run._check_gt_array(z["gt_goal"], obj.goal, f"{pname} goal")
                ec2_run._check_gt_array(z["gt_first_hit"], obj.first_hit, f"{pname} first_hit")
                ec2_run._check_gt_array(z["gt_route"], obj.route_gt, f"{pname} route")

            for mode in modes:
                if kind == "ladder":
                    runs_by_t = {}
                    for t_cap in ec5.BUDGET_CAPS:
                        runs_by_t[t_cap] = {
                            k: z[f"{mode}__T{t_cap}_{k}"]
                            for k in ("stopped", "stop_step", "realized_reads", "pred", "addr")
                        }
                    re_m = ec5.score_budget_ladder(runs_by_t, obj)
                elif kind == "pair":
                    t_cap = _panel_max_t(pname)
                    ma, fa = ec5.score_ec5_arrays(
                        z[f"{mode}__a_stopped"],
                        z[f"{mode}__a_stop_step"],
                        z[f"{mode}__a_realized_reads"],
                        z[f"{mode}__a_pred"],
                        z[f"{mode}__a_addr"],
                        obj.side_a,
                        t_cap,
                    )
                    mb, fb = ec5.score_ec5_arrays(
                        z[f"{mode}__b_stopped"],
                        z[f"{mode}__b_stop_step"],
                        z[f"{mode}__b_realized_reads"],
                        z[f"{mode}__b_pred"],
                        z[f"{mode}__b_addr"],
                        obj.side_b,
                        t_cap,
                    )
                    pj = int((fa["exact_joint"] & fb["exact_joint"]).sum())
                    re_m = {
                        "a": ma,
                        "b": mb,
                        "pair_exact_joint": pj,
                        "n_pairs": ma["n"],
                        "pass": ec5.pair_panel_pass(ma, mb, pj),
                    }
                else:
                    t_cap = _panel_max_t(pname)
                    re_m, _ = ec5.score_ec5_arrays(
                        z[f"{mode}__stopped"],
                        z[f"{mode}__stop_step"],
                        z[f"{mode}__realized_reads"],
                        z[f"{mode}__pred"],
                        z[f"{mode}__addr"],
                        obj,
                        t_cap,
                    )
                if report["modes"][mode][pname] != re_m:
                    raise ValueError(f"recomputed metrics mismatch on {out} {mode} {pname}")
                recomputed_modes[mode][pname] = re_m

            if pname in REACHABLE_GATE_PANELS:
                t_cap = _panel_max_t(pname)
                if kind == "ladder":
                    re_hb, _ = ec5.score_ec5_arrays(
                        z["H-bit-zero__T16_stopped"],
                        z["H-bit-zero__T16_stop_step"],
                        z["H-bit-zero__T16_realized_reads"],
                        z["H-bit-zero__T16_pred"],
                        z["H-bit-zero__T16_addr"],
                        obj,
                        16,
                    )
                elif kind == "pair":
                    ma, _ = ec5.score_ec5_arrays(
                        z["H-bit-zero__a_stopped"],
                        z["H-bit-zero__a_stop_step"],
                        z["H-bit-zero__a_realized_reads"],
                        z["H-bit-zero__a_pred"],
                        z["H-bit-zero__a_addr"],
                        obj.side_a,
                        t_cap,
                    )
                    mb, _ = ec5.score_ec5_arrays(
                        z["H-bit-zero__b_stopped"],
                        z["H-bit-zero__b_stop_step"],
                        z["H-bit-zero__b_realized_reads"],
                        z["H-bit-zero__b_pred"],
                        z["H-bit-zero__b_addr"],
                        obj.side_b,
                        t_cap,
                    )
                    re_hb = {"a": ma, "b": mb, "n_stopped": ma["n_stopped"] + mb["n_stopped"]}
                else:
                    re_hb, _ = ec5.score_ec5_arrays(
                        z["H-bit-zero__stopped"],
                        z["H-bit-zero__stop_step"],
                        z["H-bit-zero__realized_reads"],
                        z["H-bit-zero__pred"],
                        z["H-bit-zero__addr"],
                        obj,
                        t_cap,
                    )
                if report["h_bit_zero_reachable"][pname] != re_hb:
                    raise ValueError(f"recomputed H-bit-zero mismatch in {out} {pname}")
                recomputed_hbit[pname] = re_hb

    recomputed_gates = {m: _score_seed_arm_gate(recomputed_modes[m]) for m in modes}
    if report["gates"] != recomputed_gates:
        raise ValueError(f"recomputed gates mismatch in {out}")

    gold_perf = gold_sym_perfect_seed(recomputed_modes["gold-sym"])
    hbit_zero_all_ok = all(recomputed_hbit[p]["n_stopped"] == 0 for p in REACHABLE_GATE_PANELS)
    return {
        "name": plan["name"],
        "seed": plan["seed"],
        "core_arm": plan["core_arm"],
        "report_sha256": sha256_file(out / "report.json"),
        "param_counts": report["param_counts"],
        "sim_probe_8x8": re_sim_probe,
        "gold_sym_perfect": gold_perf,
        "h_bit_zero_all_reachable_zero_stops": hbit_zero_all_ok,
        "h_bit_zero_reachable": recomputed_hbit,
        "modes": recomputed_modes,
        "gates": recomputed_gates,
    }


def aggregate_decision(rows, *, frozen_only=False):
    """Enforce strict control validity and separate threshold_pass from phase_c_valid_pass."""
    modes = EVAL_MODES_FROZEN if frozen_only else EVAL_MODES_FULL
    gold_perfect_all = len(rows) > 0 and all(
        gold_sym_perfect_seed(r["modes"]["gold-sym"]) for r in rows
    )
    hbit_zero_all = len(rows) > 0 and all(
        all(r["h_bit_zero_reachable"][p]["n_stopped"] == 0 for p in REACHABLE_GATE_PANELS)
        for r in rows
    )
    if frozen_only:
        h_count_pair_pass = []
        h_count_unreach_pass = []
        h_count_fails_controls = True
    else:
        h_count_pair_pass = [r["seed"] for r in rows if r["gates"]["H-count"]["pair_same_path_ok"]]
        h_count_unreach_pass = [
            r["seed"] for r in rows if r["gates"]["H-count"]["adv_unreachable_ok"]
        ]
        # Explicitly gate H-count on BOTH named controls at the registered <7/8 threshold (#6182).
        h_count_fails_controls = (len(h_count_pair_pass) < 7) and (len(h_count_unreach_pass) < 7)

    run_valid = bool(gold_perfect_all and hbit_zero_all and h_count_fails_controls)

    arms_out = {}
    for mode in modes:
        pass_seeds = [r["seed"] for r in rows if r["gates"][mode]["seed_pass"]]
        thresh_ok = len(pass_seeds) >= 7
        arms_out[mode] = {
            "n_seeds": len(rows),
            "pass_seeds": pass_seeds,
            "n_pass": len(pass_seeds),
            "threshold_pass": thresh_ok,
            "phase_c_valid_pass": bool(run_valid and thresh_ok),
        }
    return {
        "frozen_only": frozen_only,
        "run_valid": run_valid,
        "controls": {
            "gold_sym_perfect_all_trials": gold_perfect_all,
            "h_bit_zero_all_reachable_zero_stops": hbit_zero_all,
            "h_count_pair_same_path_pass_seeds": h_count_pair_pass,
            "h_count_adv_unreachable_pass_seeds": h_count_unreach_pass,
            "h_count_fails_named_controls": h_count_fails_controls,
        },
        "arms": arms_out,
    }


def project_cost(device, steps=20, core_arm="B6b-B"):
    """Report itemized on-device cost lines (incl. expanded H-bit + verify overhead); no cap."""
    if core_arm == ec4.GRU_CONTROL:
        raise ValueError("I-033 frozen core must be a linear EC4 arm, not gru-cayley-B")
    ec4.parse_arm(core_arm)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    core = ec4.build_model(core_arm, 891601, device).eval()
    for p in core.parameters():
        p.requires_grad_(False)

    # 1. Frozen trace extraction (scale measured batches to 256 batches x 8 seeds).
    n_probe_b = 4
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    cache, _ = ec5.extract_frozen_traces(core, 891601, n_probe_b, ec5.TRACE_BATCH_SIZE, device)
    if device == "cuda":
        torch.cuda.synchronize()
    ext_1seed_s = (perf_counter() - t0) * (ec5.TRACE_BATCHES / n_probe_b)
    ext_8_min = 8.0 * ext_1seed_s / 60.0

    # 2. Cached head training (H-sem + H-count, 2,000 steps each x 8 seeds).
    h_sem = ec5.SemanticHaltHead()
    h_cnt = ec5.CountHaltHead()
    ec5.fit_cached_head(h_sem, "H-sem", cache, 891601, 2, ec5.HEAD_BATCH, device, lambda _: None)
    ec5.fit_cached_head(h_cnt, "H-count", cache, 891601, 2, ec5.HEAD_BATCH, device, lambda _: None)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    ec5.fit_cached_head(
        h_sem, "H-sem", cache, 891601, steps, ec5.HEAD_BATCH, device, lambda _: None
    )
    if device == "cuda":
        torch.cuda.synchronize()
    hsem_1seed_s = (perf_counter() - t0) * (ec5.HEAD_STEPS / steps)

    t0 = perf_counter()
    ec5.fit_cached_head(
        h_cnt, "H-count", cache, 891601, steps, ec5.HEAD_BATCH, device, lambda _: None
    )
    if device == "cuda":
        torch.cuda.synchronize()
    hcnt_1seed_s = (perf_counter() - t0) * (ec5.HEAD_STEPS / steps)
    heads_8_min = 8.0 * (hsem_1seed_s + hcnt_1seed_s) / 60.0

    # 3. GRU-sem end-to-end training (12,000 steps x 8 seeds, 20% pre-answer / 80% post-answer).
    forced = ec4.arm_metadata(core_arm)["forced_start"]
    gru = ec5.GRUSemCore(forced_start=forced).to(device)
    opt = ec2.optimizer(gru)

    def _time_gru_phase(start_i, n_s):
        if device == "cuda":
            torch.cuda.synchronize()
        ts = perf_counter()
        for j in range(n_s):
            idx = start_i + j
            b = ec5.generate_training_d2_batch(891601, idx, size=ec5.GRU_BATCH, k=12)
            ec5.digest_ec5_batch(b)
            ec5.gru_sem_train_step(gru, opt, b, idx, ec5.GRU_STEPS, device)
        if device == "cuda":
            torch.cuda.synchronize()
        return perf_counter() - ts

    _time_gru_phase(0, 2)
    _time_gru_phase(ec5.GRU_STEPS // 5, 2)
    dt_g1 = _time_gru_phase(10, steps)
    dt_g2 = _time_gru_phase(ec5.GRU_STEPS // 5 + 10, steps)
    gru_1seed_s = (2400 * dt_g1 + 9600 * dt_g2) / steps
    gru_8_min = 8.0 * gru_1seed_s / 60.0

    # 4. Long evaluation across all 10 panels & all 7 modes + expanded H-bit-zero + 8x8 probe.
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    panels = eval_panels(891601, smoke=False)
    arr_by_p = {p: {} for p in panels}
    for mode in EVAL_MODES_FULL:
        hd = (
            h_sem
            if mode == "H-sem"
            else (h_cnt if mode in ("H-count", "H-count-zero-goal") else None)
        )
        _, a_d = _eval_one_mode_on_panels(
            panels, core, mode, device, halt_head=hd, gru_core=gru
        )
        for p, arrs in a_d.items():
            arr_by_p[p][mode] = arrs
    _, hb_arrs = _eval_hbit_zero_reachable(panels, core, device)
    for p, arrs in hb_arrs.items():
        arr_by_p[p]["H-bit-zero"] = arrs
    ec5.probe_frozen_similarity_and_hsem(core, h_sem)
    with tempfile.TemporaryDirectory() as td:
        for p, (kind, obj) in panels.items():
            npz = _save_panel_npz(Path(td), p, kind, obj, arr_by_p[p])
            sha256_file(npz)
    if device == "cuda":
        torch.cuda.synchronize()
    eval_1seed_s = perf_counter() - t0
    eval_8_min = 8.0 * eval_1seed_s / 60.0

    # 5. Per-seed recount overhead (run performs 1 recount/seed; standalone verify performs a 2nd).
    t0 = perf_counter()
    for idx in range(steps):
        ec5.digest_ec5_batch(
            ec5.generate_training_d2_batch(891601, idx, size=ec5.TRACE_BATCH_SIZE, k=12)
        )
    trace_hash_1seed_s = (perf_counter() - t0) * (ec5.TRACE_BATCHES / steps)
    t0 = perf_counter()
    for idx in range(steps):
        ec5.digest_ec5_batch(ec5.generate_training_d2_batch(891601, idx, size=ec5.GRU_BATCH, k=12))
    gru_hash_1seed_s = (perf_counter() - t0) * (ec5.GRU_STEPS / steps)
    recount_stream_hash_1seed_s = trace_hash_1seed_s + gru_hash_1seed_s
    recount_io_score_allowance_s = 0.5
    recount_1seed_s = recount_stream_hash_1seed_s + recount_io_score_allowance_s
    recount_8_min = 8.0 * recount_1seed_s / 60.0

    # `run` does 1st recount/seed; standalone `verify` adds 2nd recount/seed.
    run_internal_recount_min = recount_8_min
    standalone_verify_recount_min = recount_8_min
    total_run_min = ext_8_min + heads_8_min + gru_8_min + eval_8_min + run_internal_recount_min
    total_run_plus_verify_min = total_run_min + standalone_verify_recount_min
    return {
        "device": device,
        "core_arm": core_arm,
        "is_projection": True,
        "reporting_only_no_cap": True,
        "n_seeds": len(ec5.SEEDS),
        "cost_lines_8_seeds_min": {
            "trace_extraction_min": round(ext_8_min, 2),
            "head_training_min": round(heads_8_min, 2),
            "gru_training_min": round(gru_8_min, 2),
            "long_eval_min": round(eval_8_min, 2),
            "run_internal_recount_min": round(run_internal_recount_min, 2),
            "standalone_verify_recount_min": round(standalone_verify_recount_min, 2),
            "projected_run_total_min": round(total_run_min, 2),
            "projected_run_plus_verify_min": round(total_run_plus_verify_min, 2),
        },
        "per_seed_s": {
            "trace_extraction_s": round(ext_1seed_s, 2),
            "h_sem_train_s": round(hsem_1seed_s, 2),
            "h_count_train_s": round(hcnt_1seed_s, 2),
            "gru_train_s": round(gru_1seed_s, 2),
            "long_eval_s": round(eval_1seed_s, 2),
            "recount_stream_hash_s": round(recount_stream_hash_1seed_s, 2),
            "recount_io_score_allowance_s": recount_io_score_allowance_s,
            "recount_total_s": round(recount_1seed_s, 2),
        },
        "projection_notes": {
            "recount_io_score_allowance_s": (
                "fixed 0.5 s/seed allowance for checkpoint load, 8x8 probe, and NPZ rescoring"
            ),
            "recount_accounting": (
                "run includes 1st recount/seed (run_internal_recount_min); "
                "standalone verify adds 2nd recount/seed (standalone_verify_recount_min)"
            ),
            "excluded_overhead": (
                "one-time _verify_core_eligibility Stage 2/Stage 1 manifest verification "
                "per CLI invocation is excluded"
            ),
        },
    }


def _verify_core_eligibility(core_root, core_arm, stage1_root, device, *, smoke, frozen_only):
    """Require Stage 2 >=7/8 pass (bound to single Stage 1 manifest) before non-smoke training."""
    if core_arm == ec4.GRU_CONTROL:
        raise ValueError("I-033 frozen core must be a linear EC4 arm, not gru-cayley-B")
    ec4.parse_arm(core_arm)
    if smoke or frozen_only:
        seeds = ec5.SEEDS[:2] if smoke else ec5.SEEDS
        shas = {}
        for s in seeds:
            ckpt = core_root / f"ec4-s2-{s}-{core_arm}" / "final.pt"
            if not ckpt.is_file():
                raise ValueError(f"missing core checkpoint {ckpt}")
            shas[s] = sha256_file(ckpt)
        return shas, None

    if stage1_root is None:
        raise ValueError(
            "non-smoke I-033 run/verify requires --stage1-root to verify Stage 2 >=7/8 eligibility"
        )
    elig = ec4_run.verify_stage2_parity_eligibility(
        core_root, (core_arm,), device, smoke=False, stage1_root=stage1_root
    )
    shas = {s: elig["final_shas"][(s, core_arm)] for s in ec5.SEEDS}
    return shas, elig["stage1_manifest_sha256"]


def emit(obj):
    print(json.dumps(obj, sort_keys=True, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_proj = sub.add_parser("project", help="Report itemized X1 cost lines (no cap).")
    p_proj.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_proj.add_argument("--steps", type=int, default=20)
    p_proj.add_argument("--core-arm", type=str, default="B6b-B")

    for name in ("run", "verify", "frozen-analysis", "verify-frozen"):
        sp = sub.add_parser(name)
        sp.add_argument("root", type=Path)
        sp.add_argument("--core-root", type=Path, required=True)
        sp.add_argument("--core-arm", type=str, required=True)
        sp.add_argument("--stage1-root", type=Path, default=None)
        sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sp.add_argument("--smoke", action="store_true")
        sp.add_argument("--index", type=int)
        sp.add_argument("--list", action="store_true")
        if name in ("run", "frozen-analysis"):
            sp.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    if args.cmd == "project":
        emit(project_cost(args.device, args.steps, core_arm=args.core_arm))
        return

    if args.smoke and args.device != "cpu":
        parser.error("smoke runs on CPU only")
    frozen_only = args.cmd in ("frozen-analysis", "verify-frozen")
    if frozen_only and args.device != "cpu":
        parser.error("frozen-analysis runs on CPU only")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    seeds = ec5.SEEDS[:2] if args.smoke else ec5.SEEDS
    if args.index is not None and not (0 <= args.index < len(seeds)):
        parser.error(f"--index must be in 0..{len(seeds) - 1}")

    if args.list:
        for i, s in enumerate(seeds):
            emit(
                {
                    "index": i,
                    "seed": s,
                    "core_arm": args.core_arm,
                    "frozen_only": frozen_only,
                    "arms": list(EVAL_MODES_FROZEN if frozen_only else EVAL_MODES_FULL),
                }
            )
        return

    core_shas, s1_sha = _verify_core_eligibility(
        args.core_root,
        args.core_arm,
        args.stage1_root,
        args.device,
        smoke=args.smoke,
        frozen_only=frozen_only,
    )
    plans = [
        seed_plan(
            s,
            args.core_arm,
            args.device,
            args.smoke,
            core_final_sha256=core_shas[s],
            stage1_manifest_sha256=s1_sha,
            frozen_only=frozen_only,
        )
        for s in seeds
    ]
    is_run = args.cmd in ("run", "frozen-analysis")
    if is_run:
        ec4_run._check_root_entries(args.root, plans, parser)

    rows = []
    for i, plan in enumerate(plans):
        if args.index is not None and i != args.index:
            continue
        out = args.root / plan["name"]
        if is_run and not (args.resume and (out / "report.json").is_file()):
            if args.resume:
                ec2_run.check_resume_cell(out)
            run_seed_cell(args.root, args.core_root, plan)
        row = recount_seed_cell(out, args.core_root, plan)
        rows.append(row)
        emit({"index": i, **row})

    if args.index is None:
        emit(
            {
                "smoke": args.smoke,
                "decision": (
                    None if args.smoke else aggregate_decision(rows, frozen_only=frozen_only)
                ),
            }
        )


if __name__ == "__main__":
    main()
