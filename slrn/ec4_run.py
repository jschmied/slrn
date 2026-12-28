"""CLI runner, throughput projector, and tamper-proof verifier for E-C Phase B (I-032)."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import ec2, ec2_run, ec4

STAGE1_CELLS = tuple((seed, arm) for seed in ec4.STAGE1_SEEDS for arm in ec4.STAGE1_ARMS)
DEFAULT_STAGE2_ARMS = ("B0-B", "B0-A", ec4.GRU_CONTROL)


def sha256_file(path):
    return ec2_run.sha256_file(path)


def _code_hashes():
    return {
        "ec2_sha256": sha256_file(Path(ec2.__file__)),
        "ec2_run_sha256": sha256_file(Path(ec2_run.__file__)),
        "ec4_sha256": sha256_file(Path(ec4.__file__)),
        "ec4_run_sha256": sha256_file(Path(__file__)),
    }


def _parse_stage2_arms(raw):
    if not raw:
        return DEFAULT_STAGE2_ARMS
    arms = tuple(a.strip() for a in raw.split(",") if a.strip())
    if not arms:
        raise ValueError("empty --arms list")
    seen = set()
    for a in arms:
        if a not in ec4.ALL_STAGE2_CANDIDATES:
            raise ValueError(f"unregistered Stage 2 arm: {a!r}")
        if a in seen:
            raise ValueError(f"duplicate arm in --arms: {a!r}")
        seen.add(a)
    return arms


def stage1_cell_plan(seed, arm, device, smoke):
    return {
        "stage": "stage1",
        "name": f"ec4-s1-{seed}-{arm}",
        "seed": seed,
        "arm": arm,
        "arm_meta": ec4.arm_metadata(arm),
        "device": device,
        "smoke": smoke,
        "run_steps": ec4.SMOKE_STAGE1_STEPS if smoke else ec4.STAGE1_STEPS,
        "schedule_steps": ec4.SMOKE_SCHEDULE_STEPS if smoke else ec4.SCHEDULE_STEPS,
        "batch": ec4.SMOKE_BATCH if smoke else ec4.BATCH,
        "fresh_salt": ec4.STAGE1_FRESH_SALT,
        "fresh_batches": ec4.SMOKE_FRESH_D12_BATCHES if smoke else ec4.FRESH_D12_BATCHES,
        "early_stop_enabled": True,
        "early_stop_step": 6 if smoke else ec4.EARLY_STOP_STEP,
        "early_stop_window": 4 if smoke else ec4.EARLY_STOP_WINDOW,
        "sustained_run": 3 if smoke else ec4.SUSTAINED_ZERO_RUN,
        **_code_hashes(),
    }


def stage2_cell_plan(seed, arm, device, smoke):
    return {
        "stage": "stage2",
        "name": f"ec4-s2-{seed}-{arm}",
        "seed": seed,
        "arm": arm,
        "arm_meta": ec4.arm_metadata(arm),
        "device": device,
        "smoke": smoke,
        "run_steps": ec4.SMOKE_STAGE2_STEPS if smoke else ec4.SCHEDULE_STEPS,
        "schedule_steps": ec4.SMOKE_STAGE2_STEPS if smoke else ec4.SCHEDULE_STEPS,
        "batch": ec4.SMOKE_BATCH if smoke else ec4.BATCH,
        "fresh_salt": ec4.STAGE2_FRESH_SALT,
        "fresh_batches": ec4.SMOKE_FRESH_D12_BATCHES if smoke else ec4.FRESH_D12_BATCHES,
        "early_stop_enabled": False,
        "memory_mode": "slot_factored_only",
        **_code_hashes(),
    }


def parity_cell_plan(seed, arm, device, smoke, stage2_final_sha256):
    return {
        "stage": "stage2b_m8b_parity",
        "name": f"ec4-s2b-{seed}-{arm}",
        "seed": seed,
        "arm": arm,
        "arm_meta": ec4.arm_metadata(arm),
        "device": device,
        "smoke": smoke,
        "stage2_final_sha256": stage2_final_sha256,
        "memory_mode": "dual_m8b",
        **_code_hashes(),
    }


def _check_fresh_gt_npz(z, batches, label):
    route_gt = np.concatenate([b.route_a for b in batches], axis=0)
    lengths_gt = np.concatenate([b.lengths_a for b in batches], axis=0)
    answer_gt = np.concatenate([b.answer_a for b in batches], axis=0)
    ec2_run._check_gt_array(z["route_a"], route_gt, f"{label} route_a")
    ec2_run._check_gt_array(z["lengths_a"], lengths_gt, f"{label} lengths_a")
    ec2_run._check_gt_array(z["answer_a"], answer_gt, f"{label} answer_a")


def _probe_checkpoint(arm, seed, ckpt_path, device):
    model = ec4.build_model(arm, seed, device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    return ec4.probe_model(model)


def _assert_probes_close(actual, expected, label, tol=1e-5):
    if set(actual.keys()) != set(expected.keys()):
        raise ValueError(f"probe key mismatch on {label}")
    for k, exp in expected.items():
        act = actual[k]
        if isinstance(exp, float):
            if not isinstance(act, (int, float)) or abs(float(act) - exp) > tol:
                raise ValueError(f"probe float mismatch on {label}.{k}: {act!r} vs {exp!r}")
        elif isinstance(exp, list) and exp and isinstance(exp[0], float):
            if not isinstance(act, list) or len(act) != len(exp):
                raise ValueError(f"probe float list shape mismatch on {label}.{k}")
            if any(abs(float(a) - e) > tol for a, e in zip(act, exp, strict=True)):
                raise ValueError(f"probe float list mismatch on {label}.{k}")
        elif act != exp:
            raise ValueError(f"probe mismatch on {label}.{k}: {act!r} vs {exp!r}")


def _save_fresh_npz(path, batches, hard_arrs, soft_arrs=None):
    payload = {
        "answer_a": np.concatenate([b.answer_a for b in batches], axis=0),
        "lengths_a": np.concatenate([b.lengths_a for b in batches], axis=0),
        "route_a": np.concatenate([b.route_a for b in batches], axis=0).astype(np.int8),
        "dec": hard_arrs["dec"],
        "addr": hard_arrs["addr"],
        "hop1_slots": hard_arrs["hop1_slots"],
    }
    if soft_arrs is not None:
        payload["soft_dec"] = soft_arrs["dec"]
        payload["soft_addr"] = soft_arrs["addr"]
        payload["soft_hop1_slots"] = soft_arrs["hop1_slots"]
    np.savez_compressed(path, **payload)


def _check_trace_steps(trace_path, report, plan):
    lines = [ln for ln in trace_path.read_text().splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"empty trace.jsonl in {trace_path}")
    last_step = json.loads(lines[-1])["step"]
    steps_done = report["steps_completed"]
    if last_step != steps_done:
        raise ValueError(f"trace last step {last_step} != steps_completed {steps_done}")
    early = report.get("early_stopped", False)
    if early != (report["stop_reason"] != "completed"):
        raise ValueError("early_stopped disagrees with stop_reason")
    if early:
        base_arm, variant = ec4.parse_arm(plan["arm"])
        if not plan.get("early_stop_enabled") or variant != "B" or base_arm == "B4":
            raise ValueError(f"illegal early_stopped on {plan['arm']}")
        if steps_done != plan["early_stop_step"]:
            raise ValueError(f"early stop at step {steps_done} != {plan['early_stop_step']}")
    elif steps_done != plan["run_steps"]:
        raise ValueError(f"completed step {steps_done} != run_steps {plan['run_steps']}")


def run_stage1_cell(root, plan):
    out = root / plan["name"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    device = plan["device"]
    arm = plan["arm"]
    seed = plan["seed"]
    model = ec4.build_model(arm, seed, device)
    torch.save(model.state_dict(), out / "init.pt")

    trace_path = out / "trace.jsonl"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    with open(trace_path, "w") as tf:
        fit_info = ec4.fit_model(
            model,
            arm,
            seed,
            plan["run_steps"],
            plan["schedule_steps"],
            plan["batch"],
            device,
            lambda row: tf.write(json.dumps(row, sort_keys=True) + "\n"),
            enable_early_stop=plan["early_stop_enabled"],
            early_stop_step=plan["early_stop_step"],
            early_stop_window=plan["early_stop_window"],
            sustained_run=plan["sustained_run"],
        )
    if device == "cuda":
        torch.cuda.synchronize()
    train_s = perf_counter() - t0
    peak_bytes = int(torch.cuda.max_memory_allocated()) if device == "cuda" else 0
    torch.save(model.state_dict(), out / "final.pt")

    t_eval0 = perf_counter()
    fresh_batches = ec4.generate_fresh_d12_batches(
        seed, plan["fresh_salt"], n_batches=plan["fresh_batches"], size=plan["batch"], k=12
    )
    fresh_digest = ec4.digest_batch_list(fresh_batches)
    fresh_hard, hard_arrs = ec4.evaluate_fresh_d12(model, fresh_batches, device)

    last_temp = ec4.selector_temperature(
        arm, fit_info["steps_completed"] - 1, plan["schedule_steps"]
    )
    fresh_soft = soft_arrs = None
    if last_temp is not None:
        fresh_soft, soft_arrs = ec4.evaluate_fresh_d12(
            model, fresh_batches, device, temp=last_temp, soft_eval=True
        )
    _save_fresh_npz(out / "fresh_d12.npz", fresh_batches, hard_arrs, soft_arrs)
    if device == "cuda":
        torch.cuda.synchronize()
    eval_s = perf_counter() - t_eval0

    file_hashes = {
        "init.pt": sha256_file(out / "init.pt"),
        "final.pt": sha256_file(out / "final.pt"),
        "trace.jsonl": sha256_file(trace_path),
        "fresh_d12.npz": sha256_file(out / "fresh_d12.npz"),
    }
    report = {
        "plan": plan,
        "stream": fit_info["stream"],
        "steps_completed": fit_info["steps_completed"],
        "stop_reason": fit_info["stop_reason"],
        "early_stopped": fit_info["early_stopped"],
        "start_trajectory": fit_info["start_trajectory"],
        "probes": fit_info["probes"],
        "fresh_d12_digest": fresh_digest,
        "fresh_d12": fresh_hard,
        "eval_soft_d12": fresh_soft,
        "train_s": train_s,
        "eval_s": eval_s,
        "train_peak_bytes": peak_bytes,
        "accounting": ec2.accounting_summary(model, 16),
        "files": file_hashes,
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def recount_stage1_cell(out, plan):
    saved_plan = json.loads((out / "plan.json").read_text())
    if saved_plan != plan:
        raise ValueError(f"plan mismatch in {out}")
    report = json.loads((out / "report.json").read_text())
    if report.get("plan") != plan:
        raise ValueError(f"report plan mismatch in {out}")

    expected_hashed = {"init.pt", "final.pt", "trace.jsonl", "fresh_d12.npz"}
    if set(report["files"].keys()) != expected_hashed:
        raise ValueError(f"unexpected file hash set in {out}")
    actual_files = {p.name for p in out.iterdir()}
    if actual_files != (expected_hashed | {"plan.json", "report.json"}):
        raise ValueError(f"unexpected directory entries in {out}")
    for fname, exp_sha in report["files"].items():
        if sha256_file(out / fname) != exp_sha:
            raise ValueError(f"file hash mismatch {out / fname}")

    _check_trace_steps(out / "trace.jsonl", report, plan)
    fresh_batches = ec4.generate_fresh_d12_batches(
        plan["seed"], plan["fresh_salt"], n_batches=plan["fresh_batches"], size=plan["batch"], k=12
    )
    if report["fresh_d12_digest"] != ec4.digest_batch_list(fresh_batches):
        raise ValueError(f"fresh_d12_digest mismatch in {out}")

    with np.load(out / "fresh_d12.npz") as z:
        _check_fresh_gt_npz(z, fresh_batches, f"{out} fresh_d12")
        re_hard = ec4.recompute_fresh_d12_from_arrays(
            z["dec"], z["addr"], fresh_batches, z["hop1_slots"]
        )
        for dk in ("d1", "d2", "occupancy_after_hop0"):
            if report["fresh_d12"][dk] != re_hard[dk]:
                raise ValueError(f"recomputed fresh_d12 {dk} mismatch in {out}")
        last_temp = ec4.selector_temperature(
            plan["arm"], report["steps_completed"] - 1, plan["schedule_steps"]
        )
        if last_temp is not None:
            if report["eval_soft_d12"] is None:
                raise ValueError(f"missing eval_soft_d12 for annealed arm in {out}")
            re_soft = ec4.recompute_fresh_d12_from_arrays(
                z["soft_dec"], z["soft_addr"], fresh_batches, z["soft_hop1_slots"]
            )
            for dk in ("d1", "d2", "occupancy_after_hop0"):
                if report["eval_soft_d12"][dk] != re_soft[dk]:
                    raise ValueError(f"recomputed eval_soft_d12 {dk} mismatch in {out}")
        elif report["eval_soft_d12"] is not None:
            raise ValueError(f"unexpected eval_soft_d12 in {out}")

    # Re-verify init and final structural probes directly from saved checkpoints.
    init_probe = _probe_checkpoint(plan["arm"], plan["seed"], out / "init.pt", plan["device"])
    final_probe = _probe_checkpoint(plan["arm"], plan["seed"], out / "final.pt", plan["device"])
    _assert_probes_close(init_probe, report["probes"]["step_0"], f"{out} step_0")
    _assert_probes_close(final_probe, report["probes"]["final"], f"{out} final")

    qualifies = ec4.stage1_seed_qualifies(
        report["fresh_d12"], report["probes"]["final"], report["early_stopped"], smoke=plan["smoke"]
    )
    return {
        "name": plan["name"],
        "seed": plan["seed"],
        "arm": plan["arm"],
        "arm_meta": plan["arm_meta"],
        "report_sha256": sha256_file(out / "report.json"),
        "stream": report["stream"],
        "steps_completed": report["steps_completed"],
        "stop_reason": report["stop_reason"],
        "early_stopped": report["early_stopped"],
        "start_trajectory": report["start_trajectory"],
        "init_probe": report["probes"]["step_0"],
        "final_probe": report["probes"]["final"],
        "fresh_d12": report["fresh_d12"],
        "eval_soft_d12": report["eval_soft_d12"],
        "qualifies": qualifies,
    }


def _evaluate_transfer_panels(model, seed, smoke, device, out, *, graph_mode, op_mode, store_tag):
    """Evaluate all 112 ec2 panels + wrong-table under one locked memory mode."""
    panel_results = {}
    file_hashes = {}
    max_m8b_err = 0.0
    max_m8b_cond = 0.0
    for pname, group, batch in ec2_run.eval_panels(seed, smoke):
        idx_res = ec2.indexed_check(batch)
        bad_b = batch.table_b is not None and idx_res["b_joint"] != idx_res["n"]
        if idx_res["a_joint"] != idx_res["n"] or bad_b:
            raise ValueError(f"indexed oracle failed on {pname}")
        obs_res = ec2.evaluate_obs_indexed(batch)
        obs_bad_b = batch.table_b is not None and obs_res["b_joint"] != obs_res["n"]
        if obs_res["a_joint"] != obs_res["n"] or obs_bad_b:
            raise ValueError(f"obs-indexed control failed on {pname}")

        entry = {"group": group, "indexed": idx_res, "obs_indexed": obs_res, "stores": {}}
        saved = {
            "answer_a": batch.answer_a,
            "lengths_a": batch.lengths_a,
            "route_a": batch.route_a.astype(np.int8),
        }
        if batch.table_b is not None:
            saved.update(
                answer_b=batch.answer_b,
                lengths_b=batch.lengths_b,
                route_b=batch.route_b.astype(np.int8),
            )
        g_shared = ec2_run._build_shared_graph(batch, graph_mode, device)
        res, arrs = ec2.evaluate_panel(
            model, batch, graph_mode, op_mode, device, prebuilt_graph=g_shared
        )
        entry["stores"][store_tag] = res
        for key, val in arrs.items():
            saved[f"{store_tag}_{key}"] = val
        if op_mode == "m8b":
            for ck in ("cert_a", "cert_b") if batch.table_b is not None else ("cert_a",):
                err, cond = ec2_run._validate_cert(res.get(ck), f"{pname} {store_tag} {ck}")
                max_m8b_err = max(max_m8b_err, err)
                max_m8b_cond = max(max_m8b_cond, cond)

        if ec2_run._is_wrong_table_panel(group, batch):
            w_raw = hashlib.sha256(f"{seed}:9701:{pname}".encode()).digest()[:8]
            w_seed = int.from_bytes(w_raw, "little")
            w_res, w_arrs = ec2.evaluate_panel(
                model,
                batch,
                graph_mode,
                op_mode,
                device,
                wrong_table_seed=w_seed,
                prebuilt_graph=g_shared,
            )
            entry["stores"]["wrong_table_same_branch"] = w_res
            for key, val in w_arrs.items():
                saved[f"wrong_table_same_branch_{key}"] = val
            if op_mode == "m8b":
                for ck in ("cert_a", "cert_b") if batch.table_b is not None else ("cert_a",):
                    err, cond = ec2_run._validate_cert(
                        w_res.get(ck), f"{pname} wrong_table_same_branch {ck}"
                    )
                    max_m8b_err = max(max_m8b_err, err)
                    max_m8b_cond = max(max_m8b_cond, cond)

        npz_name = f"{pname}.npz"
        np.savez_compressed(out / npz_name, **saved)
        file_hashes[npz_name] = sha256_file(out / npz_name)
        panel_results[pname] = entry

    cert = (
        {
            "max_abs_err": max_m8b_err,
            "max_cond": max_m8b_cond,
            "all_active": True,
            "ids_exact": True,
        }
        if op_mode == "m8b"
        else None
    )
    return panel_results, file_hashes, cert


def _recount_transfer_panels(out, report, seed, smoke, *, store_tag, require_m8b_cert):
    expected_panels = ec2_run.eval_panels(seed, smoke)
    expected_map = {pname: (group, batch) for pname, group, batch in expected_panels}
    panels = report["panels"]
    if set(panels.keys()) != set(expected_map.keys()):
        raise ValueError(f"panel key set mismatch in {out}")

    re_max_err = 0.0
    re_max_cond = 0.0
    verified = {}
    for pname, (group, batch) in expected_map.items():
        p_rec = panels[pname]
        n_exp = len(batch.start)
        is_pair = batch.table_b is not None
        if p_rec["group"] != group:
            raise ValueError(f"group mismatch on {pname}")
        for ctrl_name in ("indexed", "obs_indexed"):
            ctrl = p_rec[ctrl_name]
            if ctrl["n"] != n_exp or ctrl["a_joint"] != n_exp:
                raise ValueError(f"{ctrl_name} A check failed on {pname}")
            if is_pair and (ctrl.get("b_joint") != n_exp or ctrl.get("pair_joint") != n_exp):
                raise ValueError(f"{ctrl_name} B/pair check failed on {pname}")

        exp_stores = {store_tag}
        if ec2_run._is_wrong_table_panel(group, batch):
            exp_stores.add("wrong_table_same_branch")
        if set(p_rec["stores"].keys()) != exp_stores:
            raise ValueError(f"store key mismatch on {pname}")

        k_graph = int(batch.node_ids.shape[1])
        with np.load(out / f"{pname}.npz") as z:
            ec2_run._check_gt_array(z["answer_a"], batch.answer_a, f"{pname} answer_a")
            ec2_run._check_gt_array(z["lengths_a"], batch.lengths_a, f"{pname} lengths_a")
            ec2_run._check_gt_array(z["route_a"], batch.route_a, f"{pname} route_a")
            if is_pair:
                ec2_run._check_gt_array(z["answer_b"], batch.answer_b, f"{pname} answer_b")
                ec2_run._check_gt_array(z["lengths_b"], batch.lengths_b, f"{pname} lengths_b")
                ec2_run._check_gt_array(z["route_b"], batch.route_b, f"{pname} route_b")

            for s_key in sorted(exp_stores):
                s_rec = p_rec["stores"][s_key]
                met_a, joint_a = ec2.recompute_metrics_from_decisions(
                    z[f"{s_key}_dec_a"],
                    z[f"{s_key}_addr_a"],
                    batch.route_a,
                    batch.lengths_a,
                    batch.answer_a,
                    k_graph,
                )
                if s_rec["a"] != met_a:
                    raise ValueError(f"recomputed A metrics mismatch {pname} {s_key}")
                b_joint = pair_joint = None
                if is_pair:
                    met_b, joint_b = ec2.recompute_metrics_from_decisions(
                        z[f"{s_key}_dec_b"],
                        z[f"{s_key}_addr_b"],
                        batch.route_b,
                        batch.lengths_b,
                        batch.answer_b,
                        k_graph,
                    )
                    if s_rec["b"] != met_b:
                        raise ValueError(f"recomputed B metrics mismatch {pname} {s_key}")
                    pair_joint = int((joint_a & joint_b).sum())
                    if s_rec["pair_joint"] != pair_joint:
                        raise ValueError(f"recomputed pair_joint mismatch {pname} {s_key}")
                    b_joint = met_b["joint"]
                if require_m8b_cert:
                    for ck in ("cert_a", "cert_b") if is_pair else ("cert_a",):
                        err, cond = ec2_run._validate_cert(s_rec.get(ck), f"{pname} {s_key} {ck}")
                        re_max_err = max(re_max_err, err)
                        re_max_cond = max(re_max_cond, cond)
                verified[(pname, s_key)] = (n_exp, met_a["joint"], b_joint, pair_joint)

    if require_m8b_cert:
        agg_err, agg_cond = ec2_run._validate_cert(report.get("m8b_cert"), f"{out} m8b_cert")
        if agg_err != re_max_err or agg_cond != re_max_cond:
            raise ValueError(f"aggregate m8b_cert mismatch in {out}")

    ks = (16,) if smoke else ec2.KS
    max_d = 2 if smoke else 8
    pooled_single = {}
    for grp in ("d4-bridge-heldout", "unseen-Q8", "unseen-Z4xZ2", "unseen-latin"):
        depths = {}
        for d in range(1, max_d + 1):
            elig = [k for k in ks if d <= (2 if smoke else min(8, k // 2))]
            nh = jh = 0
            for k in elig:
                n1, j1, _, _ = verified[(f"{grp}-k{k}-d{d}", store_tag)]
                nh += n1
                jh += j1
            depths[f"d{d}"] = {"joint": jh, "n": nh, "pass": jh * 100 >= 95 * nh}
        pooled_single[grp] = {"depths": depths, "pass": all(v["pass"] for v in depths.values())}

    d4_cfa = {}
    for d in range(1, max_d + 1):
        elig = [k for k in ks if d <= (2 if smoke else min(8, k // 2))]
        nc = pc = 0
        for k in elig:
            n1, _, _, pj1 = verified[(f"d4-bridge-cf-answer-k{k}-d{d}", store_tag)]
            nc += n1
            pc += pj1
        d4_cfa[f"d{d}"] = {"pair_joint": pc, "n": nc, "pass": pc * 100 >= 95 * nc}

    d4_cfr = {}
    for d in (2,) if smoke else range(2, 9):
        n1, _, _, pj1 = verified[(f"d4-bridge-cf-route-k16-d{d}", store_tag)]
        d4_cfr[f"d{d}"] = {"pair_joint": pj1, "n": n1, "pass": pj1 * 100 >= 95 * n1}

    nmf, _, _, pjmf = verified[("d4-bridge-midfork-k16-d3", store_tag)]
    na2, _, _, pja2 = verified[("cf-algebra-answer-k16-d2", store_tag)]
    cfa_alg = {"pair_joint": pja2, "n": na2, "pass": pja2 * 100 >= 95 * na2}

    cfr_alg = {}
    for d in (3,) if smoke else range(3, 9):
        n1, _, _, pj1 = verified[(f"cf-algebra-route-k16-d{d}", store_tag)]
        cfr_alg[f"d{d}"] = {"pair_joint": pj1, "n": n1, "pass": pj1 * 100 >= 95 * n1}

    cf_br = {}
    for d in (2,) if smoke else range(2, 9):
        n1, _, _, pj1 = verified[(f"cf-branch-only-k16-d{d}", store_tag)]
        cf_br[f"d{d}"] = {"pair_joint": pj1, "n": n1, "pass": pj1 * 100 >= 95 * n1}

    d4_cfa_ok = all(v["pass"] for v in d4_cfa.values())
    d4_cfr_ok = all(v["pass"] for v in d4_cfr.values())
    cfr_alg_ok = all(v["pass"] for v in cfr_alg.values())
    cf_br_ok = all(v["pass"] for v in cf_br.values())
    d4_bridge_pass = pooled_single["d4-bridge-heldout"]["pass"] and d4_cfa_ok and d4_cfr_ok
    stage2_unseen_pass = (
        pooled_single["unseen-Q8"]["pass"]
        and pooled_single["unseen-Z4xZ2"]["pass"]
        and pooled_single["unseen-latin"]["pass"]
        and cfa_alg["pass"]
        and cfr_alg_ok
    )
    transfer_summary = {
        "d4_bridge_heldout": pooled_single["d4-bridge-heldout"],
        "d4_bridge_cf_answer": {"depths": d4_cfa, "pass": d4_cfa_ok},
        "d4_bridge_cf_route": {"depths": d4_cfr, "pass": d4_cfr_ok},
        "d4_bridge_midfork": {"pair_joint": pjmf, "n": nmf},
        "unseen_Q8": pooled_single["unseen-Q8"],
        "unseen_Z4xZ2": pooled_single["unseen-Z4xZ2"],
        "unseen_latin": pooled_single["unseen-latin"],
        "cf_algebra_answer": cfa_alg,
        "cf_algebra_route": {"depths": cfr_alg, "pass": cfr_alg_ok},
        "cf_branch_only": {"depths": cf_br, "pass": cf_br_ok},
        "d4_bridge_pass": d4_bridge_pass,
        "stage2_unseen_pass": stage2_unseen_pass,
        "transfer_pass": d4_bridge_pass and stage2_unseen_pass,
    }

    wt_q8_j = wt_q8_n = wt_cfr_aj = wt_cfr_bj = wt_cfr_n = 0
    for d in range(1, max_d + 1):
        n1, j1, _, _ = verified[(f"unseen-Q8-k16-d{d}", "wrong_table_same_branch")]
        wt_q8_n += n1
        wt_q8_j += j1
    for d in (3,) if smoke else range(3, 9):
        n1, aj1, bj1, _ = verified[(f"cf-algebra-route-k16-d{d}", "wrong_table_same_branch")]
        wt_cfr_n += n1
        wt_cfr_aj += aj1
        wt_cfr_bj += bj1

    wrong_table_ctrl = {
        "memory_mode": store_tag,
        "unseen_Q8_joint": wt_q8_j,
        "unseen_Q8_n": wt_q8_n,
        "cf_route_a_joint": wt_cfr_aj,
        "cf_route_b_joint": wt_cfr_bj,
        "cf_route_n_per_side": wt_cfr_n,
        "cf_route_two_side_joint": wt_cfr_aj + wt_cfr_bj,
        "cf_route_two_side_n": 2 * wt_cfr_n,
        "sanity_ok": ec2_run.wrong_table_sanity(wt_q8_j, wt_q8_n, wt_cfr_aj, wt_cfr_bj, wt_cfr_n),
    }
    panel_counts = {
        pname: (
            verified[(pname, store_tag)][3]
            if batch.table_b is not None
            else verified[(pname, store_tag)][1]
        )
        for pname, (_, batch) in expected_map.items()
    }
    return transfer_summary, wrong_table_ctrl, panel_counts


def run_stage2_cell(root, plan):
    out = root / plan["name"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    device = plan["device"]
    arm = plan["arm"]
    seed = plan["seed"]
    model = ec4.build_model(arm, seed, device)
    torch.save(model.state_dict(), out / "init.pt")

    trace_path = out / "trace.jsonl"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    with open(trace_path, "w") as tf:
        fit_info = ec4.fit_model(
            model,
            arm,
            seed,
            plan["run_steps"],
            plan["schedule_steps"],
            plan["batch"],
            device,
            lambda row: tf.write(json.dumps(row, sort_keys=True) + "\n"),
            enable_early_stop=False,
        )
    if device == "cuda":
        torch.cuda.synchronize()
    train_s = perf_counter() - t0
    peak_bytes = int(torch.cuda.max_memory_allocated()) if device == "cuda" else 0
    torch.save(model.state_dict(), out / "final.pt")

    t_eval0 = perf_counter()
    fresh_batches = ec4.generate_fresh_d12_batches(
        seed, plan["fresh_salt"], n_batches=plan["fresh_batches"], size=plan["batch"], k=12
    )
    fresh_digest = ec4.digest_batch_list(fresh_batches)
    fresh_hard, hard_arrs = ec4.evaluate_fresh_d12(model, fresh_batches, device)
    _save_fresh_npz(out / "fresh_d12.npz", fresh_batches, hard_arrs, None)

    panels, panel_hashes, _ = _evaluate_transfer_panels(
        model,
        seed,
        plan["smoke"],
        device,
        out,
        graph_mode="slot",
        op_mode="slot-factored",
        store_tag="slot_factored",
    )
    if device == "cuda":
        torch.cuda.synchronize()
    eval_s = perf_counter() - t_eval0

    file_hashes = {
        "init.pt": sha256_file(out / "init.pt"),
        "final.pt": sha256_file(out / "final.pt"),
        "trace.jsonl": sha256_file(trace_path),
        "fresh_d12.npz": sha256_file(out / "fresh_d12.npz"),
        **panel_hashes,
    }
    report = {
        "plan": plan,
        "stream": fit_info["stream"],
        "steps_completed": fit_info["steps_completed"],
        "stop_reason": fit_info["stop_reason"],
        "start_trajectory": fit_info["start_trajectory"],
        "probes": fit_info["probes"],
        "fresh_d12_digest": fresh_digest,
        "fresh_d12": fresh_hard,
        "train_s": train_s,
        "eval_s": eval_s,
        "train_peak_bytes": peak_bytes,
        "loop_bank_counts": ec2.nonassoc_loop_splits()["counts"],
        "accounting": ec2.accounting_summary(model, 16),
        "files": file_hashes,
        "panels": panels,
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def recount_stage2_cell(out, plan, *, probe_device=None):
    saved_plan = json.loads((out / "plan.json").read_text())
    if saved_plan != plan:
        raise ValueError(f"plan mismatch in {out}")
    report = json.loads((out / "report.json").read_text())
    if report.get("plan") != plan:
        raise ValueError(f"report plan mismatch in {out}")

    expected_panel_names = [
        pname for pname, _, _ in ec2_run.eval_panels(plan["seed"], plan["smoke"])
    ]
    expected_hashed = {"init.pt", "final.pt", "trace.jsonl", "fresh_d12.npz"} | {
        f"{p}.npz" for p in expected_panel_names
    }
    if set(report["files"].keys()) != expected_hashed:
        raise ValueError(f"unexpected file hash set in {out}")
    if {p.name for p in out.iterdir()} != (expected_hashed | {"plan.json", "report.json"}):
        raise ValueError(f"unexpected directory entries in {out}")
    for fname, exp_sha in report["files"].items():
        if sha256_file(out / fname) != exp_sha:
            raise ValueError(f"file hash mismatch {out / fname}")

    _check_trace_steps(out / "trace.jsonl", report, plan)
    fresh_batches = ec4.generate_fresh_d12_batches(
        plan["seed"], plan["fresh_salt"], n_batches=plan["fresh_batches"], size=plan["batch"], k=12
    )
    if report["fresh_d12_digest"] != ec4.digest_batch_list(fresh_batches):
        raise ValueError(f"fresh_d12_digest mismatch in {out}")
    with np.load(out / "fresh_d12.npz") as z:
        _check_fresh_gt_npz(z, fresh_batches, f"{out} fresh_d12")
        re_hard = ec4.recompute_fresh_d12_from_arrays(
            z["dec"], z["addr"], fresh_batches, z["hop1_slots"]
        )
        for dk in ("d1", "d2", "occupancy_after_hop0"):
            if report["fresh_d12"][dk] != re_hard[dk]:
                raise ValueError(f"recomputed fresh_d12 {dk} mismatch in {out}")

    p_dev = plan["device"] if probe_device is None else probe_device
    init_probe = _probe_checkpoint(plan["arm"], plan["seed"], out / "init.pt", p_dev)
    final_probe = _probe_checkpoint(plan["arm"], plan["seed"], out / "final.pt", p_dev)
    _assert_probes_close(init_probe, report["probes"]["step_0"], f"{out} step_0")
    _assert_probes_close(final_probe, report["probes"]["final"], f"{out} final")

    transfer, wt_ctrl, panel_counts = _recount_transfer_panels(
        out, report, plan["seed"], plan["smoke"], store_tag="slot_factored", require_m8b_cert=False
    )
    d1, d2 = report["fresh_d12"]["d1"], report["fresh_d12"]["d2"]
    if plan["smoke"]:
        fresh_ok = d1["joint"] * 100 >= 99 * d1["n"] and d2["joint"] * 100 >= 99 * d2["n"]
    else:
        fresh_ok = (
            d1["n"] == 1536
            and d2["n"] == 1536
            and d1["joint"] >= ec4.STAGE2_D12_FLOOR
            and d2["joint"] >= ec4.STAGE2_D12_FLOOR
        )
    seed_pass = bool(fresh_ok and transfer["transfer_pass"])
    return {
        "name": plan["name"],
        "seed": plan["seed"],
        "arm": plan["arm"],
        "arm_meta": plan["arm_meta"],
        "report_sha256": sha256_file(out / "report.json"),
        "final_pt_sha256": report["files"]["final.pt"],
        "stream": report["stream"],
        "init_probe": report["probes"]["step_0"],
        "final_probe": report["probes"]["final"],
        "fresh_d12": report["fresh_d12"],
        "fresh_d12_pass": fresh_ok,
        "transfer": transfer,
        "wrong_table_ctrl": wt_ctrl,
        "seed_pass": seed_pass,
        "panel_counts": panel_counts,
    }


def aggregate_stage2_decision(rows, arms):
    out = {}
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        pass_seeds = [r["seed"] for r in sub if r["seed_pass"]]
        fresh_seeds = [r["seed"] for r in sub if r["fresh_d12_pass"]]
        transfer_seeds = [r["seed"] for r in sub if r["transfer"]["transfer_pass"]]
        wt_ok = all(r["wrong_table_ctrl"]["sanity_ok"] for r in sub)
        out[arm] = {
            "arm_meta": ec4.arm_metadata(arm),
            "n_seeds": len(sub),
            "pass_seeds": pass_seeds,
            "fresh_d12_pass_seeds": fresh_seeds,
            "transfer_pass_seeds": transfer_seeds,
            "wrong_table_sanity_ok": wt_ok,
            "stage2_pass": len(pass_seeds) >= 7 and wt_ok,
        }
    return out


def run_parity_cell(stage2_root, parity_root, plan):
    out = parity_root / plan["name"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    s2_dir = stage2_root / f"ec4-s2-{plan['seed']}-{plan['arm']}"
    ckpt_path = s2_dir / "final.pt"
    if sha256_file(ckpt_path) != plan["stage2_final_sha256"]:
        raise ValueError(f"stage2 final.pt hash mismatch for {ckpt_path}")

    device = plan["device"]
    model = ec4.build_model(plan["arm"], plan["seed"], device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    t0 = perf_counter()
    panels, panel_hashes, cert = _evaluate_transfer_panels(
        model,
        plan["seed"],
        plan["smoke"],
        device,
        out,
        graph_mode="m8b",
        op_mode="m8b",
        store_tag="m8b",
    )
    if device == "cuda":
        torch.cuda.synchronize()
    eval_s = perf_counter() - t0
    ec2_run._validate_cert(cert, f"{out} m8b_cert")

    report = {
        "plan": plan,
        "eval_s": eval_s,
        "m8b_cert": cert,
        "files": panel_hashes,
        "panels": panels,
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def recount_parity_cell(stage2_root, parity_root, plan):
    out = parity_root / plan["name"]
    saved_plan = json.loads((out / "plan.json").read_text())
    if saved_plan != plan:
        raise ValueError(f"parity plan mismatch in {out}")
    report = json.loads((out / "report.json").read_text())
    if report.get("plan") != plan:
        raise ValueError(f"parity report plan mismatch in {out}")

    expected_panel_names = [
        pname for pname, _, _ in ec2_run.eval_panels(plan["seed"], plan["smoke"])
    ]
    expected_hashed = {f"{p}.npz" for p in expected_panel_names}
    if set(report["files"].keys()) != expected_hashed:
        raise ValueError(f"unexpected file hash set in {out}")
    if {p.name for p in out.iterdir()} != (expected_hashed | {"plan.json", "report.json"}):
        raise ValueError(f"unexpected directory entries in {out}")
    for fname, exp_sha in report["files"].items():
        if sha256_file(out / fname) != exp_sha:
            raise ValueError(f"file hash mismatch {out / fname}")

    s2_dir = stage2_root / f"ec4-s2-{plan['seed']}-{plan['arm']}"
    s2_saved_plan = json.loads((s2_dir / "plan.json").read_text())
    expected_s2_plan = stage2_cell_plan(
        plan["seed"], plan["arm"], s2_saved_plan["device"], plan["smoke"]
    )
    s2_row = recount_stage2_cell(s2_dir, expected_s2_plan, probe_device=plan["device"])
    if s2_row["final_pt_sha256"] != plan["stage2_final_sha256"]:
        raise ValueError(f"stage2 final_pt_sha256 mismatch for {out}")

    transfer, wt_ctrl, m8b_counts = _recount_transfer_panels(
        out, report, plan["seed"], plan["smoke"], store_tag="m8b", require_m8b_cert=True
    )
    diffs = {
        p: m8b_counts[p] - s2_row["panel_counts"][p]
        for p in sorted(m8b_counts)
        if m8b_counts[p] != s2_row["panel_counts"][p]
    }
    max_abs_diff = max((abs(v) for v in diffs.values()), default=0)
    verdict_match = bool(transfer["transfer_pass"] == s2_row["transfer"]["transfer_pass"])
    return {
        "name": plan["name"],
        "seed": plan["seed"],
        "arm": plan["arm"],
        "report_sha256": sha256_file(out / "report.json"),
        "stage2_final_sha256": plan["stage2_final_sha256"],
        "m8b_cert": report["m8b_cert"],
        "transfer": transfer,
        "wrong_table_ctrl": wt_ctrl,
        "slot_factored_transfer_pass": s2_row["transfer"]["transfer_pass"],
        "m8b_transfer_pass": transfer["transfer_pass"],
        "verdict_match": verdict_match,
        "max_abs_panel_diff": max_abs_diff,
        "nonzero_panel_diffs": diffs,
    }


def aggregate_parity_decision(rows, arms):
    out = {}
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        m8b_pass = [r["seed"] for r in sub if r["m8b_transfer_pass"]]
        sf_pass = [r["seed"] for r in sub if r["slot_factored_transfer_pass"]]
        all_match = all(r["verdict_match"] for r in sub)
        wt_ok = all(r["wrong_table_ctrl"]["sanity_ok"] for r in sub)
        cert_ok = True
        for r in sub:
            try:
                ec2_run._validate_cert(r.get("m8b_cert"), f"{r['name']} m8b_cert")
            except ValueError:
                cert_ok = False
        out[arm] = {
            "m8b_transfer_pass_seeds": m8b_pass,
            "slot_factored_transfer_pass_seeds": sf_pass,
            "exact_seed_verdict_agreement": all_match,
            "max_abs_panel_diff": max((r["max_abs_panel_diff"] for r in sub), default=0),
            "wrong_table_sanity_ok": wt_ok,
            "m8b_cert_ok": cert_ok,
            "parity_pass": bool(len(m8b_pass) >= 7 and all_match and wt_ok and cert_ok),
        }
    return out


def _time_ec4_train_steps(model, opt, arm, device, start_step, n_steps):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    for j in range(n_steps):
        s = start_step + j
        ec4._start_status(model)
        b = ec2.generate_training_batch(891500, s, size=ec4.BATCH, k=12, group_only=False)
        ec2.digest_batch(b)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = ec2.learning_rate(s, ec4.SCHEDULE_STEPS)
        loss, _ = ec4._train_step_decomposed(model, b, arm, s, ec4.SCHEDULE_STEPS, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
        )
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    return perf_counter() - t0


def project_cost(device, steps=20):
    """Measure exact on-device Stage 1, Stage 2, and Stage 2b M8b parity projections."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    arm_proj = {}
    s1_train_total_s = 0.0
    for arm in ec4.ALL_STAGE2_CANDIDATES:
        model = ec4.build_model(arm, 891500, device)
        opt = ec2.optimizer(model)
        model.train()
        _time_ec4_train_steps(model, opt, arm, device, 0, 2)
        _time_ec4_train_steps(model, opt, arm, device, ec4.SCHEDULE_STEPS // 5, 2)
        dt_p1 = _time_ec4_train_steps(model, opt, arm, device, 10, steps)
        dt_p2 = _time_ec4_train_steps(model, opt, arm, device, ec4.SCHEDULE_STEPS // 5 + 10, steps)
        # Stage 1: 2400 phase-1 + 600 phase-2 steps. Stage 2: 2400 phase-1 + 9600 phase-2 steps.
        s1_fit_s = (2400 * dt_p1 + 600 * dt_p2) / steps
        s2_fit_s = (2400 * dt_p1 + 9600 * dt_p2) / steps
        if arm in ec4.STAGE1_ARMS:
            s1_train_total_s += 4 * s1_fit_s
        arm_proj[arm] = {
            "phase1_s": round(dt_p1, 3),
            "phase2_s": round(dt_p2, 3),
            "stage1_3k_fit_s": round(s1_fit_s, 1),
            "stage1_4_seeds_min": round(4 * s1_fit_s / 60.0, 2),
            "stage2_12k_fit_s": round(s2_fit_s, 1),
            "stage2_8_seeds_min": round(8 * s2_fit_s / 60.0, 2),
        }

    # Measure probe + fresh d1/2 eval (hard + soft for B4) + NPZ I/O.
    m_b0 = ec4.build_model("B0-B", 891500, device).eval()
    t0 = perf_counter()
    for _ in range(4):
        ec4.probe_model(m_b0)
    if device == "cuda":
        torch.cuda.synchronize()
    probes_4_s = perf_counter() - t0

    t0 = perf_counter()
    f_batches = ec4.generate_fresh_d12_batches(891500, ec4.STAGE1_FRESH_SALT, n_batches=4)
    gen_4_s = perf_counter() - t0
    fresh_gen_32_s = gen_4_s * (ec4.FRESH_D12_BATCHES / 4.0)

    t0 = perf_counter()
    _, hard_arrs = ec4.evaluate_fresh_d12(m_b0, f_batches, device)
    if device == "cuda":
        torch.cuda.synchronize()
    hard_eval_32_s = (perf_counter() - t0) * (ec4.FRESH_D12_BATCHES / 4.0)

    t0 = perf_counter()
    ec4.evaluate_fresh_d12(m_b0, f_batches, device, temp=0.31628, soft_eval=True)
    if device == "cuda":
        torch.cuda.synchronize()
    soft_eval_32_s = (perf_counter() - t0) * (ec4.FRESH_D12_BATCHES / 4.0)

    with tempfile.TemporaryDirectory() as td:
        t0 = perf_counter()
        p = Path(td) / "fresh.npz"
        _save_fresh_npz(p, f_batches, hard_arrs, None)
        sha256_file(p)
        fresh_io_s = (perf_counter() - t0) * (ec4.FRESH_D12_BATCHES / 4.0)

    s1_eval_per_cell_s = probes_4_s + fresh_gen_32_s + hard_eval_32_s + fresh_io_s
    s1_eval_total_s = len(STAGE1_CELLS) * s1_eval_per_cell_s + 8 * soft_eval_32_s

    # Measure Stage 2 slot-factored transfer eval and Stage 2b M8b parity eval per cell.
    full_panels = ec2_run.eval_panels(891500, smoke=False)
    n_panels = len(full_panels)
    n_sides = sum(2 if b.table_b is not None else 1 for _, _, b in full_panels)
    n_wt_sides = sum(
        (2 if b.table_b is not None else 1)
        for _, grp, b in full_panels
        if ec2_run._is_wrong_table_panel(grp, b)
    )
    dev_b = ec2.generate_unseen_algebra("Q8", [891500, 99], ec4.BATCH, 16, 8)
    g_slot = ec2_run._build_shared_graph(dev_b, "slot", device)
    sf_res, _ = ec2.evaluate_panel(
        m_b0, dev_b, "slot", "slot-factored", device, prebuilt_graph=g_slot
    )
    g_m8b = ec2_run._build_shared_graph(dev_b, "m8b", device)
    m8_res, _ = ec2.evaluate_panel(m_b0, dev_b, "m8b", "m8b", device, prebuilt_graph=g_m8b)

    t0 = perf_counter()
    ec2.indexed_check(dev_b)
    ec2.evaluate_obs_indexed(dev_b)
    ctrl_side_s = perf_counter() - t0

    sf_side_s = sf_res["op_prep_a_s"] + sf_res["op_build_a_s"] + sf_res["forward_a_s"]
    s2_eval_cell_s = (
        s1_eval_per_cell_s
        + n_panels * (sf_res["graph_prep_s"] + sf_res["graph_build_s"])
        + (n_sides + n_wt_sides) * sf_side_s
        + n_sides * ctrl_side_s
    )
    m8_side_s = (
        m8_res["op_prep_a_s"]
        + m8_res["op_build_a_s"]
        + m8_res["op_cert_a_s"]
        + m8_res["forward_a_s"]
    )
    s2b_cell_s = (
        n_panels * (m8_res["graph_prep_s"] + m8_res["graph_build_s"])
        + (n_sides + n_wt_sides) * m8_side_s
        + n_sides * ctrl_side_s
    )

    b0b_8 = arm_proj["B0-B"]["stage2_8_seeds_min"]
    b0a_8 = arm_proj["B0-A"]["stage2_8_seeds_min"]
    gru_8 = arm_proj[ec4.GRU_CONTROL]["stage2_8_seeds_min"]
    s2_5arms_min = 2 * b0b_8 + 2 * b0a_8 + gru_8 + (40 * s2_eval_cell_s / 60.0)
    s2_7arms_min = 3 * b0b_8 + 3 * b0a_8 + gru_8 + (56 * s2_eval_cell_s / 60.0)

    return {
        "device": device,
        "measured_steps_per_phase": steps,
        "arms": arm_proj,
        "stage1": {
            "fits": len(STAGE1_CELLS),
            "total_updates_worst_case": len(STAGE1_CELLS) * ec4.STAGE1_STEPS,
            "projected_train_min": round(s1_train_total_s / 60.0, 2),
            "projected_eval_and_probes_min": round(s1_eval_total_s / 60.0, 2),
            "projected_total_min": round((s1_train_total_s + s1_eval_total_s) / 60.0, 2),
            "per_cell_eval_s": round(s1_eval_per_cell_s, 2),
            "soft_diag_32_s": round(soft_eval_32_s, 2),
        },
        "stage2_slot_factored": {
            "eval_per_cell_s": round(s2_eval_cell_s, 2),
            "projected_5_arm_variants_40_fits_min": round(s2_5arms_min, 2),
            "projected_7_arm_variants_56_fits_min": round(s2_7arms_min, 2),
        },
        "stage2b_m8b_parity": {
            "eval_per_cell_s": round(s2b_cell_s, 2),
            "projected_per_8_seed_arm_min": round(8 * s2b_cell_s / 60.0, 2),
        },
    }


def _check_root_entries(root, plans, parser, *, allowed_names=None):
    root.mkdir(parents=True, exist_ok=True)
    expected = {p["name"]: p for p in plans}
    allowed = set(expected.keys()) if allowed_names is None else set(allowed_names)
    for path in root.iterdir():
        if path.is_symlink() or (path.is_dir() and path.name not in allowed):
            parser.error(f"unexpected entry in root: {path}")
        if path.is_dir() and path.name in expected:
            saved = path / "plan.json"
            if not saved.is_file() or json.loads(saved.read_text()) != expected[path.name]:
                parser.error(f"incompatible cell plan in {path}")
            rep = path / "report.json"
            if rep.is_file() and json.loads(rep.read_text()).get("plan") != expected[path.name]:
                parser.error(f"incompatible report plan in {path}")


def emit(obj):
    print(json.dumps(obj, sort_keys=True, allow_nan=False), flush=True)


def _setup_determinism(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_proj = sub.add_parser("project", help="Measure Stage 1/2/2b throughput on device.")
    p_proj.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_proj.add_argument("--steps", type=int, default=20)

    for name in ("stage1", "verify-stage1"):
        sp = sub.add_parser(name)
        sp.add_argument("root", type=Path)
        sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sp.add_argument("--smoke", action="store_true")
        sp.add_argument("--index", type=int, choices=range(len(STAGE1_CELLS)))
        sp.add_argument("--list", action="store_true")
        if name == "stage1":
            sp.add_argument("--resume", action="store_true")

    for name in ("stage2", "verify-stage2"):
        sp = sub.add_parser(name)
        sp.add_argument("root", type=Path)
        sp.add_argument("--arms", type=str, default=",".join(DEFAULT_STAGE2_ARMS))
        sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sp.add_argument("--smoke", action="store_true")
        sp.add_argument("--index", type=int)
        sp.add_argument("--list", action="store_true")
        if name == "stage2":
            sp.add_argument("--resume", action="store_true")

    for name in ("parity-m8b", "verify-parity"):
        sp = sub.add_parser(name)
        sp.add_argument("stage2_root", type=Path)
        sp.add_argument("parity_root", type=Path)
        sp.add_argument("--arms", type=str, required=True)
        sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sp.add_argument("--smoke", action="store_true")
        sp.add_argument("--index", type=int)
        if name == "parity-m8b":
            sp.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    if args.cmd == "project":
        emit(project_cost(args.device, args.steps))
        return

    if args.smoke and args.device != "cpu":
        parser.error("smoke runs on CPU only")
    _setup_determinism(args.device)

    if args.cmd in ("stage1", "verify-stage1"):
        plans = [
            stage1_cell_plan(seed, arm, args.device, args.smoke) for seed, arm in STAGE1_CELLS
        ]
        if args.list:
            for i, p in enumerate(plans):
                emit({"index": i, "name": p["name"], "arm_meta": p["arm_meta"]})
            return
        if args.cmd == "stage1":
            _check_root_entries(args.root, plans, parser)
        rows = []
        for i, plan in enumerate(plans):
            if args.index is not None and i != args.index:
                continue
            out = args.root / plan["name"]
            if args.cmd == "stage1" and not (args.resume and (out / "report.json").is_file()):
                if args.resume:
                    ec2_run.check_resume_cell(out)
                run_stage1_cell(args.root, plan)
            row = recount_stage1_cell(out, plan)
            rows.append(row)
            emit({"index": i, **row})
        if args.index is None:
            emit({"smoke": args.smoke, "stage1_ranking": ec4.rank_stage1_variants(rows)})
        return

    arms = _parse_stage2_arms(args.arms)
    seeds = ec4.STAGE2_SEEDS[:2] if args.smoke else ec4.STAGE2_SEEDS
    cells = tuple((seed, arm) for seed in seeds for arm in arms)
    if args.index is not None and not (0 <= args.index < len(cells)):
        parser.error(f"--index must be in 0..{len(cells) - 1}")

    if args.cmd in ("stage2", "verify-stage2"):
        plans = [stage2_cell_plan(seed, arm, args.device, args.smoke) for seed, arm in cells]
        if args.list:
            for i, p in enumerate(plans):
                emit({"index": i, "name": p["name"], "arm_meta": p["arm_meta"]})
            return
        if args.cmd == "stage2":
            _check_root_entries(args.root, plans, parser)
        rows = []
        for i, plan in enumerate(plans):
            if args.index is not None and i != args.index:
                continue
            out = args.root / plan["name"]
            if args.cmd == "stage2" and not (args.resume and (out / "report.json").is_file()):
                if args.resume:
                    ec2_run.check_resume_cell(out)
                run_stage2_cell(args.root, plan)
            row = recount_stage2_cell(out, plan)
            rows.append(row)
            emit({"index": i, **row})
        if args.index is None:
            emit(
                {
                    "smoke": args.smoke,
                    "decision": None if args.smoke else aggregate_stage2_decision(rows, arms),
                }
            )
        return

    # parity-m8b / verify-parity
    selected_indices = (
        [args.index] if args.index is not None else list(range(len(cells)))
    )
    plans_by_idx = {}
    for i in selected_indices:
        seed, arm = cells[i]
        s2_dir = args.stage2_root / f"ec4-s2-{seed}-{arm}"
        s2_rep = json.loads((s2_dir / "report.json").read_text())
        plans_by_idx[i] = parity_cell_plan(
            seed, arm, args.device, args.smoke, s2_rep["files"]["final.pt"]
        )
    if args.cmd == "parity-m8b":
        allowed = {f"ec4-s2b-{s}-{a}" for s, a in cells}
        _check_root_entries(
            args.parity_root, list(plans_by_idx.values()), parser, allowed_names=allowed
        )
    rows = []
    for i in selected_indices:
        plan = plans_by_idx[i]
        out = args.parity_root / plan["name"]
        if args.cmd == "parity-m8b" and not (args.resume and (out / "report.json").is_file()):
            if args.resume:
                ec2_run.check_resume_cell(out)
            run_parity_cell(args.stage2_root, args.parity_root, plan)
        row = recount_parity_cell(args.stage2_root, args.parity_root, plan)
        rows.append(row)
        emit({"index": i, **row})
    if args.index is None:
        emit(
            {
                "smoke": args.smoke,
                "parity_decision": (
                    None if args.smoke else aggregate_parity_decision(rows, arms)
                ),
            }
        )


if __name__ == "__main__":
    main()
