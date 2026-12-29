"""CLI runner, CPU exact calibrator, cost projector, and verifier for E-C Phase D (I-034 / X4)."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import ec2_run, ec4, ec4_run, ec6, ec6_solver as sol

TRAINABLE_ARMS = ec6.NEURAL_ARMS + ("query-only-prior", "structure-cue-audit")
DOWNSTREAM_ARMS = ec6.NEURAL_ARMS + ("exact-solver", "observed-only")


def sha256_file(path):
    return ec2_run.sha256_file(path)


def _code_hashes():
    base = Path(__file__).resolve().parent
    return {
        f: sha256_file(base / f)
        for f in ("ec2.py", "ec4.py", "ec4_run.py", "ec6_solver.py", "ec6.py", "ec6_run.py")
    }


def _arm_slug(arm):
    return arm.replace("-", "_")


def _digest_eval_suite(suite):
    h = hashlib.sha256()
    for fam in ec6.FAMILIES_TEST:
        for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
            for ep in suite["singles"][(fam, sn)]:
                h.update(ec6.digest_episode(ep))
        for pn in ec6.SLICES_PAIR:
            for pair in suite["pairs"][(fam, pn)]:
                for ep in pair.side_a:
                    h.update(ec6.digest_episode(ep))
                for ep in pair.side_b:
                    h.update(ec6.digest_episode(ep))
    return h.hexdigest()


def _load_frozen_core(core_root, core_arm, seed, expected_sha, device):
    ckpt = core_root / f"ec4-s2-{seed}-{core_arm}" / "final.pt"
    if not ckpt.is_file():
        raise ValueError(f"missing frozen core checkpoint {ckpt}")
    actual_sha = sha256_file(ckpt)
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f"core checkpoint sha mismatch {ckpt}: {actual_sha} != {expected_sha}")
    core = ec4.build_model(core_arm, seed, device)
    state = torch.load(ckpt, map_location=device, weights_only=True)
    core.load_state_dict(state, strict=True)
    core.eval()
    for p in core.parameters():
        p.requires_grad_(False)
    return core


def seed_plan(
    seed,
    core_arm,
    device,
    smoke,
    *,
    core_final_sha256,
    stage1_manifest_sha256=None,
):
    return {
        "name": f"ec6-x4-{seed}-{core_arm}",
        "seed": int(seed),
        "core_arm": core_arm,
        "core_arm_meta": ec4.arm_metadata(core_arm),
        "core_final_sha256": core_final_sha256,
        "stage1_manifest_sha256": stage1_manifest_sha256,
        "device": device,
        "smoke": bool(smoke),
        "pool_per_slice": ec6.SMOKE_POOL_PER_SLICE if smoke else ec6.TRAIN_POOL_PER_SLICE,
        "train_steps": ec6.SMOKE_STEPS if smoke else ec6.TRAIN_STEPS,
        "batch_size": 16 if smoke else ec6.BATCH_SIZE,
        "code_hashes": _code_hashes(),
    }


def _predict_arm(arm, episodes, models, train_pool, device, *, shuffle_rng=None):
    if arm == "exact-solver":
        return ec6.predict_exact_solver(episodes)
    if arm == "observed-only":
        return ec6.predict_observed_only(episodes)
    if arm == "always-abstain":
        return ec6.predict_always_abstain(episodes)
    if arm == "missing-symbol":
        return ec6.predict_missing_symbol(episodes)
    if arm == "endpoint-copy":
        return ec6.predict_endpoint_copy(episodes)
    if arm == "one-round-join":
        return ec6.predict_one_round_join(episodes)
    if arm == "per-stratum-majority":
        return ec6.predict_per_stratum_majority(episodes, train_pool)
    if arm == "shuffle-ablation":
        return ec6.predict_neural(
            models["set-inducer"],
            "set-inducer",
            episodes,
            device,
            shuffle_pool=train_pool,
            shuffle_rng=shuffle_rng,
        )
    return ec6.predict_neural(models[arm], arm, episodes, device)


def _score_structure_cue_det_audit(singles_arrays, suite):
    """Audit whether balanced binary structure-cue head separates det vs ambig in matched pairs."""
    out = {}
    for label, det_sn, amb_sn in (
        ("d1_partial_matched", "d1_partial_line", "d1_partial_ambig"),
        ("d2_hop1_matched", "d2_hop1", "d2_ambig"),
    ):
        det_correct = 0
        det_total = 0
        amb_correct = 0
        amb_total = 0
        for fam in ec6.FAMILIES_TEST:
            p_det = singles_arrays[f"structure-cue-audit__{fam}__{det_sn}__bin_det"]
            p_amb = singles_arrays[f"structure-cue-audit__{fam}__{amb_sn}__bin_det"]
            det_correct += int((p_det == 1).sum())
            det_total += int(len(p_det))
            amb_correct += int((p_amb == 0).sum())
            amb_total += int(len(p_amb))
        tpr = det_correct / max(1, det_total)
        tnr = amb_correct / max(1, amb_total)
        out[label] = {
            "det_recall": float(tpr),
            "amb_specificity": float(tnr),
            "balanced_det_acc": float(0.5 * (tpr + tnr)),
            "n_det": det_total,
            "n_amb": amb_total,
        }
    return out


def _score_arm_seed_gates(arm, arm_singles, arm_pairs, ds_metrics):
    """Compute Stage A (1-hop + D1 + pairs + downstream) and Stage B (+ hops 2..4) seed gates."""
    stage_a_det_ok = all(
        arm_singles[fam][sn]["exact_acc"] >= 0.95
        for fam in ec6.FAMILIES_TEST
        for sn in ("d1_7of8", "d1_partial_line", "d2_hop1")
    )
    stage_b_hops_ok = all(
        arm_singles[fam][sn]["exact_acc"] >= 0.95
        for fam in ec6.FAMILIES_TEST
        for sn in ("d2_hop2", "d2_hop3", "d2_hop4")
    )
    amb_ok = all(
        arm_singles[fam][sn]["abstain_rate"] >= 0.95
        and arm_singles[fam][sn]["high_conf_wrong_rate"] <= 0.01
        for fam in ec6.FAMILIES_TEST
        for sn in ec6.SLICES_AMBIG
    )
    pair_ok = all(
        arm_pairs[fam][pn]["pair_exact_rate"] >= 0.95
        for fam in ec6.FAMILIES_TEST
        for pn in ec6.SLICES_PAIR
    )
    if ds_metrics is not None:
        ds_ok = (
            ds_metrics["with_induced_target"]["joint_rate"] >= 0.95
            and ds_metrics["with_induced_retained"]["n_regressions"] == 0
            and ds_metrics["removed_target"]["explicit_missing_rate"] == 1.0
            and ds_metrics["removed_target"]["joint_rate"] == 0.0
        )
    else:
        ds_ok = False
    stage_a_pass = bool(stage_a_det_ok and amb_ok and pair_ok and ds_ok)
    stage_b_pass = bool(stage_a_pass and stage_b_hops_ok)
    return {
        "stage_a_det_ok": stage_a_det_ok,
        "stage_b_hops_ok": stage_b_hops_ok,
        "amb_ok": amb_ok,
        "pair_ok": pair_ok,
        "downstream_ok": ds_ok,
        "stage_a_pass": stage_a_pass,
        "stage_b_pass": stage_b_pass,
    }


def _downstream_episodes(suite):
    """Collect unseen-algebra determined episodes for downstream masked B6b-B evaluation."""
    eps = []
    for fam in ec6.FAMILIES_TEST:
        eps.extend(suite["singles"][(fam, "d1_partial_line")])
        eps.extend(suite["singles"][(fam, "d2_hop1")])
    return eps


def run_seed_cell(root, core_root, plan):
    out = root / plan["name"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    device = plan["device"]
    seed = plan["seed"]
    core_arm = plan["core_arm"]
    core = _load_frozen_core(core_root, core_arm, seed, plan["core_final_sha256"], device)

    pool_full, pool_stats = ec6.generate_train_pool(
        seed, per_slice=plan["pool_per_slice"], group_only=False
    )
    pool_grp, grp_stats = ec6.generate_train_pool(
        seed, per_slice=plan["pool_per_slice"], group_only=True
    )
    suite = ec6.generate_eval_suite(seed, smoke=plan["smoke"])

    models = {}
    param_counts = {"frozen_core": ec6.count_params(core)}
    files = {}

    for arm in TRAINABLE_ARMS:
        slug = _arm_slug(arm)
        m = ec6.build_inducer(arm, seed, device)
        param_counts[arm] = ec6.count_params(m)
        trace_lines = []
        pool_use = pool_grp if arm == "set-inducer-group-only" else pool_full
        ec6.train_model_on_pool(
            m,
            arm,
            pool_use,
            seed,
            plan["train_steps"],
            plan["batch_size"],
            device,
            lambda rec, buf=trace_lines: buf.append(json.dumps(rec, sort_keys=True)),
        )
        pt_p = out / f"{slug}.pt"
        tr_p = out / f"{slug}_trace.jsonl"
        torch.save(m.state_dict(), pt_p)
        tr_p.write_text("\n".join(trace_lines) + "\n")
        files[pt_p.name] = sha256_file(pt_p)
        files[tr_p.name] = sha256_file(tr_p)
        models[arm] = m

    # Evaluate all 15 arms on singles and pairs, saving raw arrays to NPZ.
    singles_arrs = {}
    pairs_arrs = {}
    singles_metrics = {a: {f: {} for f in ec6.FAMILIES_TEST} for a in ec6.ALL_ARMS}
    pairs_metrics = {a: {f: {} for f in ec6.FAMILIES_TEST} for a in ec6.ALL_ARMS}
    shuffle_rng = np.random.default_rng(seed * 211 + 706281)

    for fam in ec6.FAMILIES_TEST:
        for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
            eps = suite["singles"][(fam, sn)]
            tgts = np.array([e.target for e in eps], dtype=np.int64)
            singles_arrs[f"gt__{fam}__{sn}__targets"] = tgts
            is_amb = sn in ec6.SLICES_AMBIG
            for arm in ec6.ALL_ARMS:
                preds, confs = _predict_arm(
                    arm, eps, models, pool_full, device, shuffle_rng=shuffle_rng
                )
                singles_arrs[f"{arm}__{fam}__{sn}__preds"] = preds
                singles_arrs[f"{arm}__{fam}__{sn}__confs"] = confs
                singles_metrics[arm][fam][sn] = ec6.score_single_predictions(
                    preds, confs, tgts, is_ambiguous=is_amb
                )
                if arm == "structure-cue-audit":
                    singles_arrs[f"{arm}__{fam}__{sn}__bin_det"] = (
                        ec6.predict_structure_cue_binary_det(models[arm], eps, device)
                    )
                if arm == "query-only-prior" and not is_amb:
                    fv = ec6.predict_query_prior_forced_val(models[arm], eps, device)
                    singles_arrs[f"{arm}__{fam}__{sn}__forced_val"] = fv
                    singles_metrics[arm][fam][sn]["forced_commit_value_acc"] = float(
                        (fv == tgts).mean()
                    )

        for pn in ec6.SLICES_PAIR:
            peps = suite["pairs"][(fam, pn)]
            if pn == "pair_d2_binding_swap":
                ea = [e for p in peps for e in p.side_a]
                eb = [e for p in peps for e in p.side_b]
                ta = np.array([[e.target for e in p.side_a] for p in peps], dtype=np.int64)
                tb = np.array([[e.target for e in p.side_b] for p in peps], dtype=np.int64)
            else:
                ea = [p.side_a[0] for p in peps]
                eb = [p.side_b[0] for p in peps]
                ta = np.array([e.target for e in ea], dtype=np.int64)
                tb = np.array([e.target for e in eb], dtype=np.int64)
            pairs_arrs[f"gt__{fam}__{pn}__ta"] = ta
            pairs_arrs[f"gt__{fam}__{pn}__tb"] = tb
            for arm in ec6.ALL_ARMS:
                pa = _predict_arm(arm, ea, models, pool_full, device, shuffle_rng=shuffle_rng)[0]
                pb = _predict_arm(arm, eb, models, pool_full, device, shuffle_rng=shuffle_rng)[0]
                if pn == "pair_d2_binding_swap":
                    pa = pa.reshape(len(peps), 3)
                    pb = pb.reshape(len(peps), 3)
                pairs_arrs[f"{arm}__{fam}__{pn}__pa"] = pa
                pairs_arrs[f"{arm}__{fam}__{pn}__pb"] = pb
                pairs_metrics[arm][fam][pn] = ec6.score_pair_predictions(pa, ta, pb, tb, pn)

    # Downstream masked frozen B6b-B execution across unseen algebras.
    ds_eps = _downstream_episodes(suite)
    ds_arrs = {}
    ds_metrics = {}
    for arm in DOWNSTREAM_ARMS:
        preds = np.concatenate(
            [
                singles_arrs[f"{arm}__{fam}__{sn}__preds"]
                for fam in ec6.FAMILIES_TEST
                for sn in ("d1_partial_line", "d2_hop1")
            ]
        )
        m_ds, raw_ds = ec6.evaluate_downstream_masked(core, ds_eps, preds, seed, device)
        ds_metrics[arm] = m_ds
        if "gt__tgt_answer" not in ds_arrs:
            for tag, b_obj in (("tgt", raw_ds["ds_tgt"]), ("ret", raw_ds["ds_ret"])):
                ds_arrs[f"gt__{tag}_answer"] = b_obj.answer_gt
                ds_arrs[f"gt__{tag}_lengths"] = b_obj.lengths
                ds_arrs[f"gt__{tag}_route"] = b_obj.route_gt
        for rtag in ("out_ind_tgt", "out_ind_ret", "out_rem_tgt", "out_swap_tgt", "out_sol_tgt"):
            for k in ("pred", "stopped", "missing_hit", "stop_step", "addr"):
                ds_arrs[f"{arm}__{rtag}__{k}"] = raw_ds[rtag][k]

    for fname, arrs in (
        ("singles.npz", singles_arrs),
        ("pairs.npz", pairs_arrs),
        ("downstream.npz", ds_arrs),
    ):
        npz_p = out / fname
        np.savez_compressed(npz_p, **arrs)
        files[fname] = sha256_file(npz_p)

    struct_audit = _score_structure_cue_det_audit(singles_arrs, suite)
    gates = {
        arm: _score_arm_seed_gates(
            arm, singles_metrics[arm], pairs_metrics[arm], ds_metrics.get(arm)
        )
        for arm in ec6.ALL_ARMS
    }

    report = {
        "plan": plan,
        "param_counts": param_counts,
        "train_pool_digest": ec6.digest_pool(pool_full),
        "train_pool_group_only_digest": ec6.digest_pool(pool_grp),
        "eval_suite_digest": _digest_eval_suite(suite),
        "rejection_stats": {
            "train_full": pool_stats,
            "train_group_only": grp_stats,
            "eval": suite["rejection_stats"],
        },
        "files": files,
        "structure_cue_det_audit": struct_audit,
        "singles": singles_metrics,
        "pairs": pairs_metrics,
        "downstream": ds_metrics,
        "gates": gates,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def recount_seed_cell(out, core_root, plan):
    """Independently verify digests, checkpoints, raw NPZ arrays, and recompute all metrics."""
    saved_plan = json.loads((out / "plan.json").read_text())
    if saved_plan != plan:
        raise ValueError(f"plan mismatch in {out}")
    report = json.loads((out / "report.json").read_text())
    if report.get("plan") != plan:
        raise ValueError(f"report plan mismatch in {out}")

    core = _load_frozen_core(
        core_root, plan["core_arm"], plan["seed"], plan["core_final_sha256"], "cpu"
    )
    expected_files = {"singles.npz", "pairs.npz", "downstream.npz"}
    for arm in TRAINABLE_ARMS:
        slug = _arm_slug(arm)
        expected_files.add(f"{slug}.pt")
        expected_files.add(f"{slug}_trace.jsonl")
    if set(report["files"].keys()) != expected_files:
        raise ValueError(f"unexpected file hash set in {out}")
    if {p.name for p in out.iterdir()} != (expected_files | {"plan.json", "report.json"}):
        raise ValueError(f"unexpected directory entries in {out}")
    for fname, exp_sha in report["files"].items():
        if sha256_file(out / fname) != exp_sha:
            raise ValueError(f"file hash mismatch {out / fname}")

    # Verify checkpoints, param counts, and trace cadences.
    exp_params = {"frozen_core": ec6.count_params(core)}
    exp_cadence = [
        s for s in range(1, plan["train_steps"] + 1)
        if s == 1 or s % 400 == 0 or s == plan["train_steps"]
    ]
    for arm in TRAINABLE_ARMS:
        slug = _arm_slug(arm)
        m = ec6.build_inducer(arm, plan["seed"], "cpu")
        exp_params[arm] = ec6.count_params(m)
        m.load_state_dict(
            torch.load(out / f"{slug}.pt", map_location="cpu", weights_only=True), strict=True
        )
        t_lines = [
            ln for ln in (out / f"{slug}_trace.jsonl").read_text().splitlines() if ln.strip()
        ]
        if [json.loads(ln)["step"] for ln in t_lines] != exp_cadence:
            raise ValueError(f"trace cadence mismatch for {arm} in {out}")
    if report["param_counts"] != exp_params:
        raise ValueError(f"param_counts mismatch in {out}")

    # Regenerate certified pools and eval suite and verify exact digests!
    pool_full, _ = ec6.generate_train_pool(
        plan["seed"], per_slice=plan["pool_per_slice"], group_only=False
    )
    pool_grp, _ = ec6.generate_train_pool(
        plan["seed"], per_slice=plan["pool_per_slice"], group_only=True
    )
    suite = ec6.generate_eval_suite(plan["seed"], smoke=plan["smoke"])
    if report["train_pool_digest"] != ec6.digest_pool(pool_full):
        raise ValueError(f"train_pool_digest mismatch in {out}")
    if report["train_pool_group_only_digest"] != ec6.digest_pool(pool_grp):
        raise ValueError(f"train_pool_group_only_digest mismatch in {out}")
    if report["eval_suite_digest"] != _digest_eval_suite(suite):
        raise ValueError(f"eval_suite_digest mismatch in {out}")

    # Recompute EVERY single, pair, structure-cue, and downstream metric from raw NPZ arrays!
    re_singles = {a: {f: {} for f in ec6.FAMILIES_TEST} for a in ec6.ALL_ARMS}
    with np.load(out / "singles.npz") as zs:
        for fam in ec6.FAMILIES_TEST:
            for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
                exp_tgts = np.array([e.target for e in suite["singles"][(fam, sn)]], dtype=np.int64)
                ec2_run._check_gt_array(
                    zs[f"gt__{fam}__{sn}__targets"], exp_tgts, f"{fam}:{sn}:targets"
                )
                is_amb = sn in ec6.SLICES_AMBIG
                for arm in ec6.ALL_ARMS:
                    re_singles[arm][fam][sn] = ec6.score_single_predictions(
                        zs[f"{arm}__{fam}__{sn}__preds"],
                        zs[f"{arm}__{fam}__{sn}__confs"],
                        exp_tgts,
                        is_ambiguous=is_amb,
                    )
                    if arm == "query-only-prior" and not is_amb:
                        fv = zs[f"{arm}__{fam}__{sn}__forced_val"]
                        re_singles[arm][fam][sn]["forced_commit_value_acc"] = float(
                            (fv == exp_tgts).mean()
                        )
        re_struct_audit = _score_structure_cue_det_audit(zs, suite)

    if report["singles"] != re_singles:
        raise ValueError(f"recomputed singles mismatch in {out}")
    if report["structure_cue_det_audit"] != re_struct_audit:
        raise ValueError(f"recomputed structure_cue_det_audit mismatch in {out}")

    re_pairs = {a: {f: {} for f in ec6.FAMILIES_TEST} for a in ec6.ALL_ARMS}
    with np.load(out / "pairs.npz") as zp:
        for fam in ec6.FAMILIES_TEST:
            for pn in ec6.SLICES_PAIR:
                peps = suite["pairs"][(fam, pn)]
                if pn == "pair_d2_binding_swap":
                    exp_ta = np.array([[e.target for e in p.side_a] for p in peps], dtype=np.int64)
                    exp_tb = np.array([[e.target for e in p.side_b] for p in peps], dtype=np.int64)
                else:
                    exp_ta = np.array([p.side_a[0].target for p in peps], dtype=np.int64)
                    exp_tb = np.array([p.side_b[0].target for p in peps], dtype=np.int64)
                ec2_run._check_gt_array(zp[f"gt__{fam}__{pn}__ta"], exp_ta, f"{fam}:{pn}:ta")
                ec2_run._check_gt_array(zp[f"gt__{fam}__{pn}__tb"], exp_tb, f"{fam}:{pn}:tb")
                for arm in ec6.ALL_ARMS:
                    re_pairs[arm][fam][pn] = ec6.score_pair_predictions(
                        zp[f"{arm}__{fam}__{pn}__pa"],
                        exp_ta,
                        zp[f"{arm}__{fam}__{pn}__pb"],
                        exp_tb,
                        pn,
                    )
    if report["pairs"] != re_pairs:
        raise ValueError(f"recomputed pairs mismatch in {out}")

    # Recompute downstream masked B6b-B metrics from raw arrays + independently rebuilt GT graphs.
    ds_eps = _downstream_episodes(suite)
    rng_ds = np.random.default_rng(plan["seed"] * 193 + 506281)
    ds_tgt = ec6._build_downstream_graphs(ds_eps, rng_ds, use_target=True, k=12)
    ds_ret = ec6._build_downstream_graphs(ds_eps, rng_ds, use_target=False, k=12)
    re_ds = {}
    with np.load(out / "downstream.npz") as zd:
        ec2_run._check_gt_array(zd["gt__tgt_answer"], ds_tgt.answer_gt, "ds tgt answer")
        ec2_run._check_gt_array(zd["gt__tgt_lengths"], ds_tgt.lengths, "ds tgt lengths")
        ec2_run._check_gt_array(zd["gt__tgt_route"], ds_tgt.route_gt, "ds tgt route")
        ec2_run._check_gt_array(zd["gt__ret_answer"], ds_ret.answer_gt, "ds ret answer")
        ec2_run._check_gt_array(zd["gt__ret_lengths"], ds_ret.lengths, "ds ret lengths")
        ec2_run._check_gt_array(zd["gt__ret_route"], ds_ret.route_gt, "ds ret route")
        # Baseline retained exact mask from exact-solver / observed-only base rollout on CPU.
        base_mask = np.ones((len(ds_eps), ec6.N_STATES, ec6.N_STATES), dtype=np.bool_)
        for i, ep in enumerate(ds_eps):
            base_mask[i, ep.q_s, ep.q_op] = False
        base_ret_out = ec6.rollout_masked_b6b(core, ds_ret, base_mask, ds_ret.table, "cpu")
        base_ret_ok = (
            (base_ret_out["pred"] == ds_ret.answer_gt)
            & (base_ret_out["stop_step"] == ds_ret.lengths)
            & np.all(base_ret_out["addr"] == ds_ret.route_gt, axis=1)
        )
        sol_ret_out = ec6.rollout_masked_b6b(
            core, ds_ret, np.ones_like(base_mask), ds_ret.table, "cpu"
        )
        sol_ret_score = ec6.score_downstream_rollout(sol_ret_out, ds_ret)

        def _load_out(arm, rtag):
            return {
                k: zd[f"{arm}__{rtag}__{k}"]
                for k in ("pred", "stopped", "missing_hit", "stop_step", "addr")
            }

        for arm in DOWNSTREAM_ARMS:
            o_ind_t = _load_out(arm, "out_ind_tgt")
            o_ind_r = _load_out(arm, "out_ind_ret")
            o_rem_t = _load_out(arm, "out_rem_tgt")
            o_swp_t = _load_out(arm, "out_swap_tgt")
            o_sol_t = _load_out(arm, "out_sol_tgt")
            ind_ret_ok = (
                (o_ind_r["pred"] == ds_ret.answer_gt)
                & (o_ind_r["stop_step"] == ds_ret.lengths)
                & np.all(o_ind_r["addr"] == ds_ret.route_gt, axis=1)
            )
            re_ds[arm] = {
                "with_induced_target": ec6.score_downstream_rollout(o_ind_t, ds_tgt),
                "with_induced_retained": {
                    **ec6.score_downstream_rollout(o_ind_r, ds_ret),
                    "n_regressions": int((base_ret_ok & (~ind_ret_ok)).sum()),
                },
                "removed_target": ec6.score_downstream_rollout(o_rem_t, ds_tgt),
                "swapped_target": ec6.score_downstream_rollout(o_swp_t, ds_tgt),
                "with_exact_solver_target": ec6.score_downstream_rollout(o_sol_t, ds_tgt),
                "with_exact_solver_retained": sol_ret_score,
            }
    if report["downstream"] != re_ds:
        raise ValueError(f"recomputed downstream mismatch in {out}")

    re_gates = {
        arm: _score_arm_seed_gates(arm, re_singles[arm], re_pairs[arm], re_ds.get(arm))
        for arm in ec6.ALL_ARMS
    }
    if report["gates"] != re_gates:
        raise ValueError(f"recomputed gates mismatch in {out}")

    return {
        "name": plan["name"],
        "seed": plan["seed"],
        "core_arm": plan["core_arm"],
        "report_sha256": sha256_file(out / "report.json"),
        "param_counts": exp_params,
        "structure_cue_det_audit": re_struct_audit,
        "singles": re_singles,
        "pairs": re_pairs,
        "downstream": re_ds,
        "gates": re_gates,
    }


def aggregate_decision(rows):
    """Enforce all 7 control validity rules and separate raw threshold_pass from x4_valid_pass."""
    if not rows:
        raise ValueError("empty rows in aggregate_decision")

    def _mean_det_acc(arm):
        vals = [
            r["singles"][arm][fam][sn]["exact_acc"]
            for r in rows
            for fam in ec6.FAMILIES_TEST
            for sn in ec6.SLICES_DET
        ]
        return float(np.mean(vals))

    exact_solver_perfect = all(
        r["gates"]["exact-solver"]["stage_b_pass"]
        and all(
            r["singles"]["exact-solver"][fam][sn]["exact_acc"] == 1.0
            for fam in ec6.FAMILIES_TEST
            for sn in ec6.SLICES_DET
        )
        and all(
            r["singles"]["exact-solver"][fam][sn]["abstain_rate"] == 1.0
            for fam in ec6.FAMILIES_TEST
            for sn in ec6.SLICES_AMBIG
        )
        and all(
            r["pairs"]["exact-solver"][fam][pn]["pair_exact_rate"] == 1.0
            for fam in ec6.FAMILIES_TEST
            for pn in ec6.SLICES_PAIR
        )
        and r["downstream"]["exact-solver"]["with_induced_target"]["joint_rate"] == 1.0
        and r["downstream"]["exact-solver"]["with_induced_retained"]["n_regressions"] == 0
        and r["downstream"]["exact-solver"]["removed_target"]["explicit_missing_rate"] == 1.0
        and r["downstream"]["exact-solver"]["swapped_target"]["joint_rate"] == 0.0
        for r in rows
    )

    observed_only_zero = all(
        all(
            r["singles"]["observed-only"][fam][sn]["exact_acc"] == 0.0
            and r["singles"]["observed-only"][fam][sn]["n_committed"] == 0
            for fam in ec6.FAMILIES_TEST
            for sn in ec6.SLICES_DET
        )
        for r in rows
    )

    q_prior_mean = _mean_det_acc("query-only-prior")
    q_prior_forced = float(
        np.mean(
            [
                r["singles"]["query-only-prior"][fam][sn].get(
                    "forced_commit_value_acc",
                    r["singles"]["query-only-prior"][fam][sn]["exact_acc"],
                )
                for r in rows
                for fam in ec6.FAMILIES_TEST
                for sn in ec6.SLICES_DET
            ]
        )
    )
    maj_mean = _mean_det_acc("per-stratum-majority")
    query_prior_ok = (q_prior_mean < 0.25) and (q_prior_forced < 0.25)
    maj_ok = maj_mean < 0.25

    missing_sym_ok = all(
        all(r["singles"]["missing-symbol"][fam]["d1_7of8"]["exact_acc"] == 1.0
            for fam in ec6.FAMILIES_TEST)
        and all(
            r["singles"]["missing-symbol"][fam][sn]["exact_acc"] == 0.0
            for fam in ec6.FAMILIES_TEST
            for sn in ("d1_partial_line", "d2_hop1", "d2_hop2", "d2_hop3", "d2_hop4")
        )
        for r in rows
    )

    endpoint_copy_ok = all(
        all(
            r["singles"]["endpoint-copy"][fam][sn]["exact_acc"] < 0.50
            for fam in ec6.FAMILIES_TEST
            for sn in ("d2_hop1", "d2_hop2", "d2_hop3", "d2_hop4")
        )
        and all(
            r["pairs"]["endpoint-copy"][fam]["pair_d2_binding_swap"]["pair_exact_rate"] == 0.0
            for fam in ec6.FAMILIES_TEST
        )
        for r in rows
    )

    one_round_join_ok = all(
        all(
            r["singles"]["one-round-join"][fam][sn]["exact_acc"] == 0.0
            for fam in ec6.FAMILIES_TEST
            for sn in ("d1_7of8", "d1_partial_line", "d2_hop2", "d2_hop3", "d2_hop4")
        )
        for r in rows
    )

    run_valid = bool(
        exact_solver_perfect
        and observed_only_zero
        and query_prior_ok
        and maj_ok
        and missing_sym_ok
        and endpoint_copy_ok
        and one_round_join_ok
    )

    arms_out = {}
    for arm in ec6.ALL_ARMS:
        sa_seeds = [r["seed"] for r in rows if r["gates"][arm]["stage_a_pass"]]
        sb_seeds = [r["seed"] for r in rows if r["gates"][arm]["stage_b_pass"]]
        sa_thresh = len(sa_seeds) >= 7
        sb_thresh = len(sb_seeds) >= 7
        arms_out[arm] = {
            "n_seeds": len(rows),
            "stage_a_pass_seeds": sa_seeds,
            "stage_a_n_pass": len(sa_seeds),
            "stage_a_threshold_pass": sa_thresh,
            "stage_a_valid_pass": bool(run_valid and sa_thresh),
            "stage_b_pass_seeds": sb_seeds,
            "stage_b_n_pass": len(sb_seeds),
            "stage_b_threshold_pass": sb_thresh,
            "stage_b_valid_pass": bool(run_valid and sb_thresh),
        }
    return {
        "run_valid": run_valid,
        "controls": {
            "exact_solver_perfect_all_trials": exact_solver_perfect,
            "observed_only_zero_unobserved": observed_only_zero,
            "query_only_prior_mean_det_acc": round(q_prior_mean, 4),
            "query_only_prior_forced_val_acc": round(q_prior_forced, 4),
            "query_only_prior_below_25pct": query_prior_ok,
            "per_stratum_majority_mean_det_acc": round(maj_mean, 4),
            "per_stratum_majority_below_25pct": maj_ok,
            "missing_symbol_isolated": missing_sym_ok,
            "endpoint_copy_defeated": endpoint_copy_ok,
            "one_round_join_isolated": one_round_join_ok,
        },
        "arms": arms_out,
    }


def calibrate_cpu(seed=891601, *, smoke=False):
    """Run CPU-only exact solver + isotopy + baseline + structural-cue leak calibration (#6281)."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t0 = perf_counter()

    bank = ec6.isotopy_split_tables()
    isotopy_checks = {
        "groups_disjoint": bank["train_group_orders"].isdisjoint(bank["test_group_orders"]),
        "rand_latin_disjoint_from_val_test": bank["train_random_sigs"].isdisjoint(
            bank["val_sigs"] | bank["test_sigs"]
        ),
        "n_train_groups": int(len(bank["train_groups"])),
        "n_train_loops": int(len(bank["train_loops"])),
        "n_train_random_latin": int(len(bank["train_random_latin"])),
        "n_val_loops": int(len(bank["val_loops"])),
        "n_test_loops": int(len(bank["test_loops"])),
    }

    # Explicit inconsistent 3rd-output solver probe.
    obs_inc = [(0, (1,), 2), (3, (1,), 2)]
    c_inc = sol.solve_query(obs_inc, 4, 1)
    sol.verify_certificate(obs_inc, 4, 1, c_inc)

    per_slice = ec6.SMOKE_POOL_PER_SLICE if smoke else 120
    pool, pool_stats = ec6.generate_train_pool(seed, per_slice=per_slice, group_only=False)
    suite = ec6.generate_eval_suite(seed, smoke=smoke)

    # Train query-only-prior and structure-cue-audit on CPU to audit target/structure leakage.
    audit_steps = 20 if smoke else 300
    models = {}
    for arm in ("query-only-prior", "structure-cue-audit"):
        m = ec6.build_inducer(arm, seed, "cpu")
        ec6.train_model_on_pool(m, arm, pool, seed, audit_steps, 64, "cpu", lambda _: None)
        models[arm] = m

    cal_arms = (
        "exact-solver",
        "observed-only",
        "always-abstain",
        "missing-symbol",
        "endpoint-copy",
        "one-round-join",
        "query-only-prior",
        "per-stratum-majority",
        "structure-cue-audit",
    )
    singles_arrs = {}
    singles_summary = {a: {} for a in cal_arms}
    q_forced_vals = []
    for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
        is_amb = sn in ec6.SLICES_AMBIG
        for arm in cal_arms:
            fam_vals = []
            for fam in ec6.FAMILIES_TEST:
                eps = suite["singles"][(fam, sn)]
                tgts = np.array([e.target for e in eps], dtype=np.int64)
                p, c = _predict_arm(arm, eps, models, pool, "cpu")
                singles_arrs[f"{arm}__{fam}__{sn}__preds"] = p
                if arm == "structure-cue-audit":
                    singles_arrs[f"{arm}__{fam}__{sn}__bin_det"] = (
                        ec6.predict_structure_cue_binary_det(models[arm], eps, "cpu")
                    )
                if arm == "query-only-prior" and not is_amb:
                    fv = ec6.predict_query_prior_forced_val(models[arm], eps, "cpu")
                    q_forced_vals.append(float((fv == tgts).mean()))
                sc = ec6.score_single_predictions(p, c, tgts, is_ambiguous=is_amb)
                fam_vals.append(sc["abstain_rate"] if is_amb else sc["exact_acc"])
            singles_summary[arm][sn] = round(float(np.mean(fam_vals)), 4)

    pairs_summary = {a: {} for a in cal_arms}
    for pn in ec6.SLICES_PAIR:
        for arm in cal_arms:
            fam_vals = []
            for fam in ec6.FAMILIES_TEST:
                peps = suite["pairs"][(fam, pn)]
                if pn == "pair_d2_binding_swap":
                    ea = [e for p in peps for e in p.side_a]
                    eb = [e for p in peps for e in p.side_b]
                    pa = _predict_arm(arm, ea, models, pool, "cpu")[0].reshape(len(peps), 3)
                    pb = _predict_arm(arm, eb, models, pool, "cpu")[0].reshape(len(peps), 3)
                    ta = np.array([[e.target for e in p.side_a] for p in peps], dtype=np.int64)
                    tb = np.array([[e.target for e in p.side_b] for p in peps], dtype=np.int64)
                else:
                    ea = [p.side_a[0] for p in peps]
                    eb = [p.side_b[0] for p in peps]
                    pa = _predict_arm(arm, ea, models, pool, "cpu")[0]
                    pb = _predict_arm(arm, eb, models, pool, "cpu")[0]
                    ta = np.array([e.target for e in ea], dtype=np.int64)
                    tb = np.array([e.target for e in eb], dtype=np.int64)
                sc = ec6.score_pair_predictions(pa, ta, pb, tb, pn)
                fam_vals.append(sc["pair_exact_rate"])
            pairs_summary[arm][pn] = round(float(np.mean(fam_vals)), 4)

    struct_det = _score_structure_cue_det_audit(singles_arrs, suite)
    q_mean = float(np.mean([singles_summary["query-only-prior"][sn] for sn in ec6.SLICES_DET]))
    q_forced_mean = float(np.mean(q_forced_vals))
    s_val_mean = float(
        np.mean([singles_summary["structure-cue-audit"][sn] for sn in ec6.SLICES_DET])
    )
    cal_ok = bool(
        isotopy_checks["groups_disjoint"]
        and isotopy_checks["rand_latin_disjoint_from_val_test"]
        and c_inc.label == "inconsistent"
        and all(
            singles_summary["exact-solver"][sn] == 1.0
            for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG
        )
        and all(pairs_summary["exact-solver"][pn] == 1.0 for pn in ec6.SLICES_PAIR)
        and all(singles_summary["observed-only"][sn] == 0.0 for sn in ec6.SLICES_DET)
        and singles_summary["missing-symbol"]["d1_7of8"] == 1.0
        and all(
            singles_summary["missing-symbol"][sn] == 0.0
            for sn in ("d1_partial_line", "d2_hop1", "d2_hop2", "d2_hop3", "d2_hop4")
        )
        and singles_summary["one-round-join"]["d2_hop1"] == 1.0
        and all(
            singles_summary["one-round-join"][sn] == 0.0
            for sn in ("d1_7of8", "d1_partial_line", "d2_hop2", "d2_hop3", "d2_hop4")
        )
        and pairs_summary["endpoint-copy"]["pair_d2_binding_swap"] == 0.0
        and q_mean < 0.25
        and q_forced_mean < 0.25
        and s_val_mean < 0.25
    )
    return {
        "seed": seed,
        "smoke": smoke,
        "elapsed_s": round(perf_counter() - t0, 2),
        "calibration_ok": cal_ok,
        "inconsistent_probe_label": c_inc.label,
        "isotopy_checks": isotopy_checks,
        "query_only_prior_mean_det_acc": round(q_mean, 4),
        "query_only_prior_forced_val_acc": round(q_forced_mean, 4),
        "structure_cue_value_mean_det_acc": round(s_val_mean, 4),
        "structure_cue_det_audit": struct_det,
        "singles_mean_across_families": singles_summary,
        "pairs_mean_across_families": pairs_summary,
        "rejection_stats_eval": suite["rejection_stats"],
    }


def project_cost(device, steps=12, core_arm="B6b-B"):
    """Report itemized on-device cost lines (two recounts included; reporting-only, no cap)."""
    ec4.parse_arm(core_arm)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    # 1. Episode generation (scale smoke pool to full 400/slice x 2 pools + full eval suite).
    t0 = perf_counter()
    pool_s, _ = ec6.generate_train_pool(
        891601, per_slice=ec6.SMOKE_POOL_PER_SLICE, group_only=False
    )
    dt_pool_s = perf_counter() - t0
    pool_full_1seed_s = dt_pool_s * (ec6.TRAIN_POOL_PER_SLICE / ec6.SMOKE_POOL_PER_SLICE) * 2.0

    t0 = perf_counter()
    suite_s = ec6.generate_eval_suite(891601, smoke=True)
    dt_suite_s = perf_counter() - t0
    eval_suite_1seed_s = dt_suite_s * 4.0  # full is 64/64/32 vs smoke 16/16/8
    ep_gen_1seed_s = pool_full_1seed_s + eval_suite_1seed_s
    ep_gen_8_min = 8.0 * ep_gen_1seed_s / 60.0

    # 2. Inducer training (all 5 neural arms x 4,000 steps x 8 seeds).
    ind_1seed_s = 0.0
    for arm in ec6.NEURAL_ARMS:
        m = ec6.build_inducer(arm, 891601, device)
        ec6.train_model_on_pool(m, arm, pool_s, 891601, 2, ec6.BATCH_SIZE, device, lambda _: None)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = perf_counter()
        ec6.train_model_on_pool(
            m, arm, pool_s, 891601, steps, ec6.BATCH_SIZE, device, lambda _: None
        )
        if device == "cuda":
            torch.cuda.synchronize()
        ind_1seed_s += (perf_counter() - t0) * (ec6.TRAIN_STEPS / steps)
    ind_8_min = 8.0 * ind_1seed_s / 60.0

    # 3. Learned audit baseline training (query-only-prior + structure-cue-audit).
    base_1seed_s = 0.0
    for arm in ("query-only-prior", "structure-cue-audit"):
        m = ec6.build_inducer(arm, 891601, device)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = perf_counter()
        ec6.train_model_on_pool(
            m, arm, pool_s, 891601, steps, ec6.BATCH_SIZE, device, lambda _: None
        )
        if device == "cuda":
            torch.cuda.synchronize()
        base_1seed_s += (perf_counter() - t0) * (ec6.TRAIN_STEPS / steps)
    base_8_min = 8.0 * base_1seed_s / 60.0

    # 4. Eval + masked downstream execution (scaled from smoke suite x 4).
    core = ec4.build_model(core_arm, 891601, device).eval()
    m_set = ec6.build_inducer("set-inducer", 891601, device).eval()
    ds_eps = _downstream_episodes(suite_s)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    p_ds, _ = ec6.predict_neural(m_set, "set-inducer", ds_eps, device)
    ec6.evaluate_downstream_masked(core, ds_eps, p_ds, 891601, device)
    if device == "cuda":
        torch.cuda.synchronize()
    eval_1seed_s = (perf_counter() - t0) * 4.0 * 3.0 + eval_suite_1seed_s * 0.5
    eval_8_min = 8.0 * eval_1seed_s / 60.0

    # 5. Per-seed recount overhead (run performs 1st recount/seed; standalone verify adds 2nd).
    recount_io_allowance_s = 0.5
    recount_1seed_s = ep_gen_1seed_s + recount_io_allowance_s
    recount_8_min = 8.0 * recount_1seed_s / 60.0

    run_total_min = ep_gen_8_min + ind_8_min + base_8_min + eval_8_min + recount_8_min
    return {
        "device": device,
        "core_arm": core_arm,
        "is_projection": True,
        "reporting_only_no_cap": True,
        "n_seeds": len(ec6.SEEDS),
        "cost_lines_8_seeds_min": {
            "episode_gen_min": round(ep_gen_8_min, 2),
            "inducer_train_min": round(ind_8_min, 2),
            "baseline_train_min": round(base_8_min, 2),
            "eval_and_exec_min": round(eval_8_min, 2),
            "run_internal_recount_min": round(recount_8_min, 2),
            "standalone_verify_recount_min": round(recount_8_min, 2),
            "projected_run_total_min": round(run_total_min, 2),
            "projected_run_plus_verify_min": round(run_total_min + recount_8_min, 2),
        },
        "per_seed_s": {
            "episode_gen_s": round(ep_gen_1seed_s, 2),
            "inducer_train_s": round(ind_1seed_s, 2),
            "baseline_train_s": round(base_1seed_s, 2),
            "eval_and_exec_s": round(eval_1seed_s, 2),
            "recount_io_allowance_s": recount_io_allowance_s,
            "recount_total_s": round(recount_1seed_s, 2),
        },
        "projection_notes": {
            "recount_io_allowance_s": (
                "fixed 0.5 s/seed allowance for checkpoint load and NPZ rescoring"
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


def _verify_core_eligibility(core_root, core_arm, stage1_root, device, *, smoke):
    if core_arm == ec4.GRU_CONTROL:
        raise ValueError("I-034 frozen core must be a linear EC4 arm, not gru-cayley-B")
    ec4.parse_arm(core_arm)
    if smoke:
        shas = {}
        for s in ec6.SEEDS[:2]:
            ckpt = core_root / f"ec4-s2-{s}-{core_arm}" / "final.pt"
            if not ckpt.is_file():
                raise ValueError(f"missing core checkpoint {ckpt}")
            shas[s] = sha256_file(ckpt)
        return shas, None
    if stage1_root is None:
        raise ValueError(
            "non-smoke I-034 run/verify requires --stage1-root to verify Stage 2 >=7/8 eligibility"
        )
    elig = ec4_run.verify_stage2_parity_eligibility(
        core_root, (core_arm,), device, smoke=False, stage1_root=stage1_root
    )
    shas = {s: elig["final_shas"][(s, core_arm)] for s in ec6.SEEDS}
    return shas, elig["stage1_manifest_sha256"]


def emit(obj):
    print(json.dumps(obj, sort_keys=True, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate-cpu", help="CPU exact solver + baseline leak calibration.")
    p_cal.add_argument("--seed", type=int, default=891601)
    p_cal.add_argument("--smoke", action="store_true")

    p_proj = sub.add_parser("project", help="Report itemized X4 cost lines (no cap).")
    p_proj.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_proj.add_argument("--steps", type=int, default=12)
    p_proj.add_argument("--core-arm", type=str, default="B6b-B")

    for name in ("run", "verify"):
        sp = sub.add_parser(name)
        sp.add_argument("root", type=Path)
        sp.add_argument("--core-root", type=Path, required=True)
        sp.add_argument("--core-arm", type=str, default="B6b-B")
        sp.add_argument("--stage1-root", type=Path, default=None)
        sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sp.add_argument("--smoke", action="store_true")
        sp.add_argument("--index", type=int)
        sp.add_argument("--list", action="store_true")
        if name == "run":
            sp.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    if args.cmd == "calibrate-cpu":
        emit(calibrate_cpu(args.seed, smoke=args.smoke))
        return
    if args.cmd == "project":
        emit(project_cost(args.device, args.steps, core_arm=args.core_arm))
        return

    if args.smoke and args.device != "cpu":
        parser.error("smoke runs on CPU only")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    seeds = ec6.SEEDS[:2] if args.smoke else ec6.SEEDS
    if args.index is not None and not (0 <= args.index < len(seeds)):
        parser.error(f"--index must be in 0..{len(seeds) - 1}")

    if args.list:
        for i, s in enumerate(seeds):
            emit({"index": i, "seed": s, "core_arm": args.core_arm, "arms": list(ec6.ALL_ARMS)})
        return

    core_shas, s1_sha = _verify_core_eligibility(
        args.core_root, args.core_arm, args.stage1_root, args.device, smoke=args.smoke
    )
    plans = [
        seed_plan(
            s,
            args.core_arm,
            args.device,
            args.smoke,
            core_final_sha256=core_shas[s],
            stage1_manifest_sha256=s1_sha,
        )
        for s in seeds
    ]
    is_run = args.cmd == "run"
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
        emit({"smoke": args.smoke, "decision": None if args.smoke else aggregate_decision(rows)})


if __name__ == "__main__":
    main()
