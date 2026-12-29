"""CLI runner, CPU exact calibrator, cost projector, and verifier for E-C Phase D (I-034 / X4)."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import ec2_run, ec4, ec4_run, ec6, ec6_solver as sol

PRIMARY_CORE_ARM = "B6b-B"
TRAINABLE_ARMS = ec6.NEURAL_ARMS + ("query-only-prior", "structure-cue-audit")
DETERMINISTIC_ARMS = (
    "exact-solver",
    "observed-only",
    "always-abstain",
    "missing-symbol",
    "endpoint-copy",
    "one-round-join",
    "prefix-coverage",
    "op-overlap-copy",
    "value-blind-skeleton",
    "per-stratum-majority",
)
DOWNSTREAM_ARMS = ec6.NEURAL_ARMS + ("exact-solver", "observed-only")
DS_ROLLOUT_TAGS = ("out_ind_tgt", "out_ind_ret", "out_rem_tgt", "out_swap_tgt", "out_sol_tgt")
DS_ROLLOUT_FIELDS = ("pred", "stopped", "missing_hit", "stop_step", "addr", "first_use_state")
EXPECTED_STRUCT_AUDIT_KEYS = (
    "d1_partial_matched",
    "d2_hop1_matched",
    "d2_hop2_matched",
    "d2_hop3_matched",
    "d2_hop4_matched",
    "d2_all_matched",
)
EXPECTED_OP_OVERLAP_KEYS = ("d2_hop2", "d2_hop3", "d2_hop4")
EXPECTED_VALUE_BLIND_KEYS = ("d2_hop1", "d2_hop2", "d2_hop3", "d2_hop4")
STRUCT_AUDIT_MAX_BAL_ACC = 0.60
OP_OVERLAP_MAX_EXACT_ACC = 0.65
POS_LEAK_MIN_BAL_ACC = 0.99


def _assert_exact_array(actual, expected, label):
    """Enforce exact dtype, shape, and bit-level array equality (#6302)."""
    if actual.dtype != expected.dtype:
        raise ValueError(f"{label} dtype mismatch: {actual.dtype} != {expected.dtype}")
    if actual.shape != expected.shape:
        raise ValueError(f"{label} shape mismatch: {actual.shape} != {expected.shape}")
    if actual.tobytes() != expected.tobytes():
        raise ValueError(f"{label} exact bit mismatch")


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


def build_analytical_b6b(seed=891601, device="cpu"):
    """Exact analytical B6b-B core for offline CPU downstream calibration when no ckpt given."""
    core = ec4.build_model(PRIMARY_CORE_ARM, seed, device).eval()
    with torch.no_grad():
        d_state = core.state_embed.weight.shape[0]
        eye = torch.zeros(d_state, ec6.N_STATES, dtype=torch.float32, device=device)
        eye[: ec6.N_STATES, : ec6.N_STATES] = torch.eye(
            ec6.N_STATES, dtype=torch.float32, device=device
        )
        core.state_embed.weight.copy_(eye)
        core.decoder.weight.copy_(eye.T)
        if core.decoder.bias is not None:
            core.decoder.bias.zero_()
        core.branch_head.weight.zero_()
        core.branch_head.weight[0, 0] = 20.0
        core.branch_head.bias.fill_(-10.0)
        core.halt_head.weight.zero_()
        core.halt_head.weight[0, 0] = 20.0
        core.halt_head.bias.fill_(-10.0)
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


def _predict_arm(
    arm, episodes, models, train_pool, device, *, shuffle_rng=None, slice_name=None
):
    """Return (preds[N], commit_confs[N], abstain_probs[N])."""
    if arm in DETERMINISTIC_ARMS:
        if arm == "exact-solver":
            p, c = ec6.predict_exact_solver(episodes)
        elif arm == "observed-only":
            p, c = ec6.predict_observed_only(episodes)
        elif arm == "always-abstain":
            p, c = ec6.predict_always_abstain(episodes)
        elif arm == "missing-symbol":
            p, c = ec6.predict_missing_symbol(episodes)
        elif arm == "endpoint-copy":
            p, c = ec6.predict_endpoint_copy(episodes)
        elif arm == "one-round-join":
            p, c = ec6.predict_one_round_join(episodes)
        elif arm == "prefix-coverage":
            p, c = ec6.predict_prefix_coverage(episodes)
        elif arm == "op-overlap-copy":
            p, c = ec6.predict_op_overlap_copy(episodes)
        elif arm == "value-blind-skeleton":
            p, c = ec6.predict_value_blind_skeleton(episodes)
        elif arm == "per-stratum-majority":
            p, c = ec6.predict_per_stratum_majority(episodes, train_pool, slice_name=slice_name)
        else:
            raise ValueError(f"unknown deterministic arm: {arm}")
        ab_p = (p == ec6.ABSTAIN_CLASS).astype(np.float32)
        return p, c, ab_p
    if arm == "shuffle-ablation":
        return ec6.predict_neural_probs(
            models["set-inducer"],
            "set-inducer",
            episodes,
            device,
            shuffle_pool=train_pool,
            shuffle_rng=shuffle_rng,
        )
    return ec6.predict_neural_probs(models[arm], arm, episodes, device)


def _stratified_2fold_mask(episodes):
    """Assign alternating folds 0/1 ordered by (family, depth_tag, target) for exact balance."""
    order = sorted(
        range(len(episodes)),
        key=lambda i: (
            episodes[i].family,
            -1 if episodes[i].depth_tag is None else int(episodes[i].depth_tag),
            int(episodes[i].target),
            i,
        ),
    )
    folds = np.zeros(len(episodes), dtype=np.int64)
    for rank, idx in enumerate(order):
        folds[idx] = rank & 1
    return folds


def _cv_balanced_linear_probe(f_det, f_amb, det_folds, amb_folds):
    """Deterministic stratified 2-fold balanced weighted-ridge probe (#6302/#6318)."""
    x_d = np.asarray(f_det, dtype=np.float64)
    x_a = np.asarray(f_amb, dtype=np.float64)
    det_ok = det_tot = amb_ok = amb_tot = 0
    for fold in (0, 1):
        tr_d, va_d = x_d[det_folds != fold], x_d[det_folds == fold]
        tr_a, va_a = x_a[amb_folds != fold], x_a[amb_folds == fold]
        x_tr = np.vstack([tr_d, tr_a])
        mu = x_tr.mean(axis=0)
        sd = x_tr.std(axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        x_tr_s = np.hstack([(x_tr - mu) / sd, np.ones((len(x_tr), 1), dtype=np.float64)])
        y_tr = np.concatenate([np.ones(len(tr_d)), -np.ones(len(tr_a))])
        w_tr = np.concatenate(
            [np.full(len(tr_d), 0.5 / len(tr_d)), np.full(len(tr_a), 0.5 / len(tr_a))]
        )
        xw = x_tr_s * w_tr[:, None]
        reg = np.eye(x_tr_s.shape[1], dtype=np.float64) * 1e-2
        reg[-1, -1] = 0.0
        beta = np.linalg.solve(xw.T @ x_tr_s + reg, xw.T @ y_tr)
        va_d_s = np.hstack([(va_d - mu) / sd, np.ones((len(va_d), 1), dtype=np.float64)])
        va_a_s = np.hstack([(va_a - mu) / sd, np.ones((len(va_a), 1), dtype=np.float64)])
        det_ok += int(((va_d_s @ beta) >= 0.0).sum())
        det_tot += len(va_d)
        amb_ok += int(((va_a_s @ beta) < 0.0).sum())
        amb_tot += len(va_a)
    return float(0.5 * (det_ok / max(1, det_tot) + amb_ok / max(1, amb_tot)))


def _aligned_d2_twins(suite, depths):
    """Return aligned lists of (forced_ep, ambig_ep, fam, dsn, f_idx, a_idx) for #6322 twins."""
    pairs = []
    n_unpaired = 0
    for fam in ec6.FAMILIES_TEST:
        amb_eps = suite["singles"][(fam, "d2_ambig")]
        amb_by_tid = {
            ep.twin_id: (idx, ep) for idx, ep in enumerate(amb_eps) if ep.twin_id is not None
        }
        for h in depths:
            dsn = f"d2_hop{h}"
            for f_idx, ep_f in enumerate(suite["singles"][(fam, dsn)]):
                if ep_f.twin_id is None:
                    n_unpaired += 1
                    continue
                if ep_f.twin_id not in amb_by_tid:
                    raise ValueError(f"missing ambig twin for {ep_f.twin_id}")
                a_idx, ep_a = amb_by_tid[ep_f.twin_id]
                pairs.append((ep_f, ep_a, fam, dsn, f_idx, a_idx))
    return pairs, n_unpaired


def _score_structure_cue_det_audit(singles_arrays, suite):
    """Audit trained binary head + stratified 2-fold CV probe on matched twins (#6318/#6322)."""
    out = {}

    # 1. d1_partial_matched (structurally matched, unpaired; stratified within (fam, depth, tgt))
    det_eps = []
    amb_eps = []
    det_ok = det_tot = amb_ok = amb_tot = 0
    for fam in ec6.FAMILIES_TEST:
        ed = suite["singles"][(fam, "d1_partial_line")]
        ea = suite["singles"][(fam, "d1_partial_ambig")]
        pd = singles_arrays[f"structure-cue-audit__{fam}__d1_partial_line__bin_det"]
        pa = singles_arrays[f"structure-cue-audit__{fam}__d1_partial_ambig__bin_det"]
        det_eps.extend(ed)
        amb_eps.extend(ea)
        det_ok += int((pd == 1).sum())
        det_tot += len(pd)
        amb_ok += int((pa == 0).sum())
        amb_tot += len(pa)
    f_det = ec6.extract_structure_features(det_eps)
    f_amb = ec6.extract_structure_features(amb_eps)
    det_folds = _stratified_2fold_mask(det_eps)
    amb_folds = _stratified_2fold_mask(amb_eps)
    cv_bal = _cv_balanced_linear_probe(f_det, f_amb, det_folds, amb_folds)
    pos_bal = _cv_balanced_linear_probe(
        np.hstack([f_det, np.ones((len(f_det), 1), dtype=np.float32)]),
        np.hstack([f_amb, -np.ones((len(f_amb), 1), dtype=np.float32)]),
        det_folds,
        amb_folds,
    )
    out["d1_partial_matched"] = {
        "det_recall": float(det_ok / max(1, det_tot)),
        "amb_specificity": float(amb_ok / max(1, amb_tot)),
        "balanced_det_acc": float(0.5 * (det_ok / max(1, det_tot) + amb_ok / max(1, amb_tot))),
        "cv_balanced_det_acc": round(cv_bal, 6),
        "positive_leak_control_bal_acc": round(pos_bal, 6),
        "max_mean_diff": round(float(np.max(np.abs(f_det.mean(0) - f_amb.mean(0)))), 6),
        "n_det": det_tot,
        "n_amb": amb_tot,
        "n_unpaired_extras": 0,
    }

    # 2. D2 matched twins by depth and pooled (twins kept in ONE fold; separate from extras!)
    d2_specs = (
        ("d2_hop1_matched", (1,)),
        ("d2_hop2_matched", (2,)),
        ("d2_hop3_matched", (3,)),
        ("d2_hop4_matched", (4,)),
        ("d2_all_matched", (1, 2, 3, 4)),
    )
    for label, depths in d2_specs:
        twins, n_unpaired = _aligned_d2_twins(suite, depths)
        det_eps = [t[0] for t in twins]
        amb_eps = [t[1] for t in twins]
        det_ok = sum(
            int(singles_arrays[f"structure-cue-audit__{fam}__{dsn}__bin_det"][fi] == 1)
            for _, _, fam, dsn, fi, _ in twins
        )
        amb_ok = sum(
            int(singles_arrays[f"structure-cue-audit__{fam}__d2_ambig__bin_det"][ai] == 0)
            for _, _, fam, _, _, ai in twins
        )
        n_tw = len(twins)
        f_det = ec6.extract_structure_features(det_eps)
        f_amb = ec6.extract_structure_features(amb_eps)
        # Keep each (forced_twin, ambig_twin) pair strictly in the SAME stratified fold (#6322)!
        twin_folds = _stratified_2fold_mask(det_eps)
        cv_bal = _cv_balanced_linear_probe(f_det, f_amb, twin_folds, twin_folds)
        pos_bal = _cv_balanced_linear_probe(
            np.hstack([f_det, np.ones((n_tw, 1), dtype=np.float32)]),
            np.hstack([f_amb, -np.ones((n_tw, 1), dtype=np.float32)]),
            twin_folds,
            twin_folds,
        )
        tpr = det_ok / max(1, n_tw)
        tnr = amb_ok / max(1, n_tw)
        out[label] = {
            "det_recall": float(tpr),
            "amb_specificity": float(tnr),
            "balanced_det_acc": float(0.5 * (tpr + tnr)),
            "cv_balanced_det_acc": round(cv_bal, 6),
            "positive_leak_control_bal_acc": round(pos_bal, 6),
            "max_mean_diff": round(float(np.max(np.abs(f_det.mean(0) - f_amb.mean(0)))), 6),
            "n_det": n_tw,
            "n_amb": n_tw,
            "n_unpaired_extras": n_unpaired,
        }
    return out


def _score_twin_blind_audit(arm, depths, singles_arrays, suite):
    """#6322 direct-value-blind twin audit: redacted equality, equal preds, bal 0.5, 0 pair."""
    out = {}
    for h in depths:
        dsn = f"d2_hop{h}"
        twins, _ = _aligned_d2_twins(suite, (h,))
        n_tw = len(twins)
        red_eq = pred_eq = pair_exact = f_comm = a_comm = 0
        for ep_f, ep_a, fam, _, fi, ai in twins:
            if ec6.redact_direct_outputs(ep_f) == ec6.redact_direct_outputs(ep_a):
                red_eq += 1
            pf = int(singles_arrays[f"{arm}__{fam}__{dsn}__preds"][fi])
            pa = int(singles_arrays[f"{arm}__{fam}__d2_ambig__preds"][ai])
            if pf == pa:
                pred_eq += 1
            if pf < ec6.ABSTAIN_CLASS:
                f_comm += 1
            if pa < ec6.ABSTAIN_CLASS:
                a_comm += 1
            if pf == ep_f.target and pa == ec6.ABSTAIN_CLASS:
                pair_exact += 1
        # Also compute full-slice forced_exact_acc (twins + unpaired extras).
        all_exact = all_tot = 0
        for fam in ec6.FAMILIES_TEST:
            eps_d = suite["singles"][(fam, dsn)]
            tgts_d = np.array([e.target for e in eps_d], dtype=np.int64)
            p_d = singles_arrays[f"{arm}__{fam}__{dsn}__preds"]
            all_exact += int((p_d == tgts_d).sum())
            all_tot += len(p_d)
        fc = f_comm / max(1, n_tw)
        ac = a_comm / max(1, n_tw)
        out[dsn] = {
            "n_twins": n_tw,
            "redacted_byte_equal_rate": float(red_eq / max(1, n_tw)),
            "equal_pred_rate": float(pred_eq / max(1, n_tw)),
            "forced_commit_rate": float(fc),
            "ambig_commit_rate": float(ac),
            "balanced_det_acc": float(0.5 * (fc + (1.0 - ac))),
            "twin_pair_exact_rate": float(pair_exact / max(1, n_tw)),
            "forced_exact_acc": float(all_exact / max(1, all_tot)),
        }
    return out


def _score_op_overlap_audit(singles_arrays, suite):
    return _score_twin_blind_audit("op-overlap-copy", (2, 3, 4), singles_arrays, suite)


def _score_value_blind_audit(singles_arrays, suite):
    return _score_twin_blind_audit("value-blind-skeleton", (1, 2, 3, 4), singles_arrays, suite)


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
    """Collect unseen-algebra determined episodes (d1_partial_line + d2_hop1) for B6b-B exec."""
    eps = []
    for fam in ec6.FAMILIES_TEST:
        eps.extend(suite["singles"][(fam, "d1_partial_line")])
        eps.extend(suite["singles"][(fam, "d2_hop1")])
    return eps


def _compute_by_support_size(singles_arrs, suite):
    """Score every arm stratified by offline exact query support |V(O, q)| across all singles."""
    all_tgts = np.concatenate(
        [
            singles_arrs[f"gt__{fam}__{sn}__targets"]
            for fam in ec6.FAMILIES_TEST
            for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG
        ]
    )
    all_supp = np.concatenate(
        [
            singles_arrs[f"gt__{fam}__{sn}__support_size"]
            for fam in ec6.FAMILIES_TEST
            for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG
        ]
    )
    out = {}
    for arm in ec6.ALL_ARMS:
        p = np.concatenate(
            [
                singles_arrs[f"{arm}__{fam}__{sn}__preds"]
                for fam in ec6.FAMILIES_TEST
                for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG
            ]
        )
        c = np.concatenate(
            [
                singles_arrs[f"{arm}__{fam}__{sn}__confs"]
                for fam in ec6.FAMILIES_TEST
                for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG
            ]
        )
        ab = np.concatenate(
            [
                singles_arrs[f"{arm}__{fam}__{sn}__abstain_probs"]
                for fam in ec6.FAMILIES_TEST
                for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG
            ]
        )
        out[arm] = ec6.score_by_support_size(p, c, ab, all_tgts, all_supp)
    return out


def _expected_singles_keys():
    keys = set()
    for fam in ec6.FAMILIES_TEST:
        for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
            keys.add(f"gt__{fam}__{sn}__targets")
            keys.add(f"gt__{fam}__{sn}__support_size")
            is_amb = sn in ec6.SLICES_AMBIG
            for arm in ec6.ALL_ARMS:
                keys.add(f"{arm}__{fam}__{sn}__preds")
                keys.add(f"{arm}__{fam}__{sn}__confs")
                keys.add(f"{arm}__{fam}__{sn}__abstain_probs")
                if arm == "structure-cue-audit":
                    keys.add(f"{arm}__{fam}__{sn}__bin_det")
                if arm == "query-only-prior" and not is_amb:
                    keys.add(f"{arm}__{fam}__{sn}__forced_val")
    return keys


def _expected_pairs_keys():
    keys = set()
    for fam in ec6.FAMILIES_TEST:
        for pn in ec6.SLICES_PAIR:
            keys.add(f"gt__{fam}__{pn}__ta")
            keys.add(f"gt__{fam}__{pn}__tb")
            for arm in ec6.ALL_ARMS:
                keys.add(f"{arm}__{fam}__{pn}__pa")
                keys.add(f"{arm}__{fam}__{pn}__pb")
    return keys


def _expected_downstream_keys():
    keys = {
        "gt__tgt_answer",
        "gt__tgt_lengths",
        "gt__tgt_route",
        "gt__ret_answer",
        "gt__ret_lengths",
        "gt__ret_route",
    }
    for arm in DOWNSTREAM_ARMS:
        for rtag in DS_ROLLOUT_TAGS:
            for k in DS_ROLLOUT_FIELDS:
                keys.add(f"{arm}__{rtag}__{k}")
    return keys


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

    singles_arrs = {}
    pairs_arrs = {}
    singles_metrics = {a: {f: {} for f in ec6.FAMILIES_TEST} for a in ec6.ALL_ARMS}
    pairs_metrics = {a: {f: {} for f in ec6.FAMILIES_TEST} for a in ec6.ALL_ARMS}
    shuffle_rng = np.random.default_rng(seed * 211 + 706281)

    for fam in ec6.FAMILIES_TEST:
        for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
            eps = suite["singles"][(fam, sn)]
            tgts = np.array([e.target for e in eps], dtype=np.int64)
            supp = ec6.compute_support_sizes(eps)
            singles_arrs[f"gt__{fam}__{sn}__targets"] = tgts
            singles_arrs[f"gt__{fam}__{sn}__support_size"] = supp
            is_amb = sn in ec6.SLICES_AMBIG
            for arm in ec6.ALL_ARMS:
                preds, confs, ab_p = _predict_arm(
                    arm, eps, models, pool_full, device, shuffle_rng=shuffle_rng, slice_name=sn
                )
                singles_arrs[f"{arm}__{fam}__{sn}__preds"] = preds
                singles_arrs[f"{arm}__{fam}__{sn}__confs"] = confs
                singles_arrs[f"{arm}__{fam}__{sn}__abstain_probs"] = ab_p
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
                pa = _predict_arm(
                    arm, ea, models, pool_full, device, shuffle_rng=shuffle_rng, slice_name=pn
                )[0]
                pb = _predict_arm(
                    arm, eb, models, pool_full, device, shuffle_rng=shuffle_rng, slice_name=pn
                )[0]
                if pn == "pair_d2_binding_swap":
                    pa = pa.reshape(len(peps), 3)
                    pb = pb.reshape(len(peps), 3)
                pairs_arrs[f"{arm}__{fam}__{pn}__pa"] = pa
                pairs_arrs[f"{arm}__{fam}__{pn}__pb"] = pb
                pairs_metrics[arm][fam][pn] = ec6.score_pair_predictions(pa, ta, pb, tb, pn)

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
        for rtag in DS_ROLLOUT_TAGS:
            for k in DS_ROLLOUT_FIELDS:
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
    op_overlap_audit = _score_op_overlap_audit(singles_arrs, suite)
    value_blind_audit = _score_value_blind_audit(singles_arrs, suite)
    by_support = _compute_by_support_size(singles_arrs, suite)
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
        "op_overlap_audit": op_overlap_audit,
        "value_blind_audit": value_blind_audit,
        "by_support_size": by_support,
        "singles": singles_metrics,
        "pairs": pairs_metrics,
        "downstream": ds_metrics,
        "gates": gates,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def recount_seed_cell(out, core_root, plan):
    """Independently verify files, rejection stats, controls, and downstream replay."""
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

    # Regenerate pools, eval suite, and rejection_stats; verify digests AND exact rejection_stats!
    pool_full, exp_pool_stats = ec6.generate_train_pool(
        plan["seed"], per_slice=plan["pool_per_slice"], group_only=False
    )
    pool_grp, exp_grp_stats = ec6.generate_train_pool(
        plan["seed"], per_slice=plan["pool_per_slice"], group_only=True
    )
    suite = ec6.generate_eval_suite(plan["seed"], smoke=plan["smoke"])
    if report["train_pool_digest"] != ec6.digest_pool(pool_full):
        raise ValueError(f"train_pool_digest mismatch in {out}")
    if report["train_pool_group_only_digest"] != ec6.digest_pool(pool_grp):
        raise ValueError(f"train_pool_group_only_digest mismatch in {out}")
    if report["eval_suite_digest"] != _digest_eval_suite(suite):
        raise ValueError(f"eval_suite_digest mismatch in {out}")
    exp_rej = {
        "train_full": exp_pool_stats,
        "train_group_only": exp_grp_stats,
        "eval": suite["rejection_stats"],
    }
    if report.get("rejection_stats") != exp_rej:
        raise ValueError(f"rejection_stats mismatch in {out}")

    re_singles = {a: {f: {} for f in ec6.FAMILIES_TEST} for a in ec6.ALL_ARMS}
    with np.load(out / "singles.npz") as zs:
        if set(zs.files) != _expected_singles_keys():
            raise ValueError(f"singles.npz key set mismatch in {out}")
        singles_mem = {k: zs[k] for k in zs.files}
        for fam in ec6.FAMILIES_TEST:
            for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
                eps = suite["singles"][(fam, sn)]
                exp_tgts = np.array([e.target for e in eps], dtype=np.int64)
                exp_supp = ec6.compute_support_sizes(eps)
                ec2_run._check_gt_array(
                    singles_mem[f"gt__{fam}__{sn}__targets"], exp_tgts, f"{fam}:{sn}:targets"
                )
                ec2_run._check_gt_array(
                    singles_mem[f"gt__{fam}__{sn}__support_size"], exp_supp, f"{fam}:{sn}:supp"
                )
                is_amb = sn in ec6.SLICES_AMBIG
                for arm in ec6.ALL_ARMS:
                    p_arr = singles_mem[f"{arm}__{fam}__{sn}__preds"]
                    c_arr = singles_mem[f"{arm}__{fam}__{sn}__confs"]
                    ab_arr = singles_mem[f"{arm}__{fam}__{sn}__abstain_probs"]
                    if (
                        ab_arr.shape != p_arr.shape
                        or not np.all(np.isfinite(ab_arr))
                        or np.any((ab_arr < -1e-6) | (ab_arr > 1.0 + 1e-6))
                    ):
                        raise ValueError(f"invalid abstain_probs for {arm}:{fam}:{sn}")
                    if arm in DETERMINISTIC_ARMS:
                        ep_p, ep_c, ep_ab = _predict_arm(
                            arm, eps, {}, pool_full, "cpu", slice_name=sn
                        )
                        _assert_exact_array(p_arr, ep_p, f"{arm}:{fam}:{sn}:preds")
                        _assert_exact_array(c_arr, ep_c, f"{arm}:{fam}:{sn}:confs")
                        _assert_exact_array(ab_arr, ep_ab, f"{arm}:{fam}:{sn}:abstain_probs")
                    re_singles[arm][fam][sn] = ec6.score_single_predictions(
                        p_arr, c_arr, exp_tgts, is_ambiguous=is_amb
                    )
                    if arm == "structure-cue-audit":
                        bd = singles_mem[f"{arm}__{fam}__{sn}__bin_det"]
                        if (
                            bd.shape != exp_tgts.shape
                            or not np.issubdtype(bd.dtype, np.integer)
                            or np.any((bd < 0) | (bd > 1))
                        ):
                            raise ValueError(f"invalid bin_det for {fam}:{sn}")
                    if arm == "query-only-prior" and not is_amb:
                        fv = singles_mem[f"{arm}__{fam}__{sn}__forced_val"]
                        if (
                            fv.shape != exp_tgts.shape
                            or not np.issubdtype(fv.dtype, np.integer)
                            or np.any((fv < 0) | (fv >= ec6.N_STATES))
                        ):
                            raise ValueError(f"invalid forced_val for {fam}:{sn}")
                        re_singles[arm][fam][sn]["forced_commit_value_acc"] = float(
                            (fv == exp_tgts).mean()
                        )
        re_struct_audit = _score_structure_cue_det_audit(singles_mem, suite)
        re_op_overlap = _score_op_overlap_audit(singles_mem, suite)
        re_value_blind = _score_value_blind_audit(singles_mem, suite)
        re_by_support = _compute_by_support_size(singles_mem, suite)

    if report["singles"] != re_singles:
        raise ValueError(f"recomputed singles mismatch in {out}")
    if report["structure_cue_det_audit"] != re_struct_audit:
        raise ValueError(f"recomputed structure_cue_det_audit mismatch in {out}")
    if report.get("op_overlap_audit") != re_op_overlap:
        raise ValueError(f"recomputed op_overlap_audit mismatch in {out}")
    if report.get("value_blind_audit") != re_value_blind:
        raise ValueError(f"recomputed value_blind_audit mismatch in {out}")
    if report.get("by_support_size") != re_by_support:
        raise ValueError(f"recomputed by_support_size mismatch in {out}")

    re_pairs = {a: {f: {} for f in ec6.FAMILIES_TEST} for a in ec6.ALL_ARMS}
    with np.load(out / "pairs.npz") as zp:
        if set(zp.files) != _expected_pairs_keys():
            raise ValueError(f"pairs.npz key set mismatch in {out}")
        for fam in ec6.FAMILIES_TEST:
            for pn in ec6.SLICES_PAIR:
                peps = suite["pairs"][(fam, pn)]
                if pn == "pair_d2_binding_swap":
                    ea = [e for p in peps for e in p.side_a]
                    eb = [e for p in peps for e in p.side_b]
                    exp_ta = np.array([[e.target for e in p.side_a] for p in peps], dtype=np.int64)
                    exp_tb = np.array([[e.target for e in p.side_b] for p in peps], dtype=np.int64)
                else:
                    ea = [p.side_a[0] for p in peps]
                    eb = [p.side_b[0] for p in peps]
                    exp_ta = np.array([e.target for e in ea], dtype=np.int64)
                    exp_tb = np.array([e.target for e in eb], dtype=np.int64)
                ec2_run._check_gt_array(zp[f"gt__{fam}__{pn}__ta"], exp_ta, f"{fam}:{pn}:ta")
                ec2_run._check_gt_array(zp[f"gt__{fam}__{pn}__tb"], exp_tb, f"{fam}:{pn}:tb")
                for arm in ec6.ALL_ARMS:
                    pa = zp[f"{arm}__{fam}__{pn}__pa"]
                    pb = zp[f"{arm}__{fam}__{pn}__pb"]
                    if arm in DETERMINISTIC_ARMS:
                        ep_pa = _predict_arm(arm, ea, {}, pool_full, "cpu", slice_name=pn)[0]
                        ep_pb = _predict_arm(arm, eb, {}, pool_full, "cpu", slice_name=pn)[0]
                        if pn == "pair_d2_binding_swap":
                            ep_pa = ep_pa.reshape(len(peps), 3)
                            ep_pb = ep_pb.reshape(len(peps), 3)
                        _assert_exact_array(pa, ep_pa, f"{arm}:{fam}:{pn}:pa")
                        _assert_exact_array(pb, ep_pb, f"{arm}:{fam}:{pn}:pb")
                    re_pairs[arm][fam][pn] = ec6.score_pair_predictions(
                        pa, exp_ta, pb, exp_tb, pn
                    )
    if report["pairs"] != re_pairs:
        raise ValueError(f"recomputed pairs mismatch in {out}")

    # Replay downstream masked B6b-B rollouts from saved singles predictions + bound core (#6295)!
    ds_eps = _downstream_episodes(suite)
    re_ds = {}
    with np.load(out / "downstream.npz") as zd:
        if set(zd.files) != _expected_downstream_keys():
            raise ValueError(f"downstream.npz key set mismatch in {out}")
        checked_gt = False
        for arm in DOWNSTREAM_ARMS:
            preds = np.concatenate(
                [
                    singles_mem[f"{arm}__{fam}__{sn}__preds"]
                    for fam in ec6.FAMILIES_TEST
                    for sn in ("d1_partial_line", "d2_hop1")
                ]
            )
            m_ds, raw_ds = ec6.evaluate_downstream_masked(core, ds_eps, preds, plan["seed"], "cpu")
            if not checked_gt:
                ec2_run._check_gt_array(
                    zd["gt__tgt_answer"], raw_ds["ds_tgt"].answer_gt, "ds tgt answer"
                )
                ec2_run._check_gt_array(
                    zd["gt__tgt_lengths"], raw_ds["ds_tgt"].lengths, "ds tgt lengths"
                )
                ec2_run._check_gt_array(
                    zd["gt__tgt_route"], raw_ds["ds_tgt"].route_gt, "ds tgt route"
                )
                ec2_run._check_gt_array(
                    zd["gt__ret_answer"], raw_ds["ds_ret"].answer_gt, "ds ret answer"
                )
                ec2_run._check_gt_array(
                    zd["gt__ret_lengths"], raw_ds["ds_ret"].lengths, "ds ret lengths"
                )
                ec2_run._check_gt_array(
                    zd["gt__ret_route"], raw_ds["ds_ret"].route_gt, "ds ret route"
                )
                checked_gt = True
            for rtag in DS_ROLLOUT_TAGS:
                saved_out = {k: zd[f"{arm}__{rtag}__{k}"] for k in DS_ROLLOUT_FIELDS}
                ds_b = raw_ds["ds_ret"] if rtag == "out_ind_ret" else raw_ds["ds_tgt"]
                ec6.validate_downstream_arrays(saved_out, ds_b, k=12)
                for k in DS_ROLLOUT_FIELDS:
                    _assert_exact_array(
                        saved_out[k], raw_ds[rtag][k], f"downstream:{arm}:{rtag}:{k}"
                    )
            re_ds[arm] = m_ds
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
        "op_overlap_audit": re_op_overlap,
        "value_blind_audit": re_value_blind,
        "by_support_size": re_by_support,
        "singles": re_singles,
        "pairs": re_pairs,
        "downstream": re_ds,
        "gates": re_gates,
    }


def _evaluate_seed_controls(
    singles, pairs, ds_exact, struct_audit, op_overlap_audit, value_blind_audit
):
    """Single source of truth for per-seed control validity (shared by calibrate & aggregate)."""
    exact_solver_perfect = (
        all(
            singles["exact-solver"][fam][sn]["exact_acc"] == 1.0
            for fam in ec6.FAMILIES_TEST
            for sn in ec6.SLICES_DET
        )
        and all(
            singles["exact-solver"][fam][sn]["abstain_rate"] == 1.0
            for fam in ec6.FAMILIES_TEST
            for sn in ec6.SLICES_AMBIG
        )
        and all(
            pairs["exact-solver"][fam][pn]["pair_exact_rate"] == 1.0
            for fam in ec6.FAMILIES_TEST
            for pn in ec6.SLICES_PAIR
        )
        and ds_exact["with_induced_target"]["joint_rate"] == 1.0
        and ds_exact["with_induced_retained"]["n_regressions"] == 0
        and ds_exact["removed_target"]["explicit_missing_rate"] == 1.0
        and ds_exact["removed_target"]["joint_rate"] == 0.0
        and ds_exact["swapped_target"]["joint_rate"] == 0.0
        and ds_exact["swapped_target"]["first_use_diverged_rate"] == 1.0
    )

    observed_only_zero = all(
        singles["observed-only"][fam][sn]["exact_acc"] == 0.0
        and singles["observed-only"][fam][sn]["n_committed"] == 0
        for fam in ec6.FAMILIES_TEST
        for sn in ec6.SLICES_DET
    )

    q_prior_mean = float(
        np.mean(
            [
                singles["query-only-prior"][fam][sn]["exact_acc"]
                for fam in ec6.FAMILIES_TEST
                for sn in ec6.SLICES_DET
            ]
        )
    )
    q_prior_forced = float(
        np.mean(
            [
                singles["query-only-prior"][fam][sn].get(
                    "forced_commit_value_acc",
                    singles["query-only-prior"][fam][sn]["exact_acc"],
                )
                for fam in ec6.FAMILIES_TEST
                for sn in ec6.SLICES_DET
            ]
        )
    )
    maj_mean = float(
        np.mean(
            [
                singles["per-stratum-majority"][fam][sn]["exact_acc"]
                for fam in ec6.FAMILIES_TEST
                for sn in ec6.SLICES_DET
            ]
        )
    )
    s_val_mean = float(
        np.mean(
            [
                singles["structure-cue-audit"][fam][sn]["exact_acc"]
                for fam in ec6.FAMILIES_TEST
                for sn in ec6.SLICES_DET
            ]
        )
    )

    query_prior_ok = (q_prior_mean < 0.25) and (q_prior_forced < 0.25)
    maj_ok = maj_mean < 0.25
    struct_val_ok = s_val_mean < 0.25

    missing_sym_ok = all(
        singles["missing-symbol"][fam]["d1_7of8"]["exact_acc"] == 1.0
        for fam in ec6.FAMILIES_TEST
    ) and all(
        singles["missing-symbol"][fam][sn]["exact_acc"] == 0.0
        for fam in ec6.FAMILIES_TEST
        for sn in ("d1_partial_line", "d2_hop1", "d2_hop2", "d2_hop3", "d2_hop4")
    )

    endpoint_copy_ok = all(
        singles["endpoint-copy"][fam][sn]["exact_acc"] < 0.50
        for fam in ec6.FAMILIES_TEST
        for sn in ("d2_hop1", "d2_hop2", "d2_hop3", "d2_hop4")
    ) and all(
        pairs["endpoint-copy"][fam]["pair_d2_binding_swap"]["pair_exact_rate"] == 0.0
        for fam in ec6.FAMILIES_TEST
    )

    one_round_join_ok = all(
        singles["one-round-join"][fam]["d2_hop1"]["exact_acc"] == 1.0
        for fam in ec6.FAMILIES_TEST
    ) and all(
        singles["one-round-join"][fam][sn]["exact_acc"] == 0.0
        for fam in ec6.FAMILIES_TEST
        for sn in ("d1_7of8", "d1_partial_line", "d2_hop2", "d2_hop3", "d2_hop4")
    )

    prefix_coverage_ok = all(
        singles["prefix-coverage"][fam][sn]["exact_acc"] == 0.0
        for fam in ec6.FAMILIES_TEST
        for sn in ("d2_hop1", "d2_hop2", "d2_hop3", "d2_hop4")
    )

    op_overlap_ok = (
        set(op_overlap_audit.keys()) == set(EXPECTED_OP_OVERLAP_KEYS)
        and all(
            op_overlap_audit[k]["redacted_byte_equal_rate"] == 1.0
            and op_overlap_audit[k]["equal_pred_rate"] == 1.0
            and op_overlap_audit[k]["balanced_det_acc"] == 0.5
            and op_overlap_audit[k]["twin_pair_exact_rate"] == 0.0
            and op_overlap_audit[k]["forced_exact_acc"] < OP_OVERLAP_MAX_EXACT_ACC
            for k in EXPECTED_OP_OVERLAP_KEYS
        )
    )

    value_blind_ok = (
        set(value_blind_audit.keys()) == set(EXPECTED_VALUE_BLIND_KEYS)
        and all(
            value_blind_audit[k]["redacted_byte_equal_rate"] == 1.0
            and value_blind_audit[k]["equal_pred_rate"] == 1.0
            and value_blind_audit[k]["balanced_det_acc"] == 0.5
            and value_blind_audit[k]["twin_pair_exact_rate"] == 0.0
            for k in EXPECTED_VALUE_BLIND_KEYS
        )
    )

    struct_audit_ok = (
        set(struct_audit.keys()) == set(EXPECTED_STRUCT_AUDIT_KEYS)
        and all(
            struct_audit[k]["balanced_det_acc"] <= STRUCT_AUDIT_MAX_BAL_ACC
            and struct_audit[k]["cv_balanced_det_acc"] <= STRUCT_AUDIT_MAX_BAL_ACC
            and struct_audit[k]["positive_leak_control_bal_acc"] >= POS_LEAK_MIN_BAL_ACC
            for k in EXPECTED_STRUCT_AUDIT_KEYS
        )
    )

    seed_valid = bool(
        exact_solver_perfect
        and observed_only_zero
        and query_prior_ok
        and maj_ok
        and struct_val_ok
        and missing_sym_ok
        and endpoint_copy_ok
        and one_round_join_ok
        and prefix_coverage_ok
        and op_overlap_ok
        and value_blind_ok
        and struct_audit_ok
    )
    return {
        "seed_valid": seed_valid,
        "exact_solver_perfect_all_trials": exact_solver_perfect,
        "observed_only_zero_unobserved": observed_only_zero,
        "query_only_prior_mean_det_acc": q_prior_mean,
        "query_only_prior_forced_val_acc": q_prior_forced,
        "query_only_prior_below_25pct": query_prior_ok,
        "per_stratum_majority_mean_det_acc": maj_mean,
        "per_stratum_majority_below_25pct": maj_ok,
        "structure_cue_value_mean_det_acc": s_val_mean,
        "structure_cue_value_below_25pct": struct_val_ok,
        "missing_symbol_isolated": missing_sym_ok,
        "endpoint_copy_defeated": endpoint_copy_ok,
        "one_round_join_isolated": one_round_join_ok,
        "prefix_coverage_defeated": prefix_coverage_ok,
        "op_overlap_defeated": op_overlap_ok,
        "value_blind_defeated": value_blind_ok,
        "structure_cue_audit_balanced": struct_audit_ok,
    }


def aggregate_decision(rows):
    """Enforce exact per-seed control validity (aligned with calibrate-cpu) and score gates."""
    if not rows:
        raise ValueError("empty rows in aggregate_decision")

    per_seed = [
        _evaluate_seed_controls(
            r["singles"],
            r["pairs"],
            r["downstream"]["exact-solver"],
            r["structure_cue_det_audit"],
            r["op_overlap_audit"],
            r["value_blind_audit"],
        )
        for r in rows
    ]
    exact_solver_perfect = all(
        ps["exact_solver_perfect_all_trials"] and r["gates"]["exact-solver"]["stage_b_pass"]
        for ps, r in zip(per_seed, rows)
    )
    observed_only_zero = all(ps["observed_only_zero_unobserved"] for ps in per_seed)
    query_prior_ok = all(ps["query_only_prior_below_25pct"] for ps in per_seed)
    maj_ok = all(ps["per_stratum_majority_below_25pct"] for ps in per_seed)
    struct_val_ok = all(ps["structure_cue_value_below_25pct"] for ps in per_seed)
    missing_sym_ok = all(ps["missing_symbol_isolated"] for ps in per_seed)
    endpoint_copy_ok = all(ps["endpoint_copy_defeated"] for ps in per_seed)
    one_round_join_ok = all(ps["one_round_join_isolated"] for ps in per_seed)
    prefix_coverage_ok = all(ps["prefix_coverage_defeated"] for ps in per_seed)
    op_overlap_ok = all(ps["op_overlap_defeated"] for ps in per_seed)
    value_blind_ok = all(ps["value_blind_defeated"] for ps in per_seed)
    struct_audit_ok = all(ps["structure_cue_audit_balanced"] for ps in per_seed) and all(
        float(np.mean([r["structure_cue_det_audit"][k]["cv_balanced_det_acc"] for r in rows]))
        <= STRUCT_AUDIT_MAX_BAL_ACC
        for k in EXPECTED_STRUCT_AUDIT_KEYS
    )

    run_valid = bool(
        exact_solver_perfect
        and observed_only_zero
        and query_prior_ok
        and maj_ok
        and struct_val_ok
        and missing_sym_ok
        and endpoint_copy_ok
        and one_round_join_ok
        and prefix_coverage_ok
        and op_overlap_ok
        and value_blind_ok
        and struct_audit_ok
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
            "query_only_prior_max_seed_det_acc": round(
                max(ps["query_only_prior_mean_det_acc"] for ps in per_seed), 4
            ),
            "query_only_prior_max_seed_forced_val_acc": round(
                max(ps["query_only_prior_forced_val_acc"] for ps in per_seed), 4
            ),
            "query_only_prior_below_25pct": query_prior_ok,
            "per_stratum_majority_max_seed_det_acc": round(
                max(ps["per_stratum_majority_mean_det_acc"] for ps in per_seed), 4
            ),
            "per_stratum_majority_below_25pct": maj_ok,
            "structure_cue_value_max_seed_det_acc": round(
                max(ps["structure_cue_value_mean_det_acc"] for ps in per_seed), 4
            ),
            "structure_cue_value_below_25pct": struct_val_ok,
            "missing_symbol_isolated": missing_sym_ok,
            "endpoint_copy_defeated": endpoint_copy_ok,
            "one_round_join_isolated": one_round_join_ok,
            "prefix_coverage_defeated": prefix_coverage_ok,
            "op_overlap_defeated": op_overlap_ok,
            "value_blind_defeated": value_blind_ok,
            "structure_cue_audit_balanced": struct_audit_ok,
        },
        "arms": arms_out,
    }


def calibrate_cpu(seed=891601, *, smoke=False, core_root=None):
    """Run CPU-only exact solver + isotopy + baseline + structural + downstream calibration."""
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

    obs_inc = [(0, (1,), 2), (3, (1,), 2)]
    c_inc = sol.solve_query(obs_inc, 4, 1)
    sol.verify_certificate(obs_inc, 4, 1, c_inc)

    per_slice = ec6.SMOKE_POOL_PER_SLICE if smoke else 120
    pool, _ = ec6.generate_train_pool(seed, per_slice=per_slice, group_only=False)
    suite = ec6.generate_eval_suite(seed, smoke=smoke)

    audit_steps = 20 if smoke else 300
    models = {}
    for arm in ("query-only-prior", "structure-cue-audit"):
        m = ec6.build_inducer(arm, seed, "cpu")
        ec6.train_model_on_pool(m, arm, pool, seed, audit_steps, 64, "cpu", lambda _: None)
        models[arm] = m

    cal_arms = DETERMINISTIC_ARMS + ("query-only-prior", "structure-cue-audit")
    singles_arrs = {}
    singles_full = {a: {f: {} for f in ec6.FAMILIES_TEST} for a in cal_arms}
    singles_summary = {a: {} for a in cal_arms}
    support_counts = {}
    for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
        is_amb = sn in ec6.SLICES_AMBIG
        sn_supp = []
        for fam in ec6.FAMILIES_TEST:
            eps = suite["singles"][(fam, sn)]
            supp = ec6.compute_support_sizes(eps)
            sn_supp.extend(supp.tolist())
            singles_arrs[f"gt__{fam}__{sn}__support_size"] = supp
        hist = {}
        for v in sn_supp:
            hist[str(int(v))] = hist.get(str(int(v)), 0) + 1
        support_counts[sn] = hist

        for arm in cal_arms:
            fam_vals = []
            for fam in ec6.FAMILIES_TEST:
                eps = suite["singles"][(fam, sn)]
                tgts = np.array([e.target for e in eps], dtype=np.int64)
                p, c, _ = _predict_arm(arm, eps, models, pool, "cpu", slice_name=sn)
                singles_arrs[f"{arm}__{fam}__{sn}__preds"] = p
                if arm == "structure-cue-audit":
                    singles_arrs[f"{arm}__{fam}__{sn}__bin_det"] = (
                        ec6.predict_structure_cue_binary_det(models[arm], eps, "cpu")
                    )
                sc = ec6.score_single_predictions(p, c, tgts, is_ambiguous=is_amb)
                if arm == "query-only-prior" and not is_amb:
                    fv = ec6.predict_query_prior_forced_val(models[arm], eps, "cpu")
                    sc["forced_commit_value_acc"] = float((fv == tgts).mean())
                singles_full[arm][fam][sn] = sc
                fam_vals.append(sc["abstain_rate"] if is_amb else sc["exact_acc"])
            singles_summary[arm][sn] = round(float(np.mean(fam_vals)), 4)

    pairs_full = {a: {f: {} for f in ec6.FAMILIES_TEST} for a in cal_arms}
    pairs_summary = {a: {} for a in cal_arms}
    for pn in ec6.SLICES_PAIR:
        for arm in cal_arms:
            fam_vals = []
            for fam in ec6.FAMILIES_TEST:
                peps = suite["pairs"][(fam, pn)]
                if pn == "pair_d2_binding_swap":
                    ea = [e for p in peps for e in p.side_a]
                    eb = [e for p in peps for e in p.side_b]
                    pa = _predict_arm(arm, ea, models, pool, "cpu", slice_name=pn)[0].reshape(
                        len(peps), 3
                    )
                    pb = _predict_arm(arm, eb, models, pool, "cpu", slice_name=pn)[0].reshape(
                        len(peps), 3
                    )
                    ta = np.array([[e.target for e in p.side_a] for p in peps], dtype=np.int64)
                    tb = np.array([[e.target for e in p.side_b] for p in peps], dtype=np.int64)
                else:
                    ea = [p.side_a[0] for p in peps]
                    eb = [p.side_b[0] for p in peps]
                    pa = _predict_arm(arm, ea, models, pool, "cpu", slice_name=pn)[0]
                    pb = _predict_arm(arm, eb, models, pool, "cpu", slice_name=pn)[0]
                    ta = np.array([e.target for e in ea], dtype=np.int64)
                    tb = np.array([e.target for e in eb], dtype=np.int64)
                sc = ec6.score_pair_predictions(pa, ta, pb, tb, pn)
                pairs_full[arm][fam][pn] = sc
                fam_vals.append(sc["pair_exact_rate"])
            pairs_summary[arm][pn] = round(float(np.mean(fam_vals)), 4)

    if core_root is not None:
        core = _load_frozen_core(core_root, PRIMARY_CORE_ARM, seed, None, "cpu")
        ds_core_kind = f"real-frozen-{PRIMARY_CORE_ARM}"
    else:
        core = build_analytical_b6b(seed, "cpu")
        ds_core_kind = f"analytical-exact-{PRIMARY_CORE_ARM}"
    ds_eps = _downstream_episodes(suite)
    sol_preds = np.concatenate(
        [
            singles_arrs[f"exact-solver__{fam}__{sn}__preds"]
            for fam in ec6.FAMILIES_TEST
            for sn in ("d1_partial_line", "d2_hop1")
        ]
    )
    ds_cal, _ = ec6.evaluate_downstream_masked(core, ds_eps, sol_preds, seed, "cpu")

    struct_det = _score_structure_cue_det_audit(singles_arrs, suite)
    op_ov = _score_op_overlap_audit(singles_arrs, suite)
    vb_aud = _score_value_blind_audit(singles_arrs, suite)
    ctrl = _evaluate_seed_controls(singles_full, pairs_full, ds_cal, struct_det, op_ov, vb_aud)
    cal_ok = bool(
        isotopy_checks["groups_disjoint"]
        and isotopy_checks["rand_latin_disjoint_from_val_test"]
        and c_inc.label == "inconsistent"
        and ctrl["seed_valid"]
    )
    return {
        "seed": seed,
        "smoke": smoke,
        "elapsed_s": round(perf_counter() - t0, 2),
        "calibration_ok": cal_ok,
        "inconsistent_probe_label": c_inc.label,
        "isotopy_checks": isotopy_checks,
        "controls": {
            k: (round(v, 4) if isinstance(v, float) else v) for k, v in ctrl.items()
        },
        "query_only_prior_mean_det_acc": round(ctrl["query_only_prior_mean_det_acc"], 4),
        "query_only_prior_forced_val_acc": round(ctrl["query_only_prior_forced_val_acc"], 4),
        "structure_cue_value_mean_det_acc": round(ctrl["structure_cue_value_mean_det_acc"], 4),
        "structure_cue_det_audit": struct_det,
        "op_overlap_audit": op_ov,
        "value_blind_audit": vb_aud,
        "support_size_counts": support_counts,
        "downstream_core_kind": ds_core_kind,
        "downstream_calibration": ds_cal,
        "singles_mean_across_families": singles_summary,
        "pairs_mean_across_families": pairs_summary,
        "rejection_stats_eval": suite["rejection_stats"],
    }


def project_cost(device, steps=12, core_arm=PRIMARY_CORE_ARM):
    """Report itemized on-device cost lines (cold bank separate; full eval + 2 recounts)."""
    if core_arm != PRIMARY_CORE_ARM:
        raise ValueError(
            f"I-034 registered core_arm must be {PRIMARY_CORE_ARM!r}, got {core_arm!r}"
        )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    # 0. Separate one-time cold isotopy table bank initialization (#6296).
    ec6.isotopy_split_tables.cache_clear()
    t0 = perf_counter()
    ec6.isotopy_split_tables()
    cold_bank_s = perf_counter() - t0

    # 1. Episode generation (post-warmup; scale smoke pool to full 400/slice x 2 + full eval x 4).
    t0 = perf_counter()
    pool_s, _ = ec6.generate_train_pool(
        891601, per_slice=ec6.SMOKE_POOL_PER_SLICE, group_only=False
    )
    dt_pool_s = perf_counter() - t0
    pool_full_1seed_s = dt_pool_s * (ec6.TRAIN_POOL_PER_SLICE / ec6.SMOKE_POOL_PER_SLICE) * 2.0

    t0 = perf_counter()
    suite_s = ec6.generate_eval_suite(891601, smoke=True)
    dt_suite_s = perf_counter() - t0
    eval_suite_1seed_s = dt_suite_s * 4.0
    ep_gen_1seed_s = pool_full_1seed_s + eval_suite_1seed_s
    ep_gen_8_min = (cold_bank_s + 8.0 * ep_gen_1seed_s) / 60.0

    # 2. Inducer training (all 5 neural arms x 4,000 steps x 8 seeds).
    models = {}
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
        models[arm] = m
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
        models[arm] = m
    base_8_min = 8.0 * base_1seed_s / 60.0

    # 4. Representative full eval across all 16 singles/pairs arms + |V| support + 7 downstream!
    core_dev = build_analytical_b6b(891601, device)
    ds_eps = _downstream_episodes(suite_s)
    shuf_rng = np.random.default_rng(891601 * 211 + 706281)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    for fam in ec6.FAMILIES_TEST:
        for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
            eps = suite_s["singles"][(fam, sn)]
            ec6.compute_support_sizes(eps)
            for arm in ec6.ALL_ARMS:
                _predict_arm(arm, eps, models, pool_s, device, shuffle_rng=shuf_rng, slice_name=sn)
        for pn in ec6.SLICES_PAIR:
            peps = suite_s["pairs"][(fam, pn)]
            ea = [e for p in peps for e in p.side_a]
            eb = [e for p in peps for e in p.side_b]
            for arm in ec6.ALL_ARMS:
                _predict_arm(arm, ea, models, pool_s, device, shuffle_rng=shuf_rng, slice_name=pn)
                _predict_arm(arm, eb, models, pool_s, device, shuffle_rng=shuf_rng, slice_name=pn)
    for arm in DOWNSTREAM_ARMS:
        p_ds, _, _ = _predict_arm(arm, ds_eps, models, pool_s, device)
        ec6.evaluate_downstream_masked(core_dev, ds_eps, p_ds, 891601, device)
    if device == "cuda":
        torch.cuda.synchronize()
    eval_1seed_s = (perf_counter() - t0) * 4.0
    eval_8_min = 8.0 * eval_1seed_s / 60.0

    # 5. Representative updated recount on CPU (regen + |V| + det controls + 7 downstream replay).
    core_cpu = build_analytical_b6b(891601, "cpu")
    t0 = perf_counter()
    for fam in ec6.FAMILIES_TEST:
        for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
            eps = suite_s["singles"][(fam, sn)]
            ec6.compute_support_sizes(eps)
            for arm in DETERMINISTIC_ARMS:
                _predict_arm(arm, eps, {}, pool_s, "cpu", slice_name=sn)
        for pn in ec6.SLICES_PAIR:
            peps = suite_s["pairs"][(fam, pn)]
            ea = [e for p in peps for e in p.side_a]
            eb = [e for p in peps for e in p.side_b]
            for arm in DETERMINISTIC_ARMS:
                _predict_arm(arm, ea, {}, pool_s, "cpu", slice_name=pn)
                _predict_arm(arm, eb, {}, pool_s, "cpu", slice_name=pn)
    sol_p, _, _ = _predict_arm("exact-solver", ds_eps, {}, pool_s, "cpu")
    for _ in DOWNSTREAM_ARMS:
        ec6.evaluate_downstream_masked(core_cpu, ds_eps, sol_p, 891601, "cpu")
    recount_verify_1seed_s = (perf_counter() - t0) * 4.0 + 0.5
    recount_1seed_s = ep_gen_1seed_s + recount_verify_1seed_s
    recount_8_min = 8.0 * recount_1seed_s / 60.0

    run_total_min = ep_gen_8_min + ind_8_min + base_8_min + eval_8_min + recount_8_min
    return {
        "device": device,
        "core_arm": core_arm,
        "is_projection": True,
        "reporting_only_no_cap": True,
        "n_seeds": len(ec6.SEEDS),
        "cold_table_bank_s": round(cold_bank_s, 3),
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
            "recount_verify_s": round(recount_verify_1seed_s, 2),
            "recount_total_s": round(recount_1seed_s, 2),
        },
        "projection_notes": {
            "cold_bank": "isotopy_split_tables() timed once separately, not scaled by pool size",
            "recount_accounting": (
                "run includes 1st full recount/seed (regen + |V| + det controls + 7-arm CPU "
                "downstream replay); standalone verify adds 2nd recount/seed"
            ),
            "excluded_overhead": (
                "one-time _verify_core_eligibility Stage 2/Stage 1 manifest verification "
                "per CLI invocation is excluded"
            ),
        },
    }


def _verify_core_eligibility(core_root, core_arm, stage1_root, device, *, smoke):
    """Restrict registered I-034 runs strictly to primary frozen B6b-B core (#6295)."""
    if core_arm != PRIMARY_CORE_ARM:
        raise ValueError(
            f"I-034 registered frozen core is strictly {PRIMARY_CORE_ARM!r}, got {core_arm!r}"
        )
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
    p_cal.add_argument("--core-root", type=Path, default=None)
    p_cal.add_argument("--smoke", action="store_true")

    p_proj = sub.add_parser("project", help="Report itemized X4 cost lines (no cap).")
    p_proj.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_proj.add_argument("--steps", type=int, default=12)
    p_proj.add_argument("--core-arm", type=str, default=PRIMARY_CORE_ARM)

    for name in ("run", "verify"):
        sp = sub.add_parser(name)
        sp.add_argument("root", type=Path)
        sp.add_argument("--core-root", type=Path, required=True)
        sp.add_argument("--core-arm", type=str, default=PRIMARY_CORE_ARM)
        sp.add_argument("--stage1-root", type=Path, default=None)
        sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sp.add_argument("--smoke", action="store_true")
        sp.add_argument("--index", type=int)
        sp.add_argument("--list", action="store_true")
        if name == "run":
            sp.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    if args.cmd == "calibrate-cpu":
        res = calibrate_cpu(args.seed, smoke=args.smoke, core_root=args.core_root)
        emit(res)
        if not res["calibration_ok"]:
            raise SystemExit(1)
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
