"""CPU unit, property, and negative audit tests for E-C Phase D (I-034 / X4)."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from slrn import ec2, ec4_run, ec6, ec6_run, ec6_solver as sol


class TestEC6(unittest.TestCase):
    def test_exact_solver_3_labels_support_size_and_negative_refutations(self):
        t_q8 = ec2.order8_groups()["Q8"]
        t_loop = ec2.nonassoc_loop_splits()["test"][0]

        obs_78 = [(s, (2,), int(t_q8[2, s])) for s in range(8) if s != 5]
        c_f = sol.solve_query(obs_78, 5, 2)
        self.assertEqual(c_f.label, "forced")
        self.assertEqual(c_f.value, int(t_q8[2, 5]))
        self.assertTrue(sol.verify_certificate(obs_78, 5, 2, c_f))
        self.assertEqual(sol.query_support_size(obs_78, 5, 2), 1)
        self.assertEqual(sol.parallel_derivation_depth(obs_78, 5, 2)[0], 1)

        bad_f = sol.QueryCertificate(
            "forced", (c_f.value + 1) % 8, c_f.witness_1, None, c_f.nodes_searched
        )
        with self.assertRaises(ValueError):
            sol.verify_certificate(obs_78, 5, 2, bad_f)

        obs_amb = [(0, (0,), int(t_loop[0, 0]))]
        c_a = sol.solve_query(obs_amb, 3, 2)
        self.assertEqual(c_a.label, "abstain")
        self.assertTrue(sol.verify_certificate(obs_amb, 3, 2, c_a))
        self.assertEqual(sol.query_support_size(obs_amb, 3, 2), 8)
        self.assertIsNone(sol.parallel_derivation_depth(obs_amb, 3, 2)[0])

        fake_forced = sol.QueryCertificate("forced", c_a.witness_1[2][3], c_a.witness_1, None, 1)
        with self.assertRaises(ValueError):
            sol.verify_certificate(obs_amb, 3, 2, fake_forced)

        fake_amb = sol.QueryCertificate("abstain", None, c_a.witness_1, c_a.witness_1, 1)
        with self.assertRaises(ValueError):
            sol.verify_certificate(obs_amb, 3, 2, fake_amb)

        obs_inc = [(0, (1,), 2), (3, (1,), 2)]
        c_i = sol.solve_query(obs_inc, 4, 1)
        self.assertEqual(c_i.label, "inconsistent")
        self.assertEqual(sol.query_support_size(obs_inc, 4, 1), 0)
        self.assertTrue(sol.verify_certificate(obs_inc, 4, 1, c_i))

        ops = [0, 1, 2, 3, 4]
        s = [0]
        for op in ops:
            s.append(int(t_loop[op, s[-1]]))
        obs_4h = [(s[0], (ops[0],), s[1])] + [
            (s[h], (ops[h], ops[h + 1]), s[h + 2]) for h in range(4)
        ]
        c4 = sol.solve_query(obs_4h, s[4], ops[4])
        self.assertEqual(c4.label, "forced")
        self.assertEqual(c4.value, s[5])
        self.assertTrue(sol.verify_certificate(obs_4h, s[4], ops[4], c4))
        self.assertEqual(sol.parallel_derivation_depth(obs_4h, s[4], ops[4])[0], 4)
        self.assertIsNone(sol.parallel_derivation_depth(obs_4h, s[4], ops[4], latin_only=True)[0])

    def test_isotopy_split_value_balance_unchanged_pairs_and_rejection_denominators(self):
        bank = ec6.isotopy_split_tables()
        self.assertTrue(bank["train_group_orders"].isdisjoint(bank["test_group_orders"]))
        self.assertTrue(bank["train_random_sigs"].isdisjoint(bank["val_sigs"] | bank["test_sigs"]))
        for t in bank["train_random_latin"]:
            self.assertTrue(ec2.is_latin(t))
            self.assertFalse(ec2.is_group_isotope(t))

        suite = ec6.generate_eval_suite(891601, smoke=True)
        for fam in ec6.FAMILIES_TEST:
            for sn in ec6.SLICES_DET:
                eps = suite["singles"][(fam, sn)]
                counts = [sum(1 for e in eps if e.target == v) for v in range(8)]
                self.assertEqual(counts, [2] * 8, f"unbalanced targets in {fam}:{sn}: {counts}")
            # Unchanged pairs MUST have strictly one removed and one distinct added record (#6295).
            for pair in suite["pairs"][(fam, "pair_cf_unchanged")]:
                sa = set(pair.side_a[0].observations)
                sb = set(pair.side_b[0].observations)
                self.assertNotEqual(sa, sb)
                self.assertEqual(len(sa ^ sb), 2)

        # Episode rejection denominators MUST sum identically (#6295/#6322).
        for key, st in suite["rejection_stats"].items():
            rhs = (
                st["episode_accepted"]
                + st["episode_rej_unsat"]
                + st["episode_rej_shortcut"]
                + st["episode_rej_cert"]
                + st["episode_rej_balance"]
            )
            self.assertEqual(st["episode_attempts"], rhs, f"bad episode denominator on {key}")

    def test_per_depth_matched_structure_prefix_coverage_and_calibration(self):
        suite = ec6.generate_eval_suite(891601, smoke=True)
        for fam in ec6.FAMILIES_TEST:
            for sn in ("d1_partial_line", "d1_partial_ambig"):
                for ep in suite["singles"][(fam, sn)]:
                    self.assertEqual(len(ep.observations), 20)
                    row_d = sum(
                        1 for _, ops, _ in ep.observations if len(ops) == 1 and ops[0] == ep.q_op
                    )
                    col_d = sum(
                        1 for s0, ops, _ in ep.observations if len(ops) == 1 and s0 == ep.q_s
                    )
                    self.assertEqual((row_d, col_d), (5, 5))
            # Verify EXACT (2 bound, 2 unbound) + #6300 op-overlap + #6322 paired twins on ALL d2!
            for sn in ("d2_hop1", "d2_hop2", "d2_hop3", "d2_hop4", "d2_ambig"):
                for ep in suite["singles"][(fam, sn)]:
                    qb, qu, nb, nu = ec6._word_prefix_counts(ep.observations, ep.q_op)
                    n_to_qs, ov_ends = ec6._op_overlap_stats(ep.observations, ep.q_s, ep.q_op)
                    self.assertEqual((qb, qu), (2, 2), f"{fam}:{sn} got {(qb, qu)}")
                    if ep.depth_tag == 1:
                        self.assertEqual((nb, nu, n_to_qs, len(ov_ends)), (0, 0, 0, 0))
                    else:
                        self.assertEqual(
                            (nb, nu, n_to_qs, len(ov_ends)), (1, ep.depth_tag - 2, 1, 2)
                        )
                if sn != "d2_ambig":
                    p_pc, _ = ec6.predict_prefix_coverage(suite["singles"][(fam, sn)])
                    self.assertTrue(np.all(p_pc == ec6.ABSTAIN_CLASS))
            # Verify #6322 twins: byte-identical redacted inputs, fresh verified witness base_table!
            twins, n_unp = ec6_run._aligned_d2_twins(suite, (1, 2, 3, 4))
            self.assertGreater(len(twins), 0)
            self.assertGreater(n_unp, 0)
            for ep_f, ep_a, _, _, _, _ in twins:
                self.assertEqual(
                    ec6.redact_direct_outputs(ep_f), ec6.redact_direct_outputs(ep_a)
                )
                self.assertTrue(sol.satisfies_all_observations(ep_a.base_table, ep_a.observations))

        cal = ec6_run.calibrate_cpu(891601, smoke=True)
        self.assertTrue(cal["calibration_ok"])
        self.assertEqual(cal["inconsistent_probe_label"], "inconsistent")
        self.assertLess(cal["query_only_prior_mean_det_acc"], 0.25)
        self.assertLess(cal["structure_cue_value_mean_det_acc"], 0.25)
        self.assertEqual(cal["downstream_calibration"]["swapped_target"]["joint_rate"], 0.0)
        self.assertEqual(
            cal["downstream_calibration"]["swapped_target"]["first_use_diverged_rate"], 1.0
        )
        self.assertEqual(
            set(cal["structure_cue_det_audit"].keys()), set(ec6_run.EXPECTED_STRUCT_AUDIT_KEYS)
        )
        for tag, rec in cal["structure_cue_det_audit"].items():
            self.assertEqual(rec["max_mean_diff"], 0.0, f"non-zero diff on {tag}: {rec}")
            self.assertLessEqual(rec["balanced_det_acc"], 0.60, f"leak in {tag}: {rec}")
            self.assertLessEqual(rec["cv_balanced_det_acc"], 0.60, f"cv leak in {tag}: {rec}")
            self.assertGreaterEqual(rec["positive_leak_control_bal_acc"], 0.99)
        for dsn, rec in cal["op_overlap_audit"].items():
            self.assertEqual(rec["redacted_byte_equal_rate"], 1.0)
            self.assertEqual(rec["equal_pred_rate"], 1.0)
            self.assertEqual(rec["balanced_det_acc"], 0.5)
            self.assertEqual(rec["twin_pair_exact_rate"], 0.0)
            self.assertLess(rec["forced_exact_acc"], 0.65)
        for dsn, rec in cal["value_blind_audit"].items():
            self.assertEqual(rec["redacted_byte_equal_rate"], 1.0)
            self.assertEqual(rec["equal_pred_rate"], 1.0)
            self.assertEqual(rec["balanced_det_acc"], 0.5)
            self.assertEqual(rec["twin_pair_exact_rate"], 0.0)

    def test_set_encoder_permutation_invariance(self):
        suite = ec6.generate_eval_suite(891601, smoke=True)
        eps = suite["singles"][("Q8", "d2_hop1")][:4]
        rng = np.random.default_rng(42)
        perm_eps = []
        for ep in eps:
            obs = list(ep.observations)
            rng.shuffle(obs)
            perm_eps.append(
                ec6.Episode(
                    tuple(obs), ep.q_s, ep.q_op, ep.label, ep.target, ep.family,
                    ep.slice_name, ep.proof_depth, ep.d1_only_forced, ep.base_table, ep.depth_tag,
                )
            )
        m = ec6.build_inducer("set-inducer", 891601, "cpu").eval()
        ox1, om1, qx1, _ = ec6.encode_episodes(eps)
        ox2, om2, qx2, _ = ec6.encode_episodes(perm_eps)
        with torch.no_grad():
            y1 = m(torch.from_numpy(ox1), torch.from_numpy(om1), torch.from_numpy(qx1))
            y2 = m(torch.from_numpy(ox2), torch.from_numpy(om2), torch.from_numpy(qx2))
        self.assertTrue(torch.allclose(y1, y2, atol=1e-5))

    def test_masked_b6b_downstream_executor_necessity_swap_and_abstain(self):
        core = ec6_run.build_analytical_b6b(891601, "cpu")
        suite = ec6.generate_eval_suite(891601, smoke=True)
        eps = ec6_run._downstream_episodes(suite)
        preds_ok = np.array([e.target for e in eps], dtype=np.int64)
        res, _ = ec6.evaluate_downstream_masked(core, eps, preds_ok, 891601, "cpu")
        self.assertEqual(res["with_induced_target"]["joint_rate"], 1.0)
        self.assertEqual(res["with_induced_retained"]["joint_rate"], 1.0)
        self.assertEqual(res["with_induced_retained"]["n_regressions"], 0)
        self.assertEqual(res["removed_target"]["explicit_missing_rate"], 1.0)
        self.assertEqual(res["removed_target"]["joint_rate"], 0.0)
        self.assertEqual(res["swapped_target"]["joint_rate"], 0.0)
        self.assertEqual(res["swapped_target"]["first_use_diverged_rate"], 1.0)
        self.assertIn("final_reconvergence_rate", res["swapped_target"])
        self.assertEqual(res["with_exact_solver_target"]["joint_rate"], 1.0)

        preds_abs = np.full(len(eps), ec6.ABSTAIN_CLASS, dtype=np.int64)
        res_abs, _ = ec6.evaluate_downstream_masked(core, eps, preds_abs, 891601, "cpu")
        self.assertEqual(res_abs["with_induced_target"]["explicit_missing_rate"], 1.0)
        self.assertEqual(res_abs["with_induced_target"]["joint_rate"], 0.0)
        self.assertEqual(res_abs["with_induced_retained"]["n_regressions"], 0)

    def test_aggregate_decision_validity_guards_negative(self):
        def _make_8_rows():
            rows = []
            for s in ec6.SEEDS:
                singles = {a: {f: {} for f in ec6.FAMILIES_TEST} for a in ec6.ALL_ARMS}
                pairs = {a: {f: {} for f in ec6.FAMILIES_TEST} for a in ec6.ALL_ARMS}
                for a in ec6.ALL_ARMS:
                    for f in ec6.FAMILIES_TEST:
                        for sn in ec6.SLICES_DET:
                            if a in ("exact-solver", "set-inducer"):
                                acc, nc = 1.0, 64
                            elif a == "missing-symbol" and sn == "d1_7of8":
                                acc, nc = 1.0, 64
                            elif a == "one-round-join" and sn == "d2_hop1":
                                acc, nc = 1.0, 64
                            elif a in ("query-only-prior", "per-stratum-majority"):
                                acc, nc = 0.125, 64
                            elif a == "endpoint-copy" and sn.startswith("d2_"):
                                acc, nc = 0.125, 64
                            else:
                                acc, nc = 0.0, 0
                            singles[a][f][sn] = {"exact_acc": acc, "n_committed": nc}
                        for sn in ec6.SLICES_AMBIG:
                            ab = 1.0 if a in ("exact-solver", "set-inducer") else 0.0
                            singles[a][f][sn] = {"abstain_rate": ab, "high_conf_wrong_rate": 0.0}
                        for pn in ec6.SLICES_PAIR:
                            pr = 1.0 if a in ("exact-solver", "set-inducer") else 0.0
                            pairs[a][f][pn] = {"pair_exact_rate": pr}
                ds = {}
                for a in ec6_run.DOWNSTREAM_ARMS:
                    jr = 1.0 if a in ("exact-solver", "set-inducer") else 0.0
                    ds[a] = {
                        "with_induced_target": {"joint_rate": jr},
                        "with_induced_retained": {"n_regressions": 0},
                        "removed_target": {"explicit_missing_rate": 1.0, "joint_rate": 0.0},
                        "swapped_target": {"joint_rate": 0.0, "first_use_diverged_rate": 1.0},
                    }
                gates = {
                    a: ec6_run._score_arm_seed_gates(a, singles[a], pairs[a], ds.get(a))
                    for a in ec6.ALL_ARMS
                }
                audit = {
                    k: {
                        "balanced_det_acc": 0.50,
                        "cv_balanced_det_acc": 0.50,
                        "positive_leak_control_bal_acc": 1.0,
                        "n_det": 192,
                        "n_amb": 48,
                    }
                    for k in ec6_run.EXPECTED_STRUCT_AUDIT_KEYS
                }
                op_ov = {
                    k: {
                        "redacted_byte_equal_rate": 1.0,
                        "equal_pred_rate": 1.0,
                        "balanced_det_acc": 0.5,
                        "twin_pair_exact_rate": 0.0,
                        "forced_exact_acc": 0.50,
                    }
                    for k in ec6_run.EXPECTED_OP_OVERLAP_KEYS
                }
                vb_aud = {
                    k: {
                        "redacted_byte_equal_rate": 1.0,
                        "equal_pred_rate": 1.0,
                        "balanced_det_acc": 0.5,
                        "twin_pair_exact_rate": 0.0,
                        "forced_exact_acc": 1.0 if k in ("d2_hop3", "d2_hop4") else 0.0,
                    }
                    for k in ec6_run.EXPECTED_VALUE_BLIND_KEYS
                }
                rows.append(
                    {
                        "seed": s,
                        "structure_cue_det_audit": audit,
                        "op_overlap_audit": op_ov,
                        "value_blind_audit": vb_aud,
                        "singles": singles,
                        "pairs": pairs,
                        "downstream": ds,
                        "gates": gates,
                    }
                )
            return rows

        dec = ec6_run.aggregate_decision(_make_8_rows())
        self.assertTrue(dec["run_valid"])
        self.assertTrue(dec["arms"]["set-inducer"]["stage_a_valid_pass"])
        self.assertTrue(dec["arms"]["set-inducer"]["stage_b_valid_pass"])

        # Negative A: exact-solver misses one slice -> run_valid=False, threshold_pass=True
        r_a = _make_8_rows()
        r_a[0]["singles"]["exact-solver"]["Q8"]["d2_hop4"]["exact_acc"] = 0.98
        dec_a = ec6_run.aggregate_decision(r_a)
        self.assertFalse(dec_a["controls"]["exact_solver_perfect_all_trials"])
        self.assertFalse(dec_a["run_valid"])
        self.assertTrue(dec_a["arms"]["set-inducer"]["stage_a_threshold_pass"])
        self.assertFalse(dec_a["arms"]["set-inducer"]["stage_a_valid_pass"])

        # Negative B: prefix-coverage > 0 -> run_valid=False
        r_b = _make_8_rows()
        r_b[0]["singles"]["prefix-coverage"]["Q8"]["d2_hop2"]["exact_acc"] = 0.1
        dec_b = ec6_run.aggregate_decision(r_b)
        self.assertFalse(dec_b["controls"]["prefix_coverage_defeated"])
        self.assertFalse(dec_b["run_valid"])

        # Negative C: missing one of the 6 required audit keys -> run_valid=False (#6302)
        r_c = _make_8_rows()
        del r_c[0]["structure_cue_det_audit"]["d2_hop4_matched"]
        dec_c = ec6_run.aggregate_decision(r_c)
        self.assertFalse(dec_c["controls"]["structure_cue_audit_balanced"])
        self.assertFalse(dec_c["run_valid"])

        # Negative D: dead positive leak control -> run_valid=False (#6302)
        r_d = _make_8_rows()
        r_d[0]["structure_cue_det_audit"]["d2_hop2_matched"]["positive_leak_control_bal_acc"] = 0.5
        dec_d = ec6_run.aggregate_decision(r_d)
        self.assertFalse(dec_d["controls"]["structure_cue_audit_balanced"])
        self.assertFalse(dec_d["run_valid"])

        # Negative E: value-blind-skeleton gets nonzero twin pair success -> False (#6322)
        r_e = _make_8_rows()
        r_e[0]["value_blind_audit"]["d2_hop3"]["twin_pair_exact_rate"] = 0.05
        dec_e = ec6_run.aggregate_decision(r_e)
        self.assertFalse(dec_e["controls"]["value_blind_defeated"])
        self.assertFalse(dec_e["run_valid"])

        # Negative F: structure-cue value acc >= 0.25 or one-round-join hop1 < 1.0 -> False (#6302)
        r_f = _make_8_rows()
        for f in ec6.FAMILIES_TEST:
            for sn in ec6.SLICES_DET:
                r_f[0]["singles"]["structure-cue-audit"][f][sn]["exact_acc"] = 0.30
        dec_f = ec6_run.aggregate_decision(r_f)
        self.assertFalse(dec_f["controls"]["structure_cue_value_below_25pct"])
        self.assertFalse(dec_f["run_valid"])

        r_g = _make_8_rows()
        r_g[0]["singles"]["one-round-join"]["Q8"]["d2_hop1"]["exact_acc"] = 0.95
        dec_g = ec6_run.aggregate_decision(r_g)
        self.assertFalse(dec_g["controls"]["one_round_join_isolated"])
        self.assertFalse(dec_g["run_valid"])

    def test_b6b_only_guard_smoke_recount_byte_identity_and_deep_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            core_root = Path(td) / "s2"
            x4_root = Path(td) / "x4"
            x4_root.mkdir()

            # Non-B6b-B arm MUST be rejected (#6295).
            for bad_arm in ("B6b-A", "B0-start0-B", "gru-cayley-B"):
                with self.assertRaises(ValueError):
                    ec6_run._verify_core_eligibility(core_root, bad_arm, None, "cpu", smoke=True)

            with self.assertRaises(ValueError):
                ec6_run._verify_core_eligibility(core_root, "B6b-B", None, "cpu", smoke=False)
            with mock.patch.object(
                ec4_run, "verify_stage2_parity_eligibility", side_effect=ValueError("failed <7/8")
            ):
                with self.assertRaises(ValueError):
                    ec6_run._verify_core_eligibility(
                        core_root, "B6b-B", core_root, "cpu", smoke=False
                    )

            cdir = core_root / "ec4-s2-891601-B6b-B"
            cdir.mkdir(parents=True)
            core = ec6_run.build_analytical_b6b(891601, "cpu")
            ckpt = cdir / "final.pt"
            torch.save(core.state_dict(), ckpt)
            core_sha = ec6_run.sha256_file(ckpt)

            plan = ec6_run.seed_plan(
                891601, "B6b-B", "cpu", smoke=True, core_final_sha256=core_sha
            )
            ec6_run.run_seed_cell(x4_root, core_root, plan)
            cell_dir = x4_root / plan["name"]
            r1 = ec6_run.recount_seed_cell(cell_dir, core_root, plan)
            r2 = ec6_run.recount_seed_cell(cell_dir, core_root, plan)
            self.assertEqual(json.dumps(r1, sort_keys=True), json.dumps(r2, sort_keys=True))
            self.assertTrue(r1["gates"]["exact-solver"]["stage_b_pass"])
            self.assertIn("1", r1["by_support_size"]["exact-solver"])

            rep_p = cell_dir / "report.json"
            orig_txt = rep_p.read_text()

            # Tamper 1 (#6295): clearing rejection_stats MUST be rejected!
            data = copy.deepcopy(json.loads(orig_txt))
            data["rejection_stats"] = {}
            rep_p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                ec6_run.recount_seed_cell(cell_dir, core_root, plan)
            rep_p.write_text(orig_txt)

            # Tamper 2 (#6295): setting exact-solver out_ind_tgt stopped=False + updating NPZ sha
            # MUST be rejected by termination invariant & downstream replay!
            ds_p = cell_dir / "downstream.npz"
            orig_ds_bytes = ds_p.read_bytes()
            with np.load(ds_p) as zd:
                arrs = {k: zd[k].copy() for k in zd.files}
            arrs["exact-solver__out_ind_tgt__stopped"][:] = False
            np.savez_compressed(ds_p, **arrs)
            data = copy.deepcopy(json.loads(orig_txt))
            data["files"]["downstream.npz"] = ec6_run.sha256_file(ds_p)
            rep_p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                ec6_run.recount_seed_cell(cell_dir, core_root, plan)
            ds_p.write_bytes(orig_ds_bytes)
            rep_p.write_text(orig_txt)

            # Tamper 3 (#6295): flipping a deterministic control prediction + updating NPZ sha
            # MUST be rejected by deterministic control re-check!
            sn_p = cell_dir / "singles.npz"
            orig_sn_bytes = sn_p.read_bytes()
            with np.load(sn_p) as zs:
                s_arrs = {k: zs[k].copy() for k in zs.files}
            s_arrs["prefix-coverage__Q8__d2_hop2__preds"][0] = 0
            np.savez_compressed(sn_p, **s_arrs)
            data = copy.deepcopy(json.loads(orig_txt))
            data["files"]["singles.npz"] = ec6_run.sha256_file(sn_p)
            rep_p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                ec6_run.recount_seed_cell(cell_dir, core_root, plan)
            # Tamper 4 (#6302): changing deterministic array dtype (int64->int32) MUST be rejected!
            s_arrs2 = dict(s_arrs)
            s_arrs2["prefix-coverage__Q8__d2_hop2__preds"] = s_arrs2[
                "prefix-coverage__Q8__d2_hop2__preds"
            ].astype(np.int32)
            s_arrs2["prefix-coverage__Q8__d2_hop2__preds"][:] = ec6.ABSTAIN_CLASS
            np.savez_compressed(sn_p, **s_arrs2)
            data = copy.deepcopy(json.loads(orig_txt))
            data["files"]["singles.npz"] = ec6_run.sha256_file(sn_p)
            rep_p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                ec6_run.recount_seed_cell(cell_dir, core_root, plan)
            sn_p.write_bytes(orig_sn_bytes)
            rep_p.write_text(orig_txt)

    def test_project_cost_cold_bank_separate_and_two_recounts(self):
        res = ec6_run.project_cost("cpu", steps=2, core_arm="B6b-B")
        self.assertTrue(res["is_projection"])
        self.assertTrue(res["reporting_only_no_cap"])
        self.assertGreaterEqual(res["cold_table_bank_s"], 0.0)
        lines = res["cost_lines_8_seeds_min"]
        for k in (
            "episode_gen_min",
            "inducer_train_min",
            "baseline_train_min",
            "eval_and_exec_min",
            "run_internal_recount_min",
            "standalone_verify_recount_min",
            "projected_run_total_min",
            "projected_run_plus_verify_min",
        ):
            self.assertIn(k, lines)
            self.assertGreaterEqual(lines[k], 0.0)
        self.assertEqual(lines["run_internal_recount_min"], lines["standalone_verify_recount_min"])
        self.assertGreater(
            lines["projected_run_plus_verify_min"], lines["projected_run_total_min"]
        )
        self.assertIn("cold_bank", res["projection_notes"])
        with self.assertRaises(ValueError):
            ec6_run.project_cost("cpu", steps=2, core_arm="B6b-A")


if __name__ == "__main__":
    unittest.main()
