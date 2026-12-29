"""CPU unit, property, and negative audit tests for E-C Phase D (I-034 / X4)."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from slrn import ec2, ec4, ec4_run, ec6, ec6_run, ec6_solver as sol


def _make_exact_b6b_core(seed):
    core = ec4.build_model("B6b-B", seed, "cpu").eval()
    with torch.no_grad():
        eye8 = torch.zeros(12, 8)
        eye8[:8, :8] = torch.eye(8)
        core.state_embed.weight.copy_(eye8)
        core.decoder.weight.copy_(eye8.T)
        core.branch_head.weight.zero_()
        core.branch_head.weight[0, 0] = 20.0
        core.branch_head.bias.fill_(-10.0)
        core.halt_head.weight.zero_()
        core.halt_head.weight[0, 0] = 20.0
        core.halt_head.bias.fill_(-10.0)
    return core


class TestEC6(unittest.TestCase):
    def test_exact_solver_3_labels_witnesses_and_negative_refutations(self):
        t_q8 = ec2.order8_groups()["Q8"]
        t_loop = ec2.nonassoc_loop_splits()["test"][0]

        # Forced D1 7/8
        obs_78 = [(s, (2,), int(t_q8[2, s])) for s in range(8) if s != 5]
        c_f = sol.solve_query(obs_78, 5, 2)
        self.assertEqual(c_f.label, "forced")
        self.assertEqual(c_f.value, int(t_q8[2, 5]))
        self.assertTrue(sol.verify_certificate(obs_78, 5, 2, c_f))
        self.assertEqual(sol.parallel_derivation_depth(obs_78, 5, 2)[0], 1)

        # Tampered forced certificate (wrong value) MUST be rejected.
        bad_f = sol.QueryCertificate(
            "forced", (c_f.value + 1) % 8, c_f.witness_1, None, c_f.nodes_searched
        )
        with self.assertRaises(ValueError):
            sol.verify_certificate(obs_78, 5, 2, bad_f)

        # Ambiguous (empty observations -> abstain with two distinct valid Latin witnesses)
        obs_amb = [(0, (0,), int(t_loop[0, 0]))]
        c_a = sol.solve_query(obs_amb, 3, 2)
        self.assertEqual(c_a.label, "abstain")
        self.assertTrue(sol.verify_certificate(obs_amb, 3, 2, c_a))
        self.assertIsNone(sol.parallel_derivation_depth(obs_amb, 3, 2)[0])

        # Tampered forced cert on an ambiguous query MUST be refuted!
        fake_forced = sol.QueryCertificate("forced", c_a.witness_1[2][3], c_a.witness_1, None, 1)
        with self.assertRaises(ValueError):
            sol.verify_certificate(obs_amb, 3, 2, fake_forced)

        # Tampered abstain cert with identical query values MUST be rejected!
        fake_amb = sol.QueryCertificate("abstain", None, c_a.witness_1, c_a.witness_1, 1)
        with self.assertRaises(ValueError):
            sol.verify_certificate(obs_amb, 3, 2, fake_amb)

        # Inconsistent 3rd output
        obs_inc = [(0, (1,), 2), (3, (1,), 2)]
        c_i = sol.solve_query(obs_inc, 4, 1)
        self.assertEqual(c_i.label, "inconsistent")
        self.assertTrue(sol.verify_certificate(obs_inc, 4, 1, c_i))

        # 4-hop D2 chain on non-associative loop: depth == 4, latin_only == None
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

    def test_isotopy_split_zero_overlap_and_value_balance(self):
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

    def test_matched_structure_and_baseline_isolation(self):
        suite = ec6.generate_eval_suite(891601, smoke=True)
        # Verify d1_partial_line and d1_partial_ambig have identical structural counts.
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
                    self.assertEqual(row_d, 5)
                    self.assertEqual(col_d, 5)

        cal = ec6_run.calibrate_cpu(891601, smoke=True)
        self.assertTrue(cal["calibration_ok"])
        self.assertEqual(cal["inconsistent_probe_label"], "inconsistent")
        self.assertLess(cal["query_only_prior_mean_det_acc"], 0.25)
        self.assertLess(cal["structure_cue_value_mean_det_acc"], 0.25)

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
                    ep.slice_name, ep.proof_depth, ep.d1_only_forced, ep.base_table,
                )
            )
        m = ec6.build_inducer("set-inducer", 891601, "cpu").eval()
        ox1, om1, qx1, _ = ec6.encode_episodes(eps)
        ox2, om2, qx2, _ = ec6.encode_episodes(perm_eps)
        with torch.no_grad():
            y1 = m(torch.from_numpy(ox1), torch.from_numpy(om1), torch.from_numpy(qx1))
            y2 = m(torch.from_numpy(ox2), torch.from_numpy(om2), torch.from_numpy(qx2))
        self.assertTrue(torch.allclose(y1, y2, atol=1e-5))

    def test_masked_b6b_downstream_executor_necessity_and_abstain(self):
        core = _make_exact_b6b_core(891601)
        suite = ec6.generate_eval_suite(891601, smoke=True)
        eps = suite["singles"][("Z4xZ2", "d1_partial_line")]
        preds_ok = np.array([e.target for e in eps], dtype=np.int64)
        res, _ = ec6.evaluate_downstream_masked(core, eps, preds_ok, 891601, "cpu")
        self.assertEqual(res["with_induced_target"]["joint_rate"], 1.0)
        self.assertEqual(res["with_induced_retained"]["joint_rate"], 1.0)
        self.assertEqual(res["with_induced_retained"]["n_regressions"], 0)
        self.assertEqual(res["removed_target"]["explicit_missing_rate"], 1.0)
        self.assertEqual(res["removed_target"]["joint_rate"], 0.0)
        self.assertEqual(res["swapped_target"]["joint_rate"], 0.0)
        self.assertEqual(res["with_exact_solver_target"]["joint_rate"], 1.0)

        # Abstained predictions leave target masked -> 100% explicit missing on target words!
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
                        "swapped_target": {"joint_rate": 0.0},
                    }
                gates = {
                    a: ec6_run._score_arm_seed_gates(a, singles[a], pairs[a], ds.get(a))
                    for a in ec6.ALL_ARMS
                }
                rows.append(
                    {
                        "seed": s,
                        "singles": singles,
                        "pairs": pairs,
                        "downstream": ds,
                        "gates": gates,
                    }
                )
            return rows

        # Positive case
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

        # Negative B: query-only-prior >= 0.25 -> run_valid=False
        r_b = _make_8_rows()
        for row in r_b:
            for f in ec6.FAMILIES_TEST:
                for sn in ec6.SLICES_DET:
                    row["singles"]["query-only-prior"][f][sn]["exact_acc"] = 0.30
        dec_b = ec6_run.aggregate_decision(r_b)
        self.assertFalse(dec_b["controls"]["query_only_prior_below_25pct"])
        self.assertFalse(dec_b["run_valid"])

        # Negative C: endpoint-copy solves pair_d2_binding_swap -> run_valid=False
        r_c = _make_8_rows()
        r_c[0]["pairs"]["endpoint-copy"]["Q8"]["pair_d2_binding_swap"]["pair_exact_rate"] = 0.1
        dec_c = ec6_run.aggregate_decision(r_c)
        self.assertFalse(dec_c["controls"]["endpoint_copy_defeated"])
        self.assertFalse(dec_c["run_valid"])

        # Negative D: missing-symbol solves d1_partial_line -> run_valid=False
        r_d = _make_8_rows()
        r_d[0]["singles"]["missing-symbol"]["loops"]["d1_partial_line"]["exact_acc"] = 0.1
        dec_d = ec6_run.aggregate_decision(r_d)
        self.assertFalse(dec_d["controls"]["missing_symbol_isolated"])
        self.assertFalse(dec_d["run_valid"])

    def test_eligibility_gate_smoke_recount_byte_identity_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            core_root = Path(td) / "s2"
            x4_root = Path(td) / "x4"
            x4_root.mkdir()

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
            core = _make_exact_b6b_core(891601)
            ckpt = cdir / "final.pt"
            torch.save(core.state_dict(), ckpt)
            core_sha = ec6_run.sha256_file(ckpt)

            plan = ec6_run.seed_plan(
                891601, "B6b-B", "cpu", smoke=True, core_final_sha256=core_sha
            )
            ec6_run.run_seed_cell(x4_root, core_root, plan)
            r1 = ec6_run.recount_seed_cell(x4_root / plan["name"], core_root, plan)
            r2 = ec6_run.recount_seed_cell(x4_root / plan["name"], core_root, plan)
            self.assertEqual(json.dumps(r1, sort_keys=True), json.dumps(r2, sort_keys=True))
            self.assertTrue(r1["gates"]["exact-solver"]["stage_b_pass"])
            self.assertEqual(r1["downstream"]["exact-solver"]["removed_target"]["joint_rate"], 0.0)
            self.assertEqual(
                r1["downstream"]["exact-solver"]["removed_target"]["explicit_missing_rate"], 1.0
            )

            # Tampered train_pool_digest MUST be rejected.
            rep_p = x4_root / plan["name"] / "report.json"
            orig_txt = rep_p.read_text()
            for field in ("train_pool_digest", "eval_suite_digest"):
                data = json.loads(orig_txt)
                data[field] = "bogus"
                rep_p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
                with self.assertRaises(ValueError):
                    ec6_run.recount_seed_cell(x4_root / plan["name"], core_root, plan)
                rep_p.write_text(orig_txt)

            # Mutated metric inside report.json MUST be rejected.
            data = copy.deepcopy(json.loads(orig_txt))
            data["singles"]["exact-solver"]["Q8"]["d2_hop1"]["exact_acc"] = 0.5
            rep_p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                ec6_run.recount_seed_cell(x4_root / plan["name"], core_root, plan)
            rep_p.write_text(orig_txt)

    def test_project_cost_reporting_only_and_two_recounts(self):
        res = ec6_run.project_cost("cpu", steps=2, core_arm="B6b-B")
        self.assertTrue(res["is_projection"])
        self.assertTrue(res["reporting_only_no_cap"])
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
        self.assertEqual(res["per_seed_s"]["recount_io_allowance_s"], 0.5)
        self.assertIn("excluded_overhead", res["projection_notes"])


if __name__ == "__main__":
    unittest.main()
