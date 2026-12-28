"""Unit, parity, tamper-rejection, and CPU smoke tests for E-C Phase B (I-032)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from slrn import eb, ec2, ec4, ec4_run


class TestEC4PhaseB(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_locked_arm_grid_and_metadata(self):
        self.assertEqual(
            ec4.BASE_ARMS,
            ("B0", "B0-start0", "B6r", "B6b", "B1-Urand", "B1-both", "B1-start", "B4"),
        )
        self.assertEqual(len(ec4.STAGE1_ARMS), 16)
        self.assertEqual(len(ec4_run.STAGE1_CELLS), 64)
        self.assertEqual(ec4.STAGE1_SEEDS, (891501, 891502, 891503, 891504))
        self.assertEqual(len(ec4.STAGE2_SEEDS), 8)
        self.assertEqual(set(ec4.STAGE1_SEEDS) & set(ec4.STAGE2_SEEDS), set())

        # B4-A must NOT be labeled strict answer-only (#6108).
        b4a = ec4.arm_metadata("B4-A")
        self.assertIn("occupancy auxiliary", b4a["supervision_label"])
        self.assertIn("not strict answer-only", b4a["supervision_label"])
        self.assertEqual(ec4.arm_metadata("B0-A")["supervision_label"], "strict answer-only")
        self.assertEqual(ec4.arm_metadata("B6b-B")["params"], 220)
        self.assertEqual(ec4.arm_metadata("B6r-B")["params"], 324)

    def test_paired_initialization_and_b6b_rng_isolation(self):
        seed = 891501
        models = {arm: ec4.build_model(f"{arm}-B", seed, "cpu") for arm in ec4.BASE_ARMS}
        b0 = models["B0"]

        for arm, m in models.items():
            n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
            expected = 220 if arm == "B6b" else 324
            self.assertEqual(n_params, expected, arm)

        for arm, m in models.items():
            self.assertTrue(torch.equal(m.decoder.weight, b0.decoder.weight), arm)
            self.assertTrue(torch.equal(m.branch_head.weight, b0.branch_head.weight), arm)
            self.assertTrue(torch.equal(m.branch_head.bias, b0.branch_head.bias), arm)
            self.assertTrue(torch.equal(m.halt_head.weight, b0.halt_head.weight), arm)
            self.assertTrue(torch.equal(m.halt_head.bias, b0.halt_head.bias), arm)

        for arm in ("B0-start0", "B6r", "B6b", "B1-start"):
            self.assertTrue(
                torch.equal(models[arm].state_embed.weight, b0.state_embed.weight), arm
            )
        for arm in ("B0-start0", "B6r", "B1-start"):
            self.assertTrue(torch.equal(models[arm].query_proj.weight, b0.query_proj.weight), arm)
        self.assertIsNone(models["B6b"].query_proj)

    def test_three_way_init_split_math_and_probes(self):
        seed = 891502
        b0 = ec4.build_model("B0-B", seed, "cpu")
        b1_u = ec4.build_model("B1-Urand-B", seed, "cpu")
        b1_b = ec4.build_model("B1-both-B", seed, "cpu")
        b1_s = ec4.build_model("B1-start-B", seed, "cpu")
        b4 = ec4.build_model("B4-B", seed, "cpu")

        eye8 = torch.eye(8)
        e_u = b1_u.state_embed.weight
        self.assertLess((e_u.T @ e_u - eye8).abs().max().item(), 1e-5)
        self.assertTrue(torch.allclose(b1_u.query_proj.weight, e_u.T, atol=1e-6))
        self.assertEqual(b1_u.query_proj.bias.abs().max().item(), 0.0)
        p_u = ec4.probe_model(b1_u)
        self.assertEqual(p_u["round_trip_exact"], 8)
        self.assertAlmostEqual(p_u["min_top2_gap"], 1.0, places=5)

        e_b = b1_b.state_embed.weight
        self.assertLess((e_b.T @ e_b - eye8).abs().max().item(), 1e-5)
        self.assertLess((e_b[:, 0] - b1_b.start).abs().max().item(), 1e-5)
        self.assertTrue(torch.equal(b1_b.state_embed.weight, b4.state_embed.weight))
        self.assertTrue(torch.equal(b1_b.query_proj.weight, b4.query_proj.weight))
        p_b = ec4.probe_model(b1_b)
        self.assertEqual(p_b["executed_start_slot"], 0)
        self.assertAlmostEqual(p_b["signed_slot0_margin"], 1.0, places=5)
        self.assertEqual(p_b["round_trip_exact"], 8)
        self.assertAlmostEqual(p_b["min_top2_gap"], 1.0, places=5)

        self.assertTrue(torch.equal(b1_s.state_embed.weight, b0.state_embed.weight))
        self.assertTrue(torch.equal(b1_s.query_proj.weight, b0.query_proj.weight))
        self.assertTrue(torch.equal(b1_s.query_proj.bias[1:], b0.query_proj.bias[1:]))
        p_s = ec4.probe_model(b1_s)
        self.assertEqual(p_s["executed_start_slot"], 0)
        self.assertAlmostEqual(p_s["signed_slot0_margin"], 1.0, places=5)

    def test_forced_start_probe_distinction_and_architectural_2x2(self):
        seed = 891501
        b0 = ec4.build_model("B0-B", seed, "cpu")
        b0s = ec4.build_model("B0-start0-B", seed, "cpu")
        b6r = ec4.build_model("B6r-B", seed, "cpu")
        b6b = ec4.build_model("B6b-B", seed, "cpu")

        p0 = ec4.probe_model(b0)
        p0s = ec4.probe_model(b0s)
        p6r = ec4.probe_model(b6r)
        p6b = ec4.probe_model(b6b)

        self.assertFalse(p0["executed_start_forced"])
        self.assertTrue(p0s["executed_start_forced"])
        self.assertEqual(p0s["executed_start_slot"], 0)
        self.assertIsNone(p0s["signed_slot0_margin"])
        self.assertEqual(p0s["unused_learned_start_slot"], p0["executed_start_slot"])
        self.assertAlmostEqual(
            p0s["unused_learned_slot0_margin"], p0["signed_slot0_margin"], places=6
        )

        self.assertFalse(p6r["executed_start_forced"])
        self.assertEqual(p6r["executed_start_slot"], p0["executed_start_slot"])
        self.assertEqual(p6r["round_trip_exact"], 8)

        self.assertTrue(p6b["executed_start_forced"])
        self.assertEqual(p6b["executed_start_slot"], 0)
        self.assertIsNone(p6b["unused_learned_start_slot"])
        self.assertIsNone(p6b["Q_svals"])
        self.assertEqual(p6b["round_trip_exact"], 8)

    def test_pre_update_branch_coeff_and_b4_soft_slot_labels(self):
        # Finding 2 (#6125): step-1 branch_read_coeff MUST be captured before opt.step,
        # and B4 soft-training slot MUST be labeled soft_argmax_diagnostic.
        m_s0 = ec4.build_model("B0-start0-B", 891501, "cpu")
        pre_coeff = float(m_s0.branch_head.weight[0, 0].item())
        rows_s0 = []
        ec4.fit_model(m_s0, "B0-start0-B", 891501, 2, 12000, 16, "cpu", rows_s0.append)
        self.assertAlmostEqual(rows_s0[0]["branch_read_coeff"], pre_coeff, places=7)
        self.assertEqual(rows_s0[0]["start_slot_mode"], "forced_discrete")
        self.assertEqual(rows_s0[0]["executed_start_slot"], 0)
        self.assertIsNone(rows_s0[0]["start_slot_argmax_diagnostic"])

        m_b4 = ec4.build_model("B4-A", 891501, "cpu")
        rows_b4 = []
        info_b4 = ec4.fit_model(m_b4, "B4-A", 891501, 2, 12000, 16, "cpu", rows_b4.append)
        self.assertEqual(rows_b4[0]["start_slot_mode"], "soft_argmax_diagnostic")
        self.assertIsNone(rows_b4[0]["executed_start_slot"])
        self.assertEqual(rows_b4[0]["start_slot_argmax_diagnostic"], 0)
        self.assertEqual(
            info_b4["start_trajectory"]["trajectory_slot_basis"],
            "soft_argmax_diagnostic_during_anneal",
        )

    def test_hop1_occupancy_matches_full_rollout_exactly(self):
        batches = ec4.generate_fresh_d12_batches(
            891501, ec4.STAGE1_FRESH_SALT, n_batches=2, size=16
        )
        for arm in ("B0-B", "B0-start0-B", "B6r-B", "B6b-B", ec4.GRU_CONTROL):
            m = ec4.build_model(arm, 891501, "cpu").eval()
            full_m, full_arrs = ec4.evaluate_fresh_d12(m, batches, "cpu")
            fast_occ, fast_slots = ec4.evaluate_hop1_occupancy(m, batches, "cpu")
            self.assertEqual(fast_occ, full_m["occupancy_after_hop0"], arm)
            self.assertTrue(np.array_equal(fast_slots, full_arrs["hop1_slots"]), arm)

    def test_eb_anneal_parity_and_schedule_truncation_bit_identity(self):
        for step_idx in (0, 1, 999, 2399, 2999, 5999, 6000, 11999):
            self.assertEqual(
                ec4.selector_temperature("B4-B", step_idx, 12000),
                eb.temperature("combo", step_idx, 12000),
            )
            self.assertEqual(
                ec4.selector_temperature("B4-A", step_idx, 12000),
                eb.temperature("combo", step_idx, 12000),
            )
            self.assertIsNone(ec4.selector_temperature("B0-B", step_idx, 12000))

        for arm in ("B0-B", "B4-B", "B6r-A"):
            m_short = ec4.build_model(arm, 891501, "cpu")
            m_long = ec4.build_model(arm, 891501, "cpu")
            rows_s, rows_l = [], []
            ec4.fit_model(m_short, arm, 891501, 4, 12000, 16, "cpu", rows_s.append)
            ec4.fit_model(m_long, arm, 891501, 6, 12000, 16, "cpu", rows_l.append)
            self.assertEqual(rows_s, rows_l[:4], arm)

        m_pre = ec4.build_model("B0-B", 891501, "cpu")
        rows_pre = []
        ec4.fit_model(m_pre, "B0-B", 891501, 5, 12000, 16, "cpu", rows_pre.append)
        self.assertTrue(all(r["answer_ce"] is None for r in rows_pre))

    def test_soft_diagnostic_differs_from_hard_argmax_discard(self):
        model = ec4.build_model("B4-B", 891501, "cpu").eval()
        batches = ec4.generate_fresh_d12_batches(891501, ec4.STAGE1_FRESH_SALT, n_batches=1, size=8)
        b = batches[0]
        g_keys, g_pay, start_q = ec2.build_graph_tensors(b, "cpu")
        op_keys, op_vals = ec2.build_op_payload(b, b.table_a, b.branch_a, "cpu")
        g_bank = ec2.store_graph(g_keys, g_pay, "slot")
        o_bank, _, _ = ec2.store_op_cartridge(op_keys, op_vals, "slot-factored")
        with torch.no_grad():
            tr_hard = model(g_bank, o_bank, start_q)
            tr_soft = model(g_bank, o_bank, start_q, temp=0.5, soft_eval=True)
        self.assertGreater((tr_hard.raw_h - tr_soft.raw_h).abs().max().item(), 1e-3)

    def test_fresh_d12_disjoint_from_training_and_6071(self):
        f_s1 = ec4.generate_fresh_d12_batches(891501, ec4.STAGE1_FRESH_SALT, n_batches=2, size=16)
        f_s2 = ec4.generate_fresh_d12_batches(891501, ec4.STAGE2_FRESH_SALT, n_batches=2, size=16)
        old_6071 = [
            ec2.generate_training_batch(891501, 12000 + i, size=16, k=12, group_only=False)
            for i in range(2)
        ]
        self.assertNotEqual(ec4.digest_batch_list(f_s1), ec4.digest_batch_list(old_6071))
        self.assertNotEqual(ec4.digest_batch_list(f_s2), ec4.digest_batch_list(old_6071))
        self.assertNotEqual(ec4.digest_batch_list(f_s1), ec4.digest_batch_list(f_s2))

    def test_exploratory_early_stop_and_ranking_rules(self):
        m = ec4.build_model("B0-B", 891502, "cpu")
        with torch.no_grad():
            m.query_proj.bias.fill_(0.0)
            m.query_proj.bias[1] = 20.0
            m.branch_head.weight.zero_()
            m.branch_head.bias.zero_()
        info = ec4.fit_model(
            m,
            "B0-B",
            891502,
            10,
            12000,
            16,
            "cpu",
            lambda _: None,
            enable_early_stop=True,
            early_stop_step=4,
            early_stop_window=3,
            sustained_run=3,
        )
        self.assertTrue(info["early_stopped"])
        self.assertEqual(info["stop_reason"], "early_stopped_plateau_1k")
        self.assertEqual(info["steps_completed"], 4)
        self.assertIn("step_4", info["probes"])

        perfect_d12 = {"d1": {"n": 1536, "joint": 1536}, "d2": {"n": 1536, "joint": 1536}}
        perfect_probe = {
            "executed_start_slot": 0,
            "round_trip_exact": 8,
            "canonical_decoder_acc": 8,
            "branch_tt_errors": 0,
            "min_top2_gap": 2.0,
        }
        self.assertFalse(ec4.stage1_seed_qualifies(perfect_d12, perfect_probe, True))
        self.assertTrue(ec4.stage1_seed_qualifies(perfect_d12, perfect_probe, False))

        rows = []
        for arm in ec4.STAGE1_ARMS:
            for s in ec4.STAGE1_SEEDS:
                qual = arm in ("B6b-B", "B1-both-B", "B4-B")
                d2_j = 1500 if arm in ("B1-both-B", "B6b-B") else 1490
                rows.append(
                    {
                        "seed": s,
                        "arm": arm,
                        "qualifies": qual,
                        "early_stopped": False,
                        "fresh_d12": {
                            "d1": {"n": 1536, "joint": 1536},
                            "d2": {"n": 1536, "joint": d2_j},
                        },
                        "final_probe": {"min_top2_gap": 2.0},
                    }
                )
        ranked = ec4.rank_stage1_variants(rows)
        self.assertEqual(ranked["tiers"]["B"]["advanced_non_b0"], ["B1-both-B", "B6b-B"])
        self.assertFalse(ranked["tiers"]["B"]["zero_qualifiers_halt"])
        self.assertEqual(ranked["tiers"]["A"]["advanced_non_b0"], [])
        self.assertTrue(ranked["tiers"]["A"]["zero_qualifiers_halt"])

    def test_stage1_smoke_full_and_stopped_and_tamper_regressions(self):
        # Findings 1 & 3 (#6125): verify intermediate checkpoint occupancy + strict tamper catches.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "s1"
            root.mkdir()
            # 1. Run B0-B (early-stopped at step 6 in smoke), B6b-B (forced start, full 12), B4-A.
            for arm in ("B0-B", "B6b-B", "B4-A"):
                plan = ec4_run.stage1_cell_plan(891502, arm, "cpu", smoke=True)
                ec4_run.run_stage1_cell(root, plan)
                r1 = ec4_run.recount_stage1_cell(root / plan["name"], plan)
                r2 = ec4_run.recount_stage1_cell(root / plan["name"], plan)
                self.assertEqual(json.dumps(r1, sort_keys=True), json.dumps(r2, sort_keys=True))
                # Every reached checkpoint probe MUST include occupancy_after_hop0.
                for k, p in r1["probes"].items():
                    self.assertIn("occupancy_after_hop0", p, (arm, k))
                    self.assertEqual(p["occupancy_after_hop0"]["n_total"], 64)
                self.assertIn("step_6", r1["probes"])

            # Verify B0-B stopped at step 6 in smoke (seed 891502 starts off-zero) and still has
            # step_6 probe + occupancy verified.
            p_b0 = ec4_run.stage1_cell_plan(891502, "B0-B", "cpu", smoke=True)
            rep_b0_path = root / p_b0["name"] / "report.json"
            rep_b0 = json.loads(rep_b0_path.read_text())
            self.assertTrue(rep_b0["early_stopped"])
            self.assertEqual(rep_b0["steps_completed"], 6)
            self.assertEqual(
                set(rep_b0["probes"].keys()), {"step_0", "step_4", "step_6", "final"}
            )

            # Tamper A: flip early_stopped on stopped fit contradicting cutoff window -> REJECT.
            bad_b0 = json.loads(json.dumps(rep_b0))
            bad_b0["early_stopped"] = False
            bad_b0["stop_reason"] = "completed"
            rep_b0_path.write_text(json.dumps(bad_b0, indent=2, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                ec4_run.recount_stage1_cell(root / p_b0["name"], p_b0)
            rep_b0_path.write_text(json.dumps(rep_b0, indent=2, sort_keys=True) + "\n")

            # Tamper B (#6125): forced-start B6b-B with first_select_0_step=None -> REJECT.
            p_b6b = ec4_run.stage1_cell_plan(891502, "B6b-B", "cpu", smoke=True)
            rep_b6b_path = root / p_b6b["name"] / "report.json"
            rep_b6b = json.loads(rep_b6b_path.read_text())
            bad_traj = json.loads(json.dumps(rep_b6b))
            bad_traj["start_trajectory"]["first_select_0_step"] = None
            rep_b6b_path.write_text(json.dumps(bad_traj, indent=2, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                ec4_run.recount_stage1_cell(root / p_b6b["name"], p_b6b)

            # Tamper C (#6125): drop an intermediate probe -> REJECT.
            bad_probe = json.loads(json.dumps(rep_b6b))
            del bad_probe["probes"]["step_6"]
            rep_b6b_path.write_text(json.dumps(bad_probe, indent=2, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                ec4_run.recount_stage1_cell(root / p_b6b["name"], p_b6b)
            rep_b6b_path.write_text(json.dumps(rep_b6b, indent=2, sort_keys=True) + "\n")

            # Tamper D (#6125): B4-A hard result labeled soft OR soft temp = 999 -> REJECT.
            p_b4 = ec4_run.stage1_cell_plan(891502, "B4-A", "cpu", smoke=True)
            rep_b4_path = root / p_b4["name"] / "report.json"
            rep_b4 = json.loads(rep_b4_path.read_text())

            bad_hard_lbl = json.loads(json.dumps(rep_b4))
            bad_hard_lbl["fresh_d12"]["soft_eval"] = True
            rep_b4_path.write_text(json.dumps(bad_hard_lbl, indent=2, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                ec4_run.recount_stage1_cell(root / p_b4["name"], p_b4)

            bad_temp = json.loads(json.dumps(rep_b4))
            bad_temp["eval_soft_d12"]["temperature"] = 999.0
            rep_b4_path.write_text(json.dumps(bad_temp, indent=2, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                ec4_run.recount_stage1_cell(root / p_b4["name"], p_b4)
            rep_b4_path.write_text(json.dumps(rep_b4, indent=2, sort_keys=True) + "\n")

    def test_stage2_mandatory_controls_and_parity_eligibility_gates(self):
        # Findings 4 & 5 (#6126 / #6130):
        # (a) non-smoke Stage 2 refuses missing mandatory controls.
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                ec4_run.verify_stage1_root_for_advancement(Path(td), ("B6r-A",), "cpu")

            # (b) non-smoke parity refuses before any M8b compute when Stage 2 cells are missing
            # or fail stage2_pass.
            with self.assertRaises(ValueError):
                ec4_run.verify_stage2_parity_eligibility(
                    Path(td), ("B6b-B",), "cpu", smoke=False
                )

            # (c) aggregate_parity_decision requires >= 7 full Stage 2 passes (not just transfer).
            fake_rows = [
                {
                    "name": f"ec4-s2b-{s}-B6b-B",
                    "seed": s,
                    "arm": "B6b-B",
                    "m8b_cert": {
                        "max_abs_err": 1e-6,
                        "max_cond": 10.0,
                        "all_active": True,
                        "ids_exact": True,
                    },
                    "wrong_table_ctrl": {"sanity_ok": True},
                    "stage2_seed_pass": False,  # failed fresh d1/2!
                    "slot_factored_transfer_pass": True,
                    "m8b_transfer_pass": True,
                    "verdict_match": True,
                    "max_abs_panel_diff": 0,
                }
                for s in ec4.STAGE2_SEEDS
            ]
            pdec = ec4_run.aggregate_parity_decision(fake_rows, ("B6b-B",))["B6b-B"]
            self.assertFalse(pdec["parity_pass"])

    def test_stage1_zero_qualifier_halt_either_tier_and_parity_single_manifest(self):
        # Finding 1 (#6135): stop for review if EITHER B or A tier has zero qualifiers.
        def _make_64_rows(qual_arms):
            rows = []
            for seed, arm in ec4_run.STAGE1_CELLS:
                q = arm in qual_arms
                rows.append(
                    {
                        "name": f"ec4-s1-{seed}-{arm}",
                        "seed": seed,
                        "arm": arm,
                        "report_sha256": "a" * 64,
                        "qualifies": q,
                        "early_stopped": False,
                        "fresh_d12": {
                            "d1": {"n": 1536, "joint": 1536 if q else 500},
                            "d2": {"n": 1536, "joint": 1500 if q else 500},
                        },
                        "final_probe": {"min_top2_gap": 2.0 if q else 0.001},
                    }
                )
            return rows

        def _fake_manifest(qual_arms):
            rows = _make_64_rows(qual_arms)
            return ec4.rank_stage1_variants(rows), "b" * 64

        with tempfile.TemporaryDirectory() as td:
            s1_root = Path(td) / "s1"
            s2_root = Path(td) / "s2"
            s1_root.mkdir()
            s2_root.mkdir()
            ctrl = list(ec4_run.MANDATORY_STAGE2_ARMS)

            # Case 1: neither tier qualifies -> halt.
            with mock.patch.object(
                ec4_run, "verify_stage1_manifest", return_value=_fake_manifest(set())
            ):
                with self.assertRaises(ValueError):
                    ec4_run.verify_stage1_root_for_advancement(s1_root, tuple(ctrl), "cpu")

            # Case 2: B halted, A populated (B6r-A alone) -> halt (#6135).
            with mock.patch.object(
                ec4_run, "verify_stage1_manifest", return_value=_fake_manifest({"B6r-A"})
            ):
                with self.assertRaises(ValueError):
                    ec4_run.verify_stage1_root_for_advancement(
                        s1_root, tuple([*ctrl, "B6r-A"]), "cpu"
                    )

            # Case 3: B populated (B6b-B alone), A halted -> halt (#6135).
            with mock.patch.object(
                ec4_run, "verify_stage1_manifest", return_value=_fake_manifest({"B6b-B"})
            ):
                with self.assertRaises(ValueError):
                    ec4_run.verify_stage1_root_for_advancement(
                        s1_root, tuple([*ctrl, "B6b-B"]), "cpu"
                    )

            # Case 4: BOTH B and A populated -> passes with exact matched arms.
            both = {"B6b-B", "B6r-A"}
            with mock.patch.object(
                ec4_run, "verify_stage1_manifest", return_value=_fake_manifest(both)
            ):
                ranking, sha = ec4_run.verify_stage1_root_for_advancement(
                    s1_root, tuple([*ctrl, "B6b-B", "B6r-A"]), "cpu"
                )
                self.assertEqual(sha, "b" * 64)
                self.assertEqual(ranking["tiers"]["B"]["advanced_non_b0"], ["B6b-B"])
                self.assertEqual(ranking["tiers"]["A"]["advanced_non_b0"], ["B6r-A"])

            # Finding 2 (#6135): parity eligibility MUST reject 8 distinct 64-hex manifests and
            # accept 8 seeds bound to the single verified Stage 1 manifest (requested passing arm).
            def _write_fake_s2_cells(manifests_by_seed):
                for s, m_sha in manifests_by_seed.items():
                    d = s2_root / f"ec4-s2-{s}-B6b-B"
                    d.mkdir(parents=True, exist_ok=True)
                    p = ec4_run.stage2_cell_plan(
                        s, "B6b-B", "cpu", smoke=False, stage1_manifest_sha256=m_sha
                    )
                    (d / "plan.json").write_text(json.dumps(p) + "\n")
                    (d / "report.json").write_text("{}\n")

            def _fake_recount_s2(out, plan, *, probe_device=None):
                return {
                    "name": plan["name"],
                    "seed": plan["seed"],
                    "arm": plan["arm"],
                    "final_pt_sha256": "c" * 64,
                    "seed_pass": True,
                    "fresh_d12_pass": True,
                    "transfer": {"transfer_pass": True},
                    "wrong_table_ctrl": {"sanity_ok": True},
                    "panel_counts": {},
                }

            # Eight distinct 64-hex manifests -> MUST reject!
            diff_manifests = {s: f"{i:064x}" for i, s in enumerate(ec4.STAGE2_SEEDS, 1)}
            _write_fake_s2_cells(diff_manifests)
            with (
                mock.patch.object(
                    ec4_run, "verify_stage1_manifest", return_value=_fake_manifest(both)
                ),
                mock.patch.object(ec4_run, "recount_stage2_cell", side_effect=_fake_recount_s2),
            ):
                with self.assertRaises(ValueError):
                    ec4_run.verify_stage2_parity_eligibility(
                        s2_root, ("B6b-B",), "cpu", smoke=False, stage1_root=s1_root
                    )

            # All 8 seeds bound to the ONE verified Stage 1 manifest -> accepted for B6b-B alone!
            same_manifests = {s: "b" * 64 for s in ec4.STAGE2_SEEDS}
            _write_fake_s2_cells(same_manifests)
            with (
                mock.patch.object(
                    ec4_run, "verify_stage1_manifest", return_value=_fake_manifest(both)
                ),
                mock.patch.object(ec4_run, "recount_stage2_cell", side_effect=_fake_recount_s2),
            ):
                elig = ec4_run.verify_stage2_parity_eligibility(
                    s2_root, ("B6b-B",), "cpu", smoke=False, stage1_root=s1_root
                )
                self.assertEqual(elig["stage1_manifest_sha256"], "b" * 64)
                self.assertEqual(len(elig["rows"]), 8)
                # Non-advancing arm rejected even with matching manifest!
                with self.assertRaises(ValueError):
                    ec4_run.verify_stage2_parity_eligibility(
                        s2_root, ("B4-B",), "cpu", smoke=False, stage1_root=s1_root
                    )

    def test_stage2_and_stage2b_m8b_parity_smoke_and_slot_factored_wt(self):
        with tempfile.TemporaryDirectory() as td:
            s2_root = Path(td) / "s2"
            s2b_root = Path(td) / "s2b"
            s2_root.mkdir()
            s2b_root.mkdir()

            for arm in ("B6b-B", ec4.GRU_CONTROL):
                plan = ec4_run.stage2_cell_plan(891601, arm, "cpu", smoke=True)
                ec4_run.run_stage2_cell(s2_root, plan)
                r1 = ec4_run.recount_stage2_cell(s2_root / plan["name"], plan)
                r2 = ec4_run.recount_stage2_cell(s2_root / plan["name"], plan)
                self.assertEqual(json.dumps(r1, sort_keys=True), json.dumps(r2, sort_keys=True))
                self.assertEqual(r1["wrong_table_ctrl"]["memory_mode"], "slot_factored")
                self.assertEqual(r1["wrong_table_ctrl"]["cf_route_two_side_n"], 16)
                for p in r1["probes"].values():
                    self.assertIn("occupancy_after_hop0", p)
                if arm == ec4.GRU_CONTROL:
                    self.assertEqual(r1["final_probe"]["kind"], "gru")
                    self.assertIn("two_read_decoder_acc", r1["final_probe"])

            s2_rep = json.loads((s2_root / "ec4-s2-891601-B6b-B" / "report.json").read_text())
            p_plan = ec4_run.parity_cell_plan(
                891601, "B6b-B", "cpu", smoke=True, stage2_final_sha256=s2_rep["files"]["final.pt"]
            )
            ec4_run.run_parity_cell(s2_root, s2b_root, p_plan)
            pr1 = ec4_run.recount_parity_cell(s2_root, s2b_root, p_plan)
            pr2 = ec4_run.recount_parity_cell(s2_root, s2b_root, p_plan)
            self.assertEqual(json.dumps(pr1, sort_keys=True), json.dumps(pr2, sort_keys=True))
            self.assertEqual(pr1["wrong_table_ctrl"]["memory_mode"], "m8b")
            self.assertLess(pr1["m8b_cert"]["max_abs_err"], 1e-4)

    def test_project_cost_3phase_b4_and_selected_arms(self):
        # Finding 6 (#6126): B4 must measure 2400/3600/6000 phases separately, and
        # selected_arms_projection must sum actual selected arm costs (not substitute B0).
        sel = ("B0-B", "B0-A", ec4.GRU_CONTROL, "B6b-B", "B4-A")
        res = ec4_run.project_cost("cpu", steps=1, stage2_arms=sel)
        self.assertTrue(res["is_projection"])
        self.assertEqual(res["stage1"]["fits"], 64)
        self.assertIn("per_cell_4ckpt_hop1_occ_s", res["stage1"])
        self.assertIn("phase1_soft_2400_s", res["arms"]["B4-B"])
        self.assertIn("phase2_soft_3600_s", res["arms"]["B4-B"])
        self.assertIn("phase2_hard_6000_s", res["arms"]["B4-B"])
        sp = res["stage2_slot_factored"]["selected_arms_projection"]
        self.assertEqual(sp["selected_arms"], list(sel))
        expected_train = round(sum(res["arms"][a]["stage2_8_seeds_min"] for a in sel), 2)
        self.assertAlmostEqual(sp["projected_train_min"], expected_train, places=2)


if __name__ == "__main__":
    unittest.main()
