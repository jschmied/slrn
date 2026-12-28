"""Unit, parity, tamper-rejection, and CPU smoke tests for E-C Phase B (I-032)."""

import json
import tempfile
import unittest
from pathlib import Path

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
        # Every arm derives from the exact same seeded 324p baseline (#6114).
        seed = 891501
        models = {arm: ec4.build_model(f"{arm}-B", seed, "cpu") for arm in ec4.BASE_ARMS}
        b0 = models["B0"]

        # Exact parameter counts.
        for arm, m in models.items():
            n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
            expected = 220 if arm == "B6b" else 324
            self.assertEqual(n_params, expected, arm)

        # Shared non-intervened heads must be bit-identical across ALL 8 arms.
        for arm, m in models.items():
            self.assertTrue(torch.equal(m.decoder.weight, b0.decoder.weight), arm)
            self.assertTrue(torch.equal(m.branch_head.weight, b0.branch_head.weight), arm)
            self.assertTrue(torch.equal(m.branch_head.bias, b0.branch_head.bias), arm)
            self.assertTrue(torch.equal(m.halt_head.weight, b0.halt_head.weight), arm)
            self.assertTrue(torch.equal(m.halt_head.bias, b0.halt_head.bias), arm)

        # E is bit-identical across B0, B0-start0, B6r, B6b, B1-start (no RNG shift for B6b!).
        for arm in ("B0-start0", "B6r", "B6b", "B1-start"):
            self.assertTrue(
                torch.equal(models[arm].state_embed.weight, b0.state_embed.weight), arm
            )
        # Q is bit-identical across B0, B0-start0, B6r, B1-start.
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

        # B1-Urand: orthonormal U, Q = U^T, b = 0, exact 8/8 round-trip at +1 margin.
        eye8 = torch.eye(8)
        e_u = b1_u.state_embed.weight
        self.assertLess((e_u.T @ e_u - eye8).abs().max().item(), 1e-5)
        self.assertTrue(torch.allclose(b1_u.query_proj.weight, e_u.T, atol=1e-6))
        self.assertEqual(b1_u.query_proj.bias.abs().max().item(), 0.0)
        p_u = ec4.probe_model(b1_u)
        self.assertEqual(p_u["round_trip_exact"], 8)
        self.assertAlmostEqual(p_u["min_top2_gap"], 1.0, places=5)

        # B1-both and B4: identical anchored U init, U[:, 0] == start, start->0 margin +1.0.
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

        # B1-start: exact baseline E, Q, b[1..7]; only b[0] shifted for +1.0 margin on start.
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

        # B0-start0: executed start forced to 0, unused learned slot matches B0's start slot.
        self.assertFalse(p0["executed_start_forced"])
        self.assertTrue(p0s["executed_start_forced"])
        self.assertEqual(p0s["executed_start_slot"], 0)
        self.assertIsNone(p0s["signed_slot0_margin"])
        self.assertEqual(p0s["unused_learned_start_slot"], p0["executed_start_slot"])
        self.assertAlmostEqual(
            p0s["unused_learned_slot0_margin"], p0["signed_slot0_margin"], places=6
        )

        # B6r: unforced learned start matches B0, tied recurrence gives 8/8 round-trips at init.
        self.assertFalse(p6r["executed_start_forced"])
        self.assertEqual(p6r["executed_start_slot"], p0["executed_start_slot"])
        self.assertEqual(p6r["round_trip_exact"], 8)

        # B6b: forced start 0, no query_proj so unused_learned_* and Q_svals are None.
        self.assertTrue(p6b["executed_start_forced"])
        self.assertEqual(p6b["executed_start_slot"], 0)
        self.assertIsNone(p6b["unused_learned_start_slot"])
        self.assertIsNone(p6b["Q_svals"])
        self.assertEqual(p6b["round_trip_exact"], 8)

    def test_eb_anneal_parity_and_schedule_truncation_bit_identity(self):
        # Exact float parity with slrn.eb.temperature('combo', i, 12000) (#6108).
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

        # Truncating run_steps with schedule_steps=12000 must be bit-identical to prefix (#6092).
        for arm in ("B0-B", "B4-B", "B6r-A"):
            m_short = ec4.build_model(arm, 891501, "cpu")
            m_long = ec4.build_model(arm, 891501, "cpu")
            rows_s, rows_l = [], []
            ec4.fit_model(m_short, arm, 891501, 4, 12000, 16, "cpu", rows_s.append)
            ec4.fit_model(m_long, arm, 891501, 6, 12000, 16, "cpu", rows_l.append)
            self.assertEqual(rows_s, rows_l[:4], arm)

        # Verify answer_ce stays None during pre-answer steps (< 2400) when schedule_steps=12000.
        m_pre = ec4.build_model("B0-B", 891501, "cpu")
        rows_pre = []
        ec4.fit_model(m_pre, "B0-B", 891501, 5, 12000, 16, "cpu", rows_pre.append)
        self.assertTrue(all(r["answer_ce"] is None for r in rows_pre))

    def test_soft_diagnostic_differs_from_hard_argmax_discard(self):
        # Soft mixture path must actually mix state rows rather than discarding mixtures (#6108).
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
        # Independent RNG keys [seed, 9801, idx] must differ from #6071 [seed, 9501, 12000..12031].
        f_s1 = ec4.generate_fresh_d12_batches(891501, ec4.STAGE1_FRESH_SALT, n_batches=2, size=16)
        f_s2 = ec4.generate_fresh_d12_batches(891501, ec4.STAGE2_FRESH_SALT, n_batches=2, size=16)
        old_6071 = [
            ec2.generate_training_batch(891501, 12000 + i, size=16, k=12, group_only=False)
            for i in range(2)
        ]
        d_s1 = ec4.digest_batch_list(f_s1)
        d_s2 = ec4.digest_batch_list(f_s2)
        d_old = ec4.digest_batch_list(old_6071)
        self.assertNotEqual(d_s1, d_old)
        self.assertNotEqual(d_s2, d_old)
        self.assertNotEqual(d_s1, d_s2)
        for b in f_s1:
            self.assertEqual(int((b.lengths_a == 1).sum()), 8)
            self.assertEqual(int((b.lengths_a == 2).sum()), 8)

    def test_exploratory_early_stop_and_ranking_rules(self):
        # Force an early stop on B0-B when start!=0 and branch_bce stays high; never on B4-B/B0-A.
        m = ec4.build_model("B0-B", 891502, "cpu")
        with torch.no_grad():
            m.query_proj.bias.fill_(0.0)
            m.query_proj.bias[1] = 20.0  # lock onto wrong slot 1
            m.branch_head.weight.zero_()
            m.branch_head.bias.zero_()  # branch_bce = ln 2 ≈ 0.693 >= 0.50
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

        # Stopped seed is always a nonqualifier even if fresh_d12 were perfect.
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

        # Test ranking tie-break and zero-qualifier halt rule (#6108).
        rows = []
        for arm in ec4.STAGE1_ARMS:
            for s in ec4.STAGE1_SEEDS:
                qual = arm in ("B6b-B", "B1-both-B", "B4-B")
                d2_j = 1500 if arm == "B1-both-B" else (1500 if arm == "B6b-B" else 1490)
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
        # B1-both-B beats B6b-B by simplicity order on exact tie; B4-B is 3rd (excluded by cap 2).
        self.assertEqual(ranked["tiers"]["B"]["advanced_non_b0"], ["B1-both-B", "B6b-B"])
        self.assertFalse(ranked["tiers"]["B"]["zero_qualifiers_halt"])
        # Zero qualifiers in tier A -> halt flag True, empty advanced list.
        self.assertEqual(ranked["tiers"]["A"]["advanced_non_b0"], [])
        self.assertTrue(ranked["tiers"]["A"]["zero_qualifiers_halt"])

    def test_stage1_smoke_verify_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "s1"
            root.mkdir()
            for arm in ("B0-B", "B6b-B", "B4-A"):
                plan = ec4_run.stage1_cell_plan(891501, arm, "cpu", smoke=True)
                ec4_run.run_stage1_cell(root, plan)
                r1 = ec4_run.recount_stage1_cell(root / plan["name"], plan)
                r2 = ec4_run.recount_stage1_cell(root / plan["name"], plan)
                self.assertEqual(json.dumps(r1, sort_keys=True), json.dumps(r2, sort_keys=True))
                if arm == "B4-A":
                    self.assertIsNotNone(r1["eval_soft_d12"])
                else:
                    self.assertIsNone(r1["eval_soft_d12"])

            # Tamper with report.json fresh_d12 count -> verifier MUST reject.
            p_b0 = ec4_run.stage1_cell_plan(891501, "B0-B", "cpu", smoke=True)
            rep_path = root / p_b0["name"] / "report.json"
            rep = json.loads(rep_path.read_text())
            rep["fresh_d12"]["d2"]["joint"] = -1
            rep_path.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                ec4_run.recount_stage1_cell(root / p_b0["name"], p_b0)

    def test_stage2_and_stage2b_m8b_parity_smoke_and_slot_factored_wt(self):
        with tempfile.TemporaryDirectory() as td:
            s2_root = Path(td) / "s2"
            s2b_root = Path(td) / "s2b"
            s2_root.mkdir()
            s2b_root.mkdir()

            # Test both linear B6b-B and GRU control in Stage 2 (slot-factored only!).
            for arm in ("B6b-B", ec4.GRU_CONTROL):
                plan = ec4_run.stage2_cell_plan(891601, arm, "cpu", smoke=True)
                ec4_run.run_stage2_cell(s2_root, plan)
                r1 = ec4_run.recount_stage2_cell(s2_root / plan["name"], plan)
                r2 = ec4_run.recount_stage2_cell(s2_root / plan["name"], plan)
                self.assertEqual(json.dumps(r1, sort_keys=True), json.dumps(r2, sort_keys=True))
                # Stage 2 wrong-table MUST be slot_factored and include both route sides (#6112).
                self.assertEqual(r1["wrong_table_ctrl"]["memory_mode"], "slot_factored")
                self.assertEqual(r1["wrong_table_ctrl"]["cf_route_two_side_n"], 16)
                if arm == ec4.GRU_CONTROL:
                    self.assertEqual(r1["final_probe"]["kind"], "gru")
                    self.assertIn("two_read_decoder_acc", r1["final_probe"])

            # Stage 2b M8b parity check on frozen B6b-B checkpoint.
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

    def test_project_cost_smoke_cpu(self):
        res = ec4_run.project_cost("cpu", steps=1)
        self.assertEqual(res["stage1"]["fits"], 64)
        self.assertEqual(res["stage1"]["total_updates_worst_case"], 192000)
        self.assertEqual(len(res["arms"]), len(ec4.ALL_STAGE2_CANDIDATES))
        self.assertGreater(res["stage1"]["projected_total_min"], 0.0)


if __name__ == "__main__":
    unittest.main()
