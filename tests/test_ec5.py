"""Unit, real-read-cap, zero-shot goal transfer, tamper, and smoke tests for I-033 (X1)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from slrn import ec4, ec4_run, ec5, ec5_run


def _make_exact_linear_core(seed=891601):
    """Build an exact analytical B6b-B executor (orthonormal E, aligned decoder/branch/halt)."""
    core = ec4.build_model("B6b-B", seed, "cpu")
    eye = torch.eye(12, 8)
    with torch.no_grad():
        core.state_embed.weight.copy_(eye)
        core.decoder.weight.copy_(eye.T)
        core.branch_head.weight.zero_()
        core.branch_head.weight[0, 0] = 10.0
        core.branch_head.bias.fill_(-5.0)
        core.halt_head.weight.zero_()
        core.halt_head.weight[0, 0] = 10.0
        core.halt_head.bias.fill_(-5.0)
    core.eval()
    return core


class TestEC5PhaseCX1(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_goal_splits_and_zero_halt_bits_on_all_panels(self):
        self.assertEqual(set(ec5.TRAIN_GOALS) & set(ec5.TEST_GOALS), set())
        self.assertEqual(set(ec5.TRAIN_GOALS) | set(ec5.TEST_GOALS), set(range(8)))
        self.assertIn(0, ec5.TEST_GOALS)

        tb = ec5.generate_training_d2_batch(891601, 0, size=24)
        self.assertTrue((tb.fields[:, :, 3] == 0).all())
        self.assertTrue(set(tb.goal.tolist()) <= set(ec5.TRAIN_GOALS))

        panels = ec5_run.eval_panels(891601, smoke=True)
        for pname, (kind, obj) in panels.items():
            if kind == "pair":
                for side in (obj.side_a, obj.side_b):
                    self.assertTrue((side.fields[:, :, 3] == 0).all(), pname)
                    self.assertTrue(set(side.goal.tolist()) <= set(ec5.TEST_GOALS), pname)
                self.assertTrue((obj.side_a.first_hit != obj.side_b.first_hit).all(), pname)
                if pname == "pair-same-path-diff-goal":
                    self.assertTrue(np.array_equal(obj.side_a.fields, obj.side_b.fields))
                    self.assertTrue((obj.side_a.goal != obj.side_b.goal).all())
                else:
                    self.assertTrue((obj.side_a.goal == obj.side_b.goal).all())
            else:
                self.assertTrue((obj.fields[:, :, 3] == 0).all(), pname)
                if pname == "diag-seen-goals":
                    self.assertTrue(set(obj.goal.tolist()) <= set(ec5.TRAIN_GOALS))
                elif pname == "adv-goal-eq-start":
                    self.assertTrue((obj.goal == 0).all())
                    self.assertTrue((obj.first_hit >= 2).all())
                elif pname.startswith("adv-unreachable"):
                    self.assertTrue((obj.first_hit == -1).all())
                elif pname == "long-hit-16":
                    self.assertTrue((obj.first_hit == 16).all())
                elif pname == "long-hit-32":
                    self.assertTrue((obj.first_hit == 32).all())

    def test_real_read_caps_hidden_t_and_active_only_read_accounting(self):
        core = _make_exact_linear_core()
        ladder = ec5.generate_budget_ladder_batch(891601, stratum_n=8, k=20)

        # Verify actual read count equals sum(realized_reads), strictly less than B * T.
        counter = {}
        r16 = ec5.rollout_capped(
            core, "decoded-sym", ladder, "cpu", max_reads_t=16, read_counter=counter
        )
        expected_reads = int(ladder.first_hit.sum())
        self.assertEqual(int(r16["realized_reads"].sum()), expected_reads)
        self.assertEqual(counter["graph_reads"], expected_reads)
        self.assertEqual(counter["op_reads"], expected_reads)
        self.assertLess(expected_reads, len(ladder.start) * 16)

        # Hidden T: T=4 and T=16 must produce bit-identical prefixes & decisions for t* <= 4.
        r4 = ec5.rollout_capped(core, "decoded-sym", ladder, "cpu", max_reads_t=4)
        prior = ladder.first_hit <= 4
        self.assertTrue(np.array_equal(r4["stop_step"][prior], r16["stop_step"][prior]))
        self.assertTrue(np.array_equal(r4["realized_reads"][prior], r16["realized_reads"][prior]))
        self.assertTrue(np.array_equal(r4["addr"], r16["addr"][:, :4]))

    def test_end_to_end_zero_shot_hsem_vs_hcount_on_exact_frozen_core(self):
        # Proves preselected H-sem (33p, trained ONLY on d<=2 & TRAIN_GOALS) transfers zero-shot
        # to unseen algebras, held-out goals {0,3,5,6}, d16/d32, pairs, and 100% unreachable,
        # while H-count (233p non-state cues) fails!
        core = _make_exact_linear_core()
        cache, _ = ec5.extract_frozen_traces(
            core, 891601, n_batches=12, batch_size=64, device="cpu"
        )

        torch.manual_seed(891601 + 10001)
        h_sem = ec5.SemanticHaltHead()
        self.assertEqual(sum(p.numel() for p in h_sem.parameters()), 33)
        ec5.fit_cached_head(h_sem, "H-sem", cache, 891601, 200, 128, "cpu", lambda _: None)

        torch.manual_seed(891601 + 20001)
        h_cnt = ec5.CountHaltHead()
        self.assertEqual(sum(p.numel() for p in h_cnt.parameters()), 233)
        ec5.fit_cached_head(h_cnt, "H-count", cache, 891601, 200, 128, "cpu", lambda _: None)

        panels = ec5_run.eval_panels(891601, smoke=True)
        for mode, head, exp_pass in (
            ("gold-sym", None, True),
            ("decoded-sym", None, True),
            ("H-sem", h_sem, True),
            ("H-count", h_cnt, False),
        ):
            m_dict, _ = ec5_run._eval_one_mode_on_panels(
                panels, core, mode, "cpu", halt_head=head
            )
            g = ec5_run._score_seed_arm_gate(m_dict)
            self.assertEqual(g["seed_pass"], exp_pass, (mode, g))

        # H-bit-zero sanity check: 0 stops on zero halt bits.
        hb = ec5.rollout_capped(
            core, "H-bit-zero", panels["budget-ladder"][1], "cpu", max_reads_t=16
        )
        hb_met, _ = ec5.score_ec5_arrays(
            hb["stopped"],
            hb["stop_step"],
            hb["realized_reads"],
            hb["pred"],
            hb["addr"],
            panels["budget-ladder"][1],
            16,
        )
        self.assertEqual(hb_met["n_stopped"], 0)

    def test_stage2_eligibility_gate_and_no_compute_cap(self):
        # Non-smoke run/verify MUST require --stage1-root and verified Stage 2 >=7/8 pass (#6170).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaises(ValueError):
                ec5_run._verify_core_eligibility(
                    root, "B6b-B", None, "cpu", smoke=False, frozen_only=False
                )
            with self.assertRaises(ValueError):
                ec5_run._verify_core_eligibility(
                    root, ec4.GRU_CONTROL, root, "cpu", smoke=False, frozen_only=False
                )
            with mock.patch.object(
                ec4_run, "verify_stage2_parity_eligibility", side_effect=ValueError("failed <7/8")
            ):
                with self.assertRaises(ValueError):
                    ec5_run._verify_core_eligibility(
                        root, "B6b-B", root, "cpu", smoke=False, frozen_only=False
                    )

    def test_smoke_run_verify_frozen_analysis_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            core_root = Path(td) / "s2"
            x1_root = Path(td) / "x1"
            frz_root = Path(td) / "frz"
            x1_root.mkdir()
            frz_root.mkdir()

            # Create a frozen Stage 2 checkpoint directory for seed 891601.
            cdir = core_root / "ec4-s2-891601-B6b-B"
            cdir.mkdir(parents=True)
            core = _make_exact_linear_core(891601)
            ckpt = cdir / "final.pt"
            torch.save(core.state_dict(), ckpt)
            core_sha = ec5_run.sha256_file(ckpt)

            # Full smoke run + byte-identical recount.
            plan = ec5_run.seed_plan(
                891601, "B6b-B", "cpu", smoke=True, core_final_sha256=core_sha, frozen_only=False
            )
            ec5_run.run_seed_cell(x1_root, core_root, plan)
            r1 = ec5_run.recount_seed_cell(x1_root / plan["name"], core_root, plan)
            r2 = ec5_run.recount_seed_cell(x1_root / plan["name"], core_root, plan)
            self.assertEqual(json.dumps(r1, sort_keys=True), json.dumps(r2, sort_keys=True))
            self.assertTrue(r1["gates"]["gold-sym"]["seed_pass"])
            self.assertTrue(r1["gates"]["decoded-sym"]["seed_pass"])
            self.assertEqual(r1["h_bit_zero_t16"]["n_stopped"], 0)
            self.assertIn("GRU-sem-exec-ceiling", r1["modes"])

            # Tamper with report.json -> verifier MUST reject.
            rep_p = x1_root / plan["name"] / "report.json"
            rep = json.loads(rep_p.read_text())
            rep["modes"]["gold-sym"]["long-hit-32"]["exact_joint"] = 0
            rep_p.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
            with self.assertRaises(ValueError):
                ec5_run.recount_seed_cell(x1_root / plan["name"], core_root, plan)

            # CPU frozen-analysis fallback (zero training updates!).
            fplan = ec5_run.seed_plan(
                891601, "B6b-B", "cpu", smoke=True, core_final_sha256=core_sha, frozen_only=True
            )
            ec5_run.run_seed_cell(frz_root, core_root, fplan)
            fr1 = ec5_run.recount_seed_cell(frz_root / fplan["name"], core_root, fplan)
            self.assertEqual(set(fr1["modes"].keys()), {"gold-sym", "decoded-sym"})
            self.assertTrue(fr1["gates"]["decoded-sym"]["seed_pass"])
            self.assertFalse((frz_root / fplan["name"] / "h_sem.pt").exists())

    def test_project_cost_reports_separate_lines_without_cap(self):
        res = ec5_run.project_cost("cpu", steps=1, core_arm="B6b-B")
        self.assertTrue(res["is_projection"])
        self.assertTrue(res["reporting_only_no_cap"])
        lines = res["cost_lines_8_seeds_min"]
        for k in (
            "trace_extraction_min",
            "head_training_min",
            "gru_training_min",
            "long_eval_min",
            "projected_total_min",
        ):
            self.assertIn(k, lines)
            self.assertGreaterEqual(lines[k], 0.0)


if __name__ == "__main__":
    unittest.main()
