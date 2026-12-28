"""Unit, real-read-cap, zero-shot goal transfer, tamper, and smoke tests for I-033 (X1)."""

import copy
import json
import tempfile
import unittest
from collections import Counter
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

    def test_goal_splits_zero_halt_bits_and_crossed_goal_hit_coverage(self):
        # Finding 3 (#6184): verify exact balanced Cartesian crossing of (goal, hit_time)
        # on S8, S16, and diag-seen-goals, decoupled from algebra assignment.
        self.assertEqual(set(ec5.TRAIN_GOALS) & set(ec5.TEST_GOALS), set())
        self.assertEqual(set(ec5.TRAIN_GOALS) | set(ec5.TEST_GOALS), set(range(8)))
        self.assertIn(0, ec5.TEST_GOALS)

        ladder = ec5.generate_budget_ladder_batch(891601, stratum_n=64, k=20)
        self.assertTrue((ladder.fields[:, :, 3] == 0).all())
        for tag, lo, hi, exp_cnt in ((8, 5, 8, 4), (16, 9, 16, 2)):
            m = ladder.stratum == tag
            c = Counter(zip(ladder.goal[m].tolist(), ladder.first_hit[m].tolist(), strict=True))
            self.assertEqual(len(c), len(ec5.TEST_GOALS) * (hi - lo + 1))
            for g in ec5.TEST_GOALS:
                for t in range(lo, hi + 1):
                    self.assertEqual(c[(g, t)], exp_cnt, (tag, g, t))

        diag = ec5.generate_exact_hit_panel(
            891601, 9920, n=128, k=20, horizon=16, hit_lo=1, hit_hi=16, goal_pool=ec5.TRAIN_GOALS
        )
        cd = Counter(zip(diag.goal.tolist(), diag.first_hit.tolist(), strict=True))
        self.assertEqual(len(cd), len(ec5.TRAIN_GOALS) * 16)
        self.assertTrue(all(v == 2 for v in cd.values()))

    def test_real_read_caps_hidden_t_padding_and_full_row_truncation(self):
        # Finding 2 (#6182): validate post-stop -1 padding, timeout pred=-1, dtypes,
        # and full-row truncation identity in score_budget_ladder.
        core = _make_exact_linear_core()
        ladder = ec5.generate_budget_ladder_batch(891601, stratum_n=8, k=20)

        counter = {}
        r16 = ec5.rollout_capped(
            core, "decoded-sym", ladder, "cpu", max_reads_t=16, read_counter=counter
        )
        expected_reads = int(ladder.first_hit.sum())
        self.assertEqual(int(r16["realized_reads"].sum()), expected_reads)
        self.assertEqual(counter["graph_reads"], expected_reads)
        self.assertEqual(counter["op_reads"], expected_reads)

        # Filling a post-stop address with a real node MUST fail validation (#6182).
        bad_addr = r16["addr"].copy()
        idx_early = int(np.flatnonzero(r16["realized_reads"] < 16)[0])
        bad_addr[idx_early, r16["realized_reads"][idx_early] :] = 0
        with self.assertRaises(ValueError):
            ec5.score_ec5_arrays(
                r16["stopped"],
                r16["stop_step"],
                r16["realized_reads"],
                r16["pred"],
                bad_addr,
                ladder,
                16,
            )

        # Non--1 timeout pred MUST fail validation (#6182).
        r4 = ec5.rollout_capped(core, "decoded-sym", ladder, "cpu", max_reads_t=4)
        bad_pred = r4["pred"].copy()
        idx_to = int(np.flatnonzero(~r4["stopped"])[0])
        bad_pred[idx_to] = 0
        with self.assertRaises(ValueError):
            ec5.score_ec5_arrays(
                r4["stopped"],
                r4["stop_step"],
                r4["realized_reads"],
                bad_pred,
                r4["addr"],
                ladder,
                4,
            )

        # Full-row truncation check in score_budget_ladder catches a premature stop at T_low
        # that did not happen at T_high (even on rows with t* > T_low!).
        runs = {
            t: ec5.rollout_capped(core, "decoded-sym", ladder, "cpu", max_reads_t=t)
            for t in ec5.BUDGET_CAPS
        }
        self.assertTrue(ec5.score_budget_ladder(runs, ladder)["ladder_pass"])
        bad_runs = {t: {k: v.copy() for k, v in d.items()} for t, d in runs.items()}
        # Flip row with t* == 8 to stop at step 4 ONLY in T=4 run -> breaks truncation identity.
        idx_s8 = int(np.flatnonzero(ladder.first_hit == 8)[0])
        bad_runs[4]["stopped"][idx_s8] = True
        bad_runs[4]["stop_step"][idx_s8] = 4
        bad_runs[4]["pred"][idx_s8] = 0
        res_bad = ec5.score_budget_ladder(bad_runs, ladder)
        self.assertFalse(res_bad["transitions"]["T4_to_T8"]["retention_exact"])
        self.assertFalse(res_bad["ladder_pass"])

    def test_end_to_end_zero_shot_hsem_vs_hcount_and_8x8_probe(self):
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

        # Finding 4 (#6184): 8x8 frozen similarity and H-sem decision probe.
        probe = ec5.probe_frozen_similarity_and_hsem(core, h_sem)
        self.assertAlmostEqual(probe["min_match_sim"], 1.0, places=5)
        self.assertAlmostEqual(probe["max_nonmatch_sim"], 0.0, places=5)
        self.assertTrue(probe["h_sem"]["exact_8x8"])
        self.assertGreater(probe["h_sem"]["logit_margin"], 0.0)

        panels = ec5_run.eval_panels(891601, smoke=True)
        for mode, head, exp_pass in (
            ("gold-sym", None, True),
            ("decoded-sym", None, True),
            ("H-sem", h_sem, True),
            ("H-count", h_cnt, False),
            ("H-count-zero-goal", h_cnt, False),
        ):
            m_dict, _ = ec5_run._eval_one_mode_on_panels(
                panels, core, mode, "cpu", halt_head=head
            )
            g = ec5_run._score_seed_arm_gate(m_dict)
            self.assertEqual(g["seed_pass"], exp_pass, (mode, g))

        hb_met, _ = ec5_run._eval_hbit_zero_reachable(panels, core, "cpu")
        self.assertEqual(set(hb_met.keys()), set(ec5_run.REACHABLE_GATE_PANELS))
        self.assertTrue(all(hb_met[p]["n_stopped"] == 0 for p in ec5_run.REACHABLE_GATE_PANELS))

    def test_negative_control_gate_validity_and_claim_separation(self):
        # Finding 1 (#6182): test all three control-gate failures and raw vs valid claim split.
        core = _make_exact_linear_core()
        panels = ec5_run.eval_panels(891601, smoke=False)
        gold_m, _ = ec5_run._eval_one_mode_on_panels(panels, core, "gold-sym", "cpu")
        self.assertTrue(ec5_run.gold_sym_perfect_seed(gold_m))
        hb_ok, _ = ec5_run._eval_hbit_zero_reachable(panels, core, "cpu")

        base_gate_pass = {
            "budget_ladder_ok": True,
            "pair_same_path_ok": True,
            "pair_same_goal_ok": True,
            "long_hit_16_ok": True,
            "long_hit_32_ok": True,
            "adv_goal_eq_start_ok": True,
            "adv_midword_hit_ok": True,
            "adv_unreachable_ok": True,
            "seed_pass": True,
        }
        base_gate_fail = {k: False for k in base_gate_pass}

        def _make_8_rows():
            rows = []
            for s in ec5.SEEDS:
                gates = {m: dict(base_gate_pass) for m in ec5_run.EVAL_MODES_FULL}
                gates["H-count"] = dict(base_gate_fail)
                gates["H-count-zero-goal"] = dict(base_gate_fail)
                rows.append(
                    {
                        "seed": s,
                        "modes": {"gold-sym": copy.deepcopy(gold_m)},
                        "h_bit_zero_reachable": copy.deepcopy(hb_ok),
                        "gates": gates,
                    }
                )
            return rows

        # Baseline valid run -> run_valid=True and H-sem phase_c_valid_pass=True.
        ok_dec = ec5_run.aggregate_decision(_make_8_rows(), frozen_only=False)
        self.assertTrue(ok_dec["run_valid"])
        self.assertTrue(ok_dec["arms"]["H-sem"]["threshold_pass"])
        self.assertTrue(ok_dec["arms"]["H-sem"]["phase_c_valid_pass"])

        # Negative A: 127/128 gold-sym on long-hit-32 -> run_valid=False!
        rows_g = _make_8_rows()
        rows_g[0]["modes"]["gold-sym"]["long-hit-32"]["exact_joint"] = 127
        rows_g[0]["modes"]["gold-sym"]["long-hit-32"]["missed"] = 1
        dec_g = ec5_run.aggregate_decision(rows_g, frozen_only=False)
        self.assertFalse(dec_g["controls"]["gold_sym_perfect_all_trials"])
        self.assertFalse(dec_g["run_valid"])
        self.assertTrue(dec_g["arms"]["H-sem"]["threshold_pass"])
        self.assertFalse(dec_g["arms"]["H-sem"]["phase_c_valid_pass"])

        # Negative B: H-count passes BOTH named controls while failing long-hit-32 -> invalid!
        rows_hc = _make_8_rows()
        for r in rows_hc:
            r["gates"]["H-count"]["pair_same_path_ok"] = True
            r["gates"]["H-count"]["adv_unreachable_ok"] = True
            r["gates"]["H-count"]["seed_pass"] = False
        dec_hc = ec5_run.aggregate_decision(rows_hc, frozen_only=False)
        self.assertFalse(dec_hc["controls"]["h_count_fails_named_controls"])
        self.assertFalse(dec_hc["run_valid"])
        self.assertFalse(dec_hc["arms"]["H-sem"]["phase_c_valid_pass"])

        # Negative C: nonzero H-bit-zero stop on adv-midword-hit -> run_valid=False!
        rows_hb = _make_8_rows()
        rows_hb[0]["h_bit_zero_reachable"]["adv-midword-hit"]["n_stopped"] = 1
        dec_hb = ec5_run.aggregate_decision(rows_hb, frozen_only=False)
        self.assertFalse(dec_hb["controls"]["h_bit_zero_all_reachable_zero_stops"])
        self.assertFalse(dec_hb["run_valid"])
        self.assertTrue(dec_hb["arms"]["H-sem"]["threshold_pass"])
        self.assertFalse(dec_hb["arms"]["H-sem"]["phase_c_valid_pass"])

    def test_stage2_eligibility_gate_and_smoke_recount_gru_digest_check(self):
        # Finding 5 (#6184): verify gru_stream_digest="bogus" is REJECTED by recount!
        with tempfile.TemporaryDirectory() as td:
            core_root = Path(td) / "s2"
            x1_root = Path(td) / "x1"
            frz_root = Path(td) / "frz"
            x1_root.mkdir()
            frz_root.mkdir()

            with self.assertRaises(ValueError):
                ec5_run._verify_core_eligibility(
                    core_root, "B6b-B", None, "cpu", smoke=False, frozen_only=False
                )
            with mock.patch.object(
                ec4_run, "verify_stage2_parity_eligibility", side_effect=ValueError("failed <7/8")
            ):
                with self.assertRaises(ValueError):
                    ec5_run._verify_core_eligibility(
                        core_root, "B6b-B", core_root, "cpu", smoke=False, frozen_only=False
                    )

            cdir = core_root / "ec4-s2-891601-B6b-B"
            cdir.mkdir(parents=True)
            core = _make_exact_linear_core(891601)
            ckpt = cdir / "final.pt"
            torch.save(core.state_dict(), ckpt)
            core_sha = ec5_run.sha256_file(ckpt)

            plan = ec5_run.seed_plan(
                891601, "B6b-B", "cpu", smoke=True, core_final_sha256=core_sha, frozen_only=False
            )
            ec5_run.run_seed_cell(x1_root, core_root, plan)
            r1 = ec5_run.recount_seed_cell(x1_root / plan["name"], core_root, plan)
            r2 = ec5_run.recount_seed_cell(x1_root / plan["name"], core_root, plan)
            self.assertEqual(json.dumps(r1, sort_keys=True), json.dumps(r2, sort_keys=True))
            self.assertTrue(r1["gold_sym_perfect"])
            self.assertTrue(r1["h_bit_zero_all_reachable_zero_stops"])
            self.assertIn("H-count-zero-goal", r1["modes"])

            # Mutated / non-finite / bad-shape 8x8 probes MUST be rejected (#6190 #1).
            rep_p = x1_root / plan["name"] / "report.json"
            clean_rep_txt = rep_p.read_text()

            def _assert_mutated_rejected(mut_fn, target_p=rep_p, target_root=x1_root, p_obj=plan):
                base_txt = target_p.read_text()
                try:
                    data = json.loads(base_txt)
                    mut_fn(data)
                    target_p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
                    with self.assertRaises(ValueError):
                        ec5_run.recount_seed_cell(target_root / p_obj["name"], core_root, p_obj)
                finally:
                    target_p.write_text(base_txt)

            # Mutated similarity_8x8[2][3] = 0.99
            _assert_mutated_rejected(
                lambda d: d["sim_probe_8x8"]["similarity_8x8"][2].__setitem__(3, 0.99)
            )
            # Bad shape similarity_8x8
            _assert_mutated_rejected(
                lambda d: d["sim_probe_8x8"].__setitem__(
                    "similarity_8x8", d["sim_probe_8x8"]["similarity_8x8"][:7]
                )
            )
            # Mutated h_sem.logits_8x8[2][3] = 123.0
            _assert_mutated_rejected(
                lambda d: d["sim_probe_8x8"]["h_sem"]["logits_8x8"][2].__setitem__(3, 123.0)
            )
            # Bad shape h_sem.logits_8x8 row
            _assert_mutated_rejected(
                lambda d: d["sim_probe_8x8"]["h_sem"]["logits_8x8"][0].pop()
            )
            # Direct non-finite NaN/Inf matrix checks
            re_probe = ec5.probe_frozen_similarity_and_hsem(core, None)
            bad_nan = json.loads(json.dumps(re_probe))
            bad_nan["similarity_8x8"][2][3] = float("nan")
            with self.assertRaises(ValueError):
                ec5_run._assert_sim_probe_close(re_probe, bad_nan, "nan-test")
            bad_inf = json.loads(json.dumps(r1["sim_probe_8x8"]))
            bad_inf["h_sem"]["logits_8x8"][2][3] = float("inf")
            with self.assertRaises(ValueError):
                ec5_run._assert_sim_probe_close(r1["sim_probe_8x8"], bad_inf, "inf-test")

            # Bogus gru_stream_digest MUST be rejected (#6184 #5).
            _assert_mutated_rejected(lambda d: d.__setitem__("gru_stream_digest", "bogus"))
            self.assertEqual(rep_p.read_text(), clean_rep_txt)

            fplan = ec5_run.seed_plan(
                891601, "B6b-B", "cpu", smoke=True, core_final_sha256=core_sha, frozen_only=True
            )
            ec5_run.run_seed_cell(frz_root, core_root, fplan)
            fr1 = ec5_run.recount_seed_cell(frz_root / fplan["name"], core_root, fplan)
            self.assertEqual(set(fr1["modes"].keys()), {"gold-sym", "decoded-sym"})
            self.assertTrue(fr1["gold_sym_perfect"])
            self.assertIsNone(fr1["sim_probe_8x8"]["h_sem"])
            # Frozen-only mutated similarity_8x8 MUST also be rejected (#6190 #1).
            frep_p = frz_root / fplan["name"] / "report.json"
            _assert_mutated_rejected(
                lambda d: d["sim_probe_8x8"]["similarity_8x8"][2].__setitem__(3, 0.99),
                target_p=frep_p,
                target_root=frz_root,
                p_obj=fplan,
            )

    def test_project_cost_reports_separate_lines_incl_verify_without_cap(self):
        res = ec5_run.project_cost("cpu", steps=1, core_arm="B6b-B")
        self.assertTrue(res["is_projection"])
        self.assertTrue(res["reporting_only_no_cap"])
        lines = res["cost_lines_8_seeds_min"]
        for k in (
            "trace_extraction_min",
            "head_training_min",
            "gru_training_min",
            "long_eval_min",
            "run_internal_recount_min",
            "standalone_verify_recount_min",
            "projected_run_total_min",
            "projected_run_plus_verify_min",
        ):
            self.assertIn(k, lines)
            self.assertGreaterEqual(lines[k], 0.0)
        self.assertEqual(lines["run_internal_recount_min"], lines["standalone_verify_recount_min"])
        self.assertGreater(lines["run_internal_recount_min"], 0.0)
        self.assertGreater(
            lines["projected_run_plus_verify_min"], lines["projected_run_total_min"]
        )
        self.assertEqual(res["per_seed_s"]["recount_io_score_allowance_s"], 0.5)
        self.assertIn("excluded_overhead", res["projection_notes"])
        self.assertIn("recount_io_score_allowance_s", res["projection_notes"])


if __name__ == "__main__":
    unittest.main()
