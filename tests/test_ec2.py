"""Tests for E-C Phase 1 Stage 2 (I-030): isotopes, bridge, controls, analytic ceiling, verify."""

import ast
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from slrn import ec1, ec2, ec2_run


def _analytic_cayley_core():
    """Exact 324-param ProgrammableCayleyCore proving 100% expressiveness on all Stage 2 panels."""
    model = ec2.ProgrammableCayleyCore()
    # Map 8 states onto orthonormal basis vectors e_0..e_7 in R^12 (unit norm!)
    # Careful: h_0 = [1,0,1,0]*3 / sqrt(6) has h_0[0]=h_0[2]=h_0[4]=h_0[6]=h_0[8]=h_0[10]=1/sqrt(6).
    # Embed state s into e_s on dims 0..7? No: h_0 has equal weight on coords 0,2,4,6!
    # Put state s onto e_s on dims 0..7 AND set query_proj so query_proj(h_0) picks 0 while
    # query_proj(e_s) picks s! Even cleaner: use dims 4..11 for states 0..7? No, h_0 has 1/sqrt(6)
    # on even coords 0,2,4,6,8,10 and 0 on odd coords 1,3,5,7,9,11!
    # Look at W_e (12x8): place state 0 at h_0 itself (unit norm, supported on even coords),
    # and states 1..7 on orthonormal vectors orthogonal to h_0!
    # Build orthonormal basis Q (12x8) with column 0 = h_0!
    with torch.no_grad():
        eye12 = torch.eye(12)
        cols = [model.start.clone()]
        for j in range(12):
            v = eye12[j].clone()
            for u in cols:
                v = v - (v @ u) * u
            nrm = v.norm()
            if nrm > 1e-3:
                cols.append(v / nrm)
            if len(cols) == 8:
                break
        q_basis = torch.stack(cols, dim=1)  # (12, 8), Q^T Q = I_8, Q[:, 0] == h_0!
        model.state_embed.weight.copy_(q_basis)
        model.query_proj.weight.copy_(10.0 * q_basis.T)
        model.query_proj.bias.zero_()
        model.decoder.weight.copy_(q_basis.T)
        model.branch_head.weight.zero_()
        model.branch_head.weight[0, 0] = 20.0
        model.branch_head.bias.fill_(-10.0)
        model.halt_head.weight.zero_()
        model.halt_head.weight[0, 0] = 20.0
        model.halt_head.bias.fill_(-10.0)
    return model.eval()


class TestEC2(unittest.TestCase):
    def test_order8_groups_and_albert_isotope_rejection(self):
        groups = ec2.order8_groups()
        self.assertEqual(set(groups.keys()), {"D4", "Z8", "Z2_3", "Q8", "Z4xZ2"})
        for name, t in groups.items():
            self.assertTrue(ec2.is_latin(t), name)
            self.assertEqual(ec2.associator_count(t), 0, name)
            self.assertTrue(ec2.is_group_isotope(t), name)
        # Explicit #6000 counterexample: swap rows 1 and 2 of Z4xZ2 (breaks 208 associativity
        # triples directly, yet must still be rejected as a group isotope!)
        z42_swap = groups["Z4xZ2"].copy()
        z42_swap[[1, 2]] = z42_swap[[2, 1]]
        self.assertEqual(ec2.associator_count(z42_swap), 208)
        self.assertTrue(ec2.is_group_isotope(z42_swap))
        # Also reject row-shuffled Q8 and random (8!)^3 isotopies of Q8 and Z4xZ2
        rng = np.random.default_rng(77)
        for name in ("Q8", "Z4xZ2"):
            t = groups[name]
            t_row = t[rng.permutation(8), :]
            self.assertTrue(ec2.is_group_isotope(t_row))
            rp, cp, sp = rng.permutation(8), rng.permutation(8), rng.permutation(8)
            t_iso = sp[t[rp[:, None], cp[None, :]]]
            self.assertTrue(ec2.is_group_isotope(t_iso))

    def test_nonassoc_loop_bank_disjoint_isotopy_classes(self):
        splits = ec2.nonassoc_loop_splits()
        self.assertEqual(splits["counts"], {"train": 130, "val": 58, "test": 52})
        tr_s, va_s, te_s = splits["train_sigs"], splits["val_sigs"], splits["test_sigs"]
        self.assertTrue(tr_s.isdisjoint(va_s))
        self.assertTrue(tr_s.isdisjoint(te_s))
        self.assertTrue(va_s.isdisjoint(te_s))
        rng = np.random.default_rng(88)
        for split_name in ("train", "val", "test"):
            for loop in splits[split_name][:5]:
                self.assertFalse(ec2.is_group_isotope(loop))
                sig = ec2.isotopy_signature(loop)
                self.assertGreater(sig[0], 0)
                rp, cp, sp = rng.permutation(8), rng.permutation(8), rng.permutation(8)
                iso = sp[loop[rp[:, None], cp[None, :]]]
                self.assertEqual(ec2.isotopy_signature(iso), sig)

    def test_training_reserves_i028_d4_test_tables(self):
        d4_test_set = ec1.table_splits()["test_set"]
        d4 = ec2.order8_groups()["D4"]
        for go in (False, True):
            b = ec2.generate_training_batch(891501, 0, size=64, k=12, group_only=go)
            self.assertTrue((b.node_ids < 512).all())
            self.assertTrue((b.op_ids < 512).all())
            for tab in b.table_a:
                # If tab is a D4 row-permutation, col 0 equals sigma; must not be in I-028 test!
                sigma = tuple(int(x) for x in tab[:, 0])
                if np.array_equal(tab, d4[list(sigma)]):
                    self.assertNotIn(sigma, d4_test_set)

    def test_separated_transition_and_branch_invariants(self):
        b_map = ec2.BALANCED_NONHOM_BRANCH
        q8, z42 = ec2.order8_groups()["Q8"], ec2.order8_groups()["Z4xZ2"]
        # Confirm b_map is balanced and non-homomorphic on BOTH Q8 and Z4xZ2
        self.assertEqual(int(b_map.sum()), 4)
        self.assertFalse(
            all(b_map[q8[a, b]] == (b_map[a] ^ b_map[b]) for a in range(8) for b in range(8))
        )
        self.assertFalse(
            all(b_map[z42[a, b]] == (b_map[a] ^ b_map[b]) for a in range(8) for b in range(8))
        )

        # cf-algebra-answer (d=2): shared route, same branch_map, 100% ans_B != ans_A
        cfa = ec2.generate_cf_algebra_answer([891501, 1], 24, 16)
        np.testing.assert_array_equal(cfa.route_a, cfa.route_b)
        np.testing.assert_array_equal(cfa.branch_a, cfa.branch_b)
        self.assertTrue((cfa.answer_a != cfa.answer_b).all())
        self.assertEqual(ec2.indexed_check(cfa)["pair_joint"], 24)
        self.assertEqual(ec2.evaluate_obs_indexed(cfa)["pair_joint"], 24)

        # cf-algebra-route (d=3, 5, 8): identical hop 0->1, delayed divergence at hop 1->2
        for d in (3, 5, 8):
            cfr = ec2.generate_cf_algebra_route([891501, 2, d], 24, 16, d)
            np.testing.assert_array_equal(cfr.branch_a, cfr.branch_b)
            np.testing.assert_array_equal(cfr.route_a[:, :2], cfr.route_b[:, :2])
            self.assertTrue((cfr.route_a[:, 2] != cfr.route_b[:, 2]).all())
            self.assertTrue((cfr.answer_a != cfr.answer_b).all())
            self.assertEqual(ec2.indexed_check(cfr)["pair_joint"], 24)
            self.assertEqual(ec2.evaluate_obs_indexed(cfr)["pair_joint"], 24)

        # cf-branch-only (d=2, 5, 8): identical Q8 transitions, swapped branch_map
        for d in (2, 5, 8):
            cfb = ec2.generate_cf_branch_only([891501, 3, d], 24, 16, d)
            np.testing.assert_array_equal(cfb.table_a, cfb.table_b)
            self.assertTrue((cfb.branch_a != cfb.branch_b).all())
            self.assertTrue((cfb.route_a[:, 1] != cfb.route_b[:, 1]).all())
            self.assertTrue((cfb.answer_a != cfb.answer_b).all())
            self.assertEqual(ec2.evaluate_obs_indexed(cfb)["pair_joint"], 24)

    def test_param_counts_and_accounting(self):
        core = ec2.ProgrammableCayleyCore()
        gru = ec2.GRUCayleyCore()
        acc_c = ec2.accounting_summary(core, 16)
        acc_g = ec2.accounting_summary(gru, 16)
        self.assertEqual(acc_c["trainable_params"], 324)
        self.assertEqual(acc_g["trainable_params"], 1020)
        self.assertEqual(acc_c["graph_m8b_matrix_bytes"], 20928)
        self.assertEqual(acc_c["graph_m8b_retained_keys_bytes"], 3072)
        self.assertEqual(acc_c["graph_m8b_total_live_bytes"], 24000)
        self.assertEqual(acc_c["op_m8b_bytes"], 3456)
        self.assertEqual(acc_c["op_slot_factored_bytes"], 2688)
        self.assertEqual(acc_c["op_slot_dense_bytes"], 26880)
        self.assertEqual(acc_c["op_obs_indexed_bytes"], 456)

    def test_wrong_table_asymmetric_boundary(self):
        # Asymmetric A=8/8, B=0/8 -> two-side mean is 8/16 = 50% (NOT strictly < 50% -> False)
        self.assertFalse(ec2_run.wrong_table_sanity(0, 8, 8, 0, 8))
        self.assertFalse(ec2_run.wrong_table_sanity(0, 8, 0, 8, 8))
        # A=7/8, B=0/8 -> 7/16 < 50% -> True
        self.assertTrue(ec2_run.wrong_table_sanity(0, 8, 7, 0, 8))
        # Q8 boundary: 4/8 = 50% -> False; 3/8 -> True
        self.assertFalse(ec2_run.wrong_table_sanity(4, 8, 0, 0, 8))
        self.assertTrue(ec2_run.wrong_table_sanity(3, 8, 0, 0, 8))

    def test_factored_vs_dense_slot_exact_agreement(self):
        b = ec2.generate_unseen_algebra("Q8", [891501, 10], 16, 16, 4)
        ok, ov = ec2.build_op_payload(b, b.table_a, b.branch_a, "cpu")
        sf, _, _ = ec2.store_op_cartridge(ok, ov, "slot-factored")
        sd, _, _ = ec2.store_op_cartridge(ok, ov, "slot-dense")
        torch.manual_seed(123)
        # Signed soft state queries + arbitrary op queries
        s_q = torch.randn(16, 8)
        op_q = torch.randn(16, 12)
        vf = ec2.read_op_cartridge(sf, s_q, op_q, training=False)
        vd = ec2.read_op_cartridge(sd, s_q, op_q, training=False)
        torch.testing.assert_close(vf, vd, atol=0.0, rtol=0.0)

    def test_m8b_certification_and_invalid_rejection(self):
        b = ec2.generate_unseen_algebra("Q8", [891501, 11], 8, 16, 4)
        ok, ov = ec2.build_op_payload(b, b.table_a, b.branch_a, "cpu")
        bank, build_s, cert_s = ec2.store_op_cartridge(ok, ov, "m8b")
        self.assertLess(bank[3]["max_abs_err"], 1e-4)
        self.assertGreater(bank[3]["max_cond"], 0.0)
        self.assertIs(bank[3]["all_active"], True)
        self.assertIs(bank[3]["ids_exact"], True)
        self.assertGreaterEqual(build_s, 0.0)
        self.assertGreaterEqual(cert_s, 0.0)
        # Collinear / duplicate op keys must fail certification!
        bad_ok = ok.clone()
        bad_ok[:, 1] = bad_ok[:, 0]
        with self.assertRaises(ValueError):
            ec2.store_op_cartridge(bad_ok, ov, "m8b")

    def test_analytic_programmable_cayley_core_100_percent_all_panels(self):
        model = _analytic_cayley_core()
        panels = (
            ec2.generate_d4_bridge("heldout", [891501, 20], 20, 16, 8),
            ec2.generate_d4_bridge("cf-answer", [891501, 21], 20, 16, 8),
            ec2.generate_d4_bridge("cf-route", [891501, 22], 20, 16, 8),
            ec2.generate_unseen_algebra("Q8", [891501, 23], 20, 16, 8),
            ec2.generate_unseen_algebra("Z4xZ2", [891501, 24], 20, 16, 8),
            ec2.generate_unseen_algebra("latin", [891501, 25], 20, 16, 8),
            ec2.generate_cf_algebra_answer([891501, 26], 20, 16),
            ec2.generate_cf_algebra_route([891501, 27], 20, 16, 8),
            ec2.generate_cf_branch_only([891501, 28], 20, 16, 8),
        )
        for batch in panels:
            for _, gm, om in ec2_run.STORES:
                res, _ = ec2.evaluate_panel(model, batch, gm, om, "cpu")
                self.assertEqual(res["a"]["joint"], 20)
                if batch.table_b is not None:
                    self.assertEqual(res["b"]["joint"], 20)
                    self.assertEqual(res["pair_joint"], 20)
        # Matched-branch wrong-table control must collapse < 50%
        q8_b = ec2.generate_unseen_algebra("Q8", [891501, 29], 24, 16, 8)
        wt_res, _ = ec2.evaluate_panel(model, q8_b, "m8b", "m8b", "cpu", wrong_table_seed=42)
        self.assertLess(wt_res["a"]["joint"], 12)

    def test_recompute_metrics_domain_and_dtype_validation(self):
        b = ec2.generate_unseen_algebra("Q8", [891501, 15], 4, 16, 4)
        k_graph = 16
        cap_val = ec2.cap(k_graph)
        # Valid edge cases: pred=-1 (tie), addr=-1 (tie), and legal halt at step==cap (miss=0)
        dec = np.zeros((4, 6), dtype=np.int64)
        addr = b.route_a.astype(np.int8).copy()
        dec[:, 0] = b.answer_a
        dec[:, 1] = b.lengths_a
        dec[:, 2] = 0
        dec[:, 3] = 1
        dec[:, 4] = 1
        dec[:, 5] = 1
        # Row 0: tie pred=-1, wrong answer
        dec[0, 0] = -1
        dec[0, 5] = 0
        # Row 1: tie addr=-1 at step 0, route wrong
        addr[1, 0] = -1
        dec[1, 3] = 0
        dec[1, 5] = 0
        # Row 2: legal genuine halt at cap (miss=0, step=cap)
        dec[2, 1] = cap_val
        dec[2, 2] = 0
        dec[2, 4] = 0
        dec[2, 5] = 0
        # Row 3: cap miss (miss=1, step=cap)
        dec[3, 1] = cap_val
        dec[3, 2] = 1
        dec[3, 4] = 0
        dec[3, 5] = 0
        met, _ = ec2.recompute_metrics_from_decisions(
            dec, addr, b.route_a, b.lengths_a, b.answer_a, k_graph
        )
        self.assertEqual(met["cap_miss"], 1)

        # Reject invalid values, wrong dtypes, and wrong shapes
        bad_cases = []
        d = dec.copy()
        d[0, 0] = 99  # pred=99 on an already-wrong row
        bad_cases.append((d, addr))
        d = dec.copy()
        d[0, 0] = -2
        bad_cases.append((d, addr))
        d = dec.copy()
        d[0, 1] = 0
        bad_cases.append((d, addr))
        d = dec.copy()
        d[0, 1] = cap_val + 1
        bad_cases.append((d, addr))
        d = dec.copy()
        d[0, 2] = 2
        bad_cases.append((d, addr))
        d = dec.copy()
        d[0, 2] = 1  # miss=1 while step < cap
        bad_cases.append((d, addr))
        a = addr.copy()
        a[0, 0] = -2
        bad_cases.append((dec, a))
        a = addr.copy()
        a[0, 0] = k_graph
        bad_cases.append((dec, a))
        bad_cases.append((dec.astype(np.float64), addr))
        bad_cases.append((dec, addr.astype(np.float32)))
        bad_cases.append((dec[:, :5], addr))
        bad_cases.append((dec, addr[:, : cap_val - 1]))
        for bad_d, bad_a in bad_cases:
            with self.assertRaises(ValueError):
                ec2.recompute_metrics_from_decisions(
                    bad_d, bad_a, b.route_a, b.lengths_a, b.answer_a, k_graph
                )

    def test_smoke_resume_guard_and_verify_match(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            partial = root / "ec2-O8-891501-cayley-A"
            partial.mkdir()
            (partial / "init.pt").write_bytes(b"cut")
            with self.assertRaises(FileExistsError) as ctx:
                ec2_run.check_resume_cell(partial)
            self.assertIn("ec2-O8-891501-cayley-A", str(ctx.exception))
            partial.joinpath("init.pt").unlink()
            partial.rmdir()

            for arm in ec2.ARMS:
                plan = ec2_run.cell_plan(891501, arm, "cpu", smoke=True)
                ec2_run.run_cell(root, plan)
                r1 = ec2_run.recount_cell(root / plan["name"], plan)
                r2 = ec2_run.recount_cell(root / plan["name"], plan)
                self.assertEqual(r1, r2)

            def run_cli(argv):
                orig_argv = list(sys.argv)
                try:
                    sys.argv = argv
                    ec2_run.main()
                finally:
                    sys.argv = orig_argv

            # Corruption tests: verify and full --resume must reject every tamper mode.
            base_plan = ec2_run.cell_plan(891501, "cayley-B", "cpu", smoke=True)
            arm_a_plan = ec2_run.cell_plan(891501, "cayley-A", "cpu", smoke=True)
            base_cell = root / base_plan["name"]
            rep_base = json.loads((base_cell / "report.json").read_text())
            p0 = "cf-algebra-route-k16-d3"

            # (a) Cross-arm mix-up: cayley-B files placed under cayley-A with A's valid plan.json.
            mix_root = root / "mixup_root"
            mix_root.mkdir()
            mix_cell = mix_root / arm_a_plan["name"]
            shutil.copytree(base_cell, mix_cell)
            (mix_cell / "plan.json").write_text(
                json.dumps(arm_a_plan, indent=2, sort_keys=True) + "\n"
            )
            with self.assertRaises(ValueError):
                run_cli(
                    [
                        "ec2_run",
                        "verify",
                        str(mix_root),
                        "--device",
                        "cpu",
                        "--smoke",
                        "--index",
                        "1",
                    ]
                )
            with self.assertRaises((ValueError, SystemExit)):
                run_cli(
                    [
                        "ec2_run",
                        "full",
                        str(mix_root),
                        "--device",
                        "cpu",
                        "--smoke",
                        "--index",
                        "1",
                        "--resume",
                    ]
                )

            # (b) Raw NPZ mutation (pred=99 on an already-wrong row) WITH re-signed NPZ hash.
            c1 = root / "corrupt_pred99_root"
            c1.mkdir()
            c1_cell = c1 / base_plan["name"]
            shutil.copytree(base_cell, c1_cell)
            with np.load(c1_cell / f"{p0}.npz") as z:
                d = {k: z[k].copy() for k in z.files}
            wrong_rows = np.flatnonzero(d["m8b_dec_a"][:, 0] != d["answer_a"])
            target_row = int(wrong_rows[0]) if len(wrong_rows) else 0
            d["m8b_dec_a"][target_row, 0] = 99
            np.savez_compressed(c1_cell / f"{p0}.npz", **d)
            # First without re-signing -> hash mismatch
            with self.assertRaises(ValueError):
                ec2_run.recount_cell(c1_cell, base_plan)
            # Now re-sign NPZ hash -> pred domain check must STILL reject in BOTH CLIs!
            rep1 = json.loads((c1_cell / "report.json").read_text())
            rep1["files"][f"{p0}.npz"] = ec2_run.sha256_file(c1_cell / f"{p0}.npz")
            (c1_cell / "report.json").write_text(json.dumps(rep1))
            with self.assertRaises(ValueError):
                run_cli(
                    ["ec2_run", "verify", str(c1), "--device", "cpu", "--smoke", "--index", "0"]
                )
            with self.assertRaises(ValueError):
                run_cli(
                    [
                        "ec2_run",
                        "full",
                        str(c1),
                        "--device",
                        "cpu",
                        "--smoke",
                        "--index",
                        "0",
                        "--resume",
                    ]
                )

            # (c) Tampering obs_indexed.a_joint=0 in report.json -> rejected.
            c2 = root / "corrupt_obs"
            shutil.copytree(base_cell, c2)
            rep2 = json.loads(json.dumps(rep_base))
            rep2["panels"][p0]["obs_indexed"]["a_joint"] = 0
            (c2 / "report.json").write_text(json.dumps(rep2))
            with self.assertRaises(ValueError):
                ec2_run.recount_cell(c2, base_plan)

            # (d) NaN / Inf / bad cert fields on cert_b for BOTH m8b and wrong_table_same_branch.
            bad_cert_mutations = (
                ("nan_err", "max_abs_err", float("nan")),
                ("neg_err", "max_abs_err", -1e-6),
                ("high_err", "max_abs_err", 0.5),
                ("nan_cond", "max_cond", float("nan")),
                ("zero_cond", "max_cond", 0.0),
                ("inactive", "all_active", False),
                ("bad_ids", "ids_exact", False),
            )
            for sk in ("m8b", "wrong_table_same_branch"):
                for tag, field, val in bad_cert_mutations:
                    c3_root = root / f"corrupt_cert_{sk}_{tag}"
                    c3_root.mkdir()
                    c3 = c3_root / base_plan["name"]
                    shutil.copytree(base_cell, c3)
                    rep3 = json.loads(json.dumps(rep_base))
                    rep3["panels"][p0]["stores"][sk]["cert_b"][field] = val
                    (c3 / "report.json").write_text(json.dumps(rep3, allow_nan=True))
                    with self.assertRaises(ValueError):
                        run_cli(
                            [
                                "ec2_run",
                                "verify",
                                str(c3_root),
                                "--device",
                                "cpu",
                                "--smoke",
                                "--index",
                                "0",
                            ]
                        )
                    with self.assertRaises(ValueError):
                        run_cli(
                            [
                                "ec2_run",
                                "full",
                                str(c3_root),
                                "--device",
                                "cpu",
                                "--smoke",
                                "--index",
                                "0",
                                "--resume",
                            ]
                        )

            # (e) Unexpected extra file in cell directory -> rejected.
            c4 = root / "corrupt_extra_file"
            shutil.copytree(base_cell, c4)
            (c4 / "stray.txt").write_text("rogue")
            with self.assertRaises(ValueError):
                ec2_run.recount_cell(c4, base_plan)

    def test_no_forbidden_imports(self):
        forbidden = {"subprocess", "urllib", "requests", "socket", "http"}
        for mod in (ec2, ec2_run):
            tree = ast.parse(Path(mod.__file__).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], forbidden)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden)


if __name__ == "__main__":
    unittest.main()
