"""Tests for E-C Phase 1 Stage 1 (I-028): splits, counterfactuals, analytic ceiling, verify."""

import ast
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from data.dihedral import multiply
from slrn import c3, ec1, ec1_run
from slrn.routing import representation


def _analytic_programmable_so4():
    """Construct an exact D4 ProgrammableSO4 to prove architecture expressiveness at d1-8."""
    model = ec1.ProgrammableSO4()
    rep = representation(4)  # (8, 3, 4, 4)
    # Solve exact so(4) skew generators for each of the 8 D4 elements.
    # For rotation angle theta in {0, pi/2, pi, 3pi/2} and reflection b in {0, 1}:
    # Note det=+1 reflections in rep(4) have block diag(R_r F, -1, 1) which is in SO(4)
    # and equals exp(skew) with a 180-degree rotation in the (x_ref, z) plane!
    raws = torch.zeros(8, 3, 6)
    for g in range(8):
        angle = math.tau * (g // 2) / 4
        b = g % 2
        if b == 0:
            # Pure rotation in (0, 1) plane: skew[0,1] = -angle -> a = angle
            raws[g, :, 0] = angle
        else:
            # Reflection in (0,1) plane along axis angle/2, paired with -1 on coord 2:
            # Axis u = (cos(a/2), sin(a/2), 0, 0), orthogonal v = (-sin(a/2), cos(a/2), 0, 0).
            # 180-deg rotation in span(v, e_2) flips v and e_2 while fixing u and e_3!
            # Generator pi * (v e_2^T - e_2 v^T):
            vx, vy = -math.sin(angle / 2), math.cos(angle / 2)
            # In c3.table: skew[0,2] = -b_param, skew[1,2] = -d_param
            # (v e_2^T - e_2 v^T)[0,2] = vx -> b_param = -pi * vx
            # (v e_2^T - e_2 v^T)[1,2] = vy -> d_param = -pi * vy
            raws[g, :, 1] = -math.pi * vx
            raws[g, :, 3] = -math.pi * vy
    mats = c3.table(raws, "SO4x3")
    assert torch.allclose(mats, rep, atol=1e-5), "analytic generator mismatch"

    cayley = torch.from_numpy(ec1.d4_cayley_matrices())  # (8, 64), pairwise orthogonal norm^2 = 8
    # cayley @ cayley.T = 8 * I_8 -> W = (raws.reshape(8, 18).T @ cayley) / 8 maps P(g) -> raw[g].
    with torch.no_grad():
        model.action_head.weight.copy_((raws.reshape(8, 18).T @ cayley) / 8.0)
        codes = (rep @ model.start.view(3, 4, 1)).flatten(1)
        model.decoder.weight.copy_(codes)
        # In rep(4) @ start, coord 2 of each lane is (+1/sqrt(6)) for even, (-1/sqrt(6)) for odd!
        # start = [1, 0, 1, 0] / sqrt(6) -> coord 2 is +1/sqrt(6) for even, -1/sqrt(6) for odd.
        # So branch_head(h) >= 0 iff odd -> weight on coord 2 is -10.0, bias 0.0!
        model.branch_head.weight.zero_()
        model.branch_head.weight[0, 2] = -10.0
        model.branch_head.bias.zero_()
        model.halt_head.weight.zero_()
        model.halt_head.weight[0, 0] = 20.0
        model.halt_head.bias.fill_(-10.0)
    return model.eval()


class TestEC1(unittest.TestCase):
    def test_table_splits_disjoint_and_complete(self):
        s = ec1.table_splits()
        tr = {tuple(x) for x in s["train"].tolist()}
        va = {tuple(x) for x in s["val"].tolist()}
        te = {tuple(x) for x in s["test"].tolist()}
        self.assertEqual(len(tr) + len(va) + len(te), math.factorial(8))
        self.assertTrue(tr.isdisjoint(va))
        self.assertTrue(tr.isdisjoint(te))
        self.assertTrue(va.isdisjoint(te))
        self.assertIn(ec1.IDENTITY_TABLE, tr)
        self.assertNotIn(ec1.IDENTITY_TABLE, va)
        self.assertNotIn(ec1.IDENTITY_TABLE, te)

    def test_cayley_homomorphism_and_orthogonality(self):
        mats = ec1.d4_cayley_matrices().reshape(8, 8, 8)
        for a in range(8):
            for b in range(8):
                prod = mats[a] @ mats[b]
                expected = mats[int(multiply(a, b, 4))]
                np.testing.assert_array_equal(prod, expected)
        gram = ec1.d4_cayley_matrices() @ ec1.d4_cayley_matrices().T
        np.testing.assert_allclose(gram, 8.0 * np.eye(8), atol=1e-6)

    def test_generators_and_counterfactual_invariants(self):
        te_set = ec1.table_splits()["test_set"]
        tr_b = ec1.generate_training_batch(891301, 0, size=32, k=12)
        self.assertTrue((tr_b.node_ids < 512).all())
        self.assertTrue((tr_b.op_ids < 512).all())
        for t in tr_b.table_a.tolist():
            self.assertNotIn(tuple(t), te_set)

        ho = ec1.generate_heldout_swap([891301, 1], 16, 16, 8)
        self.assertTrue((ho.node_ids >= 512).all())
        self.assertTrue((ho.op_ids >= 512).all())
        for t in ho.table_a.tolist():
            self.assertIn(tuple(t), te_set)
        self.assertEqual(ec1.indexed_check(ho)["a_joint"], 16)

        cfa = ec1.generate_cf_answer([891301, 2], 16, 16, 8)
        np.testing.assert_array_equal(cfa.route_a, cfa.route_b)
        self.assertTrue((cfa.answer_a != cfa.answer_b).all())
        self.assertEqual(ec1.indexed_check(cfa)["pair_joint"], 16)

        for d in (2, 5, 8):
            cfr = ec1.generate_cf_route([891301, 3, d], 16, 16, d)
            self.assertTrue((cfr.route_a[:, 1] != cfr.route_b[:, 1]).all())
            self.assertTrue((cfr.route_a[:, d - 1] != cfr.route_b[:, d - 1]).all())
            self.assertTrue((cfr.answer_a != cfr.answer_b).all())
            self.assertEqual(ec1.indexed_check(cfr)["pair_joint"], 16)

        cfm = ec1.generate_cf_midfork([891301, 4], 16, 16)
        np.testing.assert_array_equal(cfm.route_a[:, :2], cfm.route_b[:, :2])
        self.assertTrue((cfm.route_a[:, 2] != cfm.route_b[:, 2]).all())
        self.assertTrue((cfm.answer_a != cfm.answer_b).all())
        self.assertEqual(ec1.indexed_check(cfm)["pair_joint"], 16)

    def test_param_counts_and_weights_baked_ignores_m_op(self):
        prog = ec1.ProgrammableSO4()
        self.assertEqual(sum(p.numel() for p in prog.parameters() if p.requires_grad), 1275)
        self.assertFalse(hasattr(prog, "raw"))
        self.assertFalse(hasattr(prog, "op_head"))

        wb = ec1.WeightsBakedSO4().eval()
        self.assertEqual(sum(p.numel() for p in wb.parameters() if p.requires_grad), 283)
        b = ec1.generate_cf_answer([891301, 5], 8, 16, 4, familiar_ops=True)
        gk, gp, sq = ec1.build_graph_tensors(b, "cpu")
        gb = ec1.store_bank(gk, gp, "m8b")
        oa = ec1.store_bank(*ec1.build_op_tensors(b, b.table_a, "cpu"), "m8b")
        ob = ec1.store_bank(*ec1.build_op_tensors(b, b.table_b, "cpu"), "m8b")
        with torch.no_grad():
            ta = wb(gb, oa, sq)
            tb = wb(gb, ob, sq)
        torch.testing.assert_close(ta.raw_logits, tb.raw_logits, atol=0.0, rtol=0.0)

    def test_analytic_programmable_so4_hits_100_percent_dual_m8b_through_d8(self):
        model = _analytic_programmable_so4()
        for batch in (
            ec1.generate_heldout_swap([891301, 10], 24, 16, 8),
            ec1.generate_cf_answer([891301, 11], 24, 16, 8),
            ec1.generate_cf_route([891301, 12], 24, 16, 8),
            ec1.generate_cf_midfork([891301, 13], 24, 16),
        ):
            res_m8b, _ = ec1.evaluate_panel(model, batch, "m8b", "cpu")
            res_slot, _ = ec1.evaluate_panel(model, batch, "slot", "cpu")
            self.assertEqual(res_m8b["a"]["joint"], 24)
            self.assertEqual(res_slot["a"]["joint"], 24)
            if batch.table_b is not None:
                self.assertEqual(res_m8b["b"]["joint"], 24)
                self.assertEqual(res_m8b["pair_joint"], 24)
                self.assertEqual(res_slot["pair_joint"], 24)
                # Random table control must collapse far below 50%.
                res_rand, _ = ec1.evaluate_panel(model, batch, "m8b", "cpu", rand_seed=999)
                self.assertLess(res_rand["b"]["joint"], 12)

    def test_smoke_run_resume_and_verify_match(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for arm in ec1.ARMS:
                plan = ec1_run.cell_plan(891301, arm, "cpu", smoke=True)
                ec1_run.run_cell(root, plan)
                r1 = ec1_run.recount_cell(root / plan["name"], plan)
                r2 = ec1_run.recount_cell(root / plan["name"], plan)
                self.assertEqual(r1, r2)

    def test_check_resume_cell_refuses_incomplete_dir_by_name(self):
        with tempfile.TemporaryDirectory() as td:
            cell = Path(td) / "ec1-D4-891304-prog-A"
            cell.mkdir()
            (cell / "init.pt").write_bytes(b"partial")
            with self.assertRaises(FileExistsError) as ctx:
                ec1_run.check_resume_cell(cell)
            self.assertIn("ec1-D4-891304-prog-A", str(ctx.exception))
            self.assertIn("report.json", str(ctx.exception))

    def test_no_forbidden_imports(self):
        forbidden = {"subprocess", "urllib", "requests", "socket", "http"}
        for mod in (ec1, ec1_run):
            tree = ast.parse(Path(mod.__file__).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], forbidden)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden)


if __name__ == "__main__":
    unittest.main()
