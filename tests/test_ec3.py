"""Tests for E-C Phase 1 Stage 3 (I-031): groups, unstored counts, oracle, analytic D4, verify."""

import ast
import hashlib
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from slrn import ec1, ec3, ec3_run


def _analytic_d4_programmable_so4():
    """Exact 1,275-param ProgrammableSO4 realizing faithful D4 action in SO(4)^3."""
    model = ec1.ProgrammableSO4()
    p_d4 = torch.from_numpy(ec1.d4_cayley_matrices())  # (8, 64), P @ P^T = 8 I_8
    # Lane 0 faithful D4 in SO(4):
    # r = rot(pi/2) in (0,1) -> skew(a=pi/2), s = diag(1,-1,-1,1) = rot(pi) in (1,2) -> skew(d=pi)
    # Every g in D4 = s^b * r^k (k in 0..3, b in 0..1; index = 2*k + b):
    # We compute exact skew raw in so(4) for each of the 8 D4 elements!
    raw_d4 = torch.zeros(8, 3, 6)
    # Even elements r^k (k=0..3 -> idx 0,2,4,6): rot(k*pi/2) in (0,1), k=3 -> -pi/2
    angles = {0: 0.0, 2: math.pi / 2, 4: math.pi, 6: -math.pi / 2}
    for idx, ang in angles.items():
        raw_d4[idx, 0, 0] = ang
    # Odd elements s * r^k (idx 1,3,5,7): diag(1,-1,-1,1) @ rot(k*pi/2)
    # Each is an involution in SO(4) with eigenvalues (+1,+1,-1,-1), i.e., pi-rotation in the
    # 2D (-1)-eigenspace spanned by (u, e_2) where u = (-sin(k*pi/4), cos(k*pi/4), 0, 0)!
    for k, idx in ((0, 1), (1, 3), (2, 5), (3, 7)):
        th = k * math.pi / 4.0
        u0, u1 = -math.sin(th), math.cos(th)
        # Skew matrix pi * (e_2 u^T - u e_2^T):
        # entries (0,2) = -pi*u0 => b = pi*u0; (1,2) = -pi*u1 => d = pi*u1
        raw_d4[idx, 0, 1] = math.pi * u0
        raw_d4[idx, 0, 3] = math.pi * u1

    with torch.no_grad():
        # W @ P_d4[g] = raw_d4[g].flatten() => W = (1/8) * raw_flat.T @ P_d4
        w = (raw_d4.reshape(8, 18).T @ p_d4) / 8.0
        model.action_head.weight.copy_(w)
        # Compute exact orbit states h(g) = R(g) @ start for decoder prototypes
        ops = ec1.c3.table(raw_d4, "SO4x3")  # (8, 3, 4, 4)
        h_orb = (ops @ model.start.reshape(1, 3, 4, 1)).flatten(1)  # (8, 12)
        model.decoder.weight.copy_(h_orb)
        # Branch = parity (x_2 = +1/sqrt(6) for even, -1/sqrt(6) for odd)
        model.branch_head.weight.zero_()
        model.branch_head.weight[0, 2] = -20.0
        model.branch_head.bias.zero_()
        # Standard I-028 graph-bit HALT (halt_bit=1 -> +10, halt_bit=0 -> -10)
        model.halt_head.weight.zero_()
        model.halt_head.weight[0, 0] = 20.0
        model.halt_head.bias.fill_(-10.0)
    return model.eval()


def _analytic_d4_baked_stub():
    """Perfect cartridge-ignoring D4 WeightsBakedSO4 stub (510/510 preswap, 0 changed post)."""
    prog = _analytic_d4_programmable_so4()
    baked = ec1.WeightsBakedSO4()
    p_d4 = torch.from_numpy(ec1.d4_cayley_matrices())
    with torch.no_grad():
        raw_d4 = (p_d4 @ prog.action_head.weight.T).reshape(8, 3, 6)
        baked.core.raw.copy_(raw_d4)
        baked.core.op_head.scale.fill_(10.0)
        baked.core.op_head.bias.zero_()
        baked.core.decoder.weight.copy_(prog.decoder.weight)
        baked.core.branch_head.weight.copy_(prog.branch_head.weight)
        baked.core.branch_head.bias.copy_(prog.branch_head.bias)
        baked.core.halt_head.net.weight.copy_(prog.halt_head.weight)
        baked.core.halt_head.net.bias.copy_(prog.halt_head.bias)
    return baked.eval()


def _make_synthetic_ckpt_root(root, analytic_d4=False):
    """Build a synthetic I-028-format checkpoint root for CPU smoke & tamper tests."""
    ckpt_root = Path(root) / "fake_i028"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    for seed, arm in ec3_run.CELLS:
        cname = ec3_run.i028_cell_name(seed, arm)
        cdir = ckpt_root / cname
        cdir.mkdir()
        torch.manual_seed(seed)
        if arm == "weights-baked":
            m = ec1.WeightsBakedSO4()
        elif analytic_d4:
            m = _analytic_d4_programmable_so4()
        else:
            m = ec1.ProgrammableSO4()
        ckpt_p = cdir / "final.pt"
        torch.save(m.state_dict(), ckpt_p)
        sha = ec3_run.sha256_file(ckpt_p)
        (cdir / "report.json").write_text(json.dumps({"files": {"final.pt": sha}}, sort_keys=True))
    return ckpt_root


class TestEC3(unittest.TestCase):
    def test_i028_manifest_pinning_exact(self):
        manifest = (
            "\n".join(f"{k} {v}" for k, v in sorted(ec3.I028_REPORT_SHA256.items())) + "\n"
        )
        self.assertEqual(len(ec3.I028_REPORT_SHA256), 12)
        self.assertEqual(
            hashlib.sha256(manifest.encode()).hexdigest(), ec3.I028_MANIFEST_SHA256
        )

    def test_groups_subspace_and_exhaustive_unstored_counts(self):
        tabs = ec3.group_tables()
        self.assertEqual(set(tabs.keys()), {"D4", "Q8", "Z4xZ2"})
        np.testing.assert_array_equal(ec3.left_regular_matrices("D4"), ec1.d4_cayley_matrices())
        for name, tab in tabs.items():
            # Verify group axioms: identity 0, Latin, associative
            for a in range(8):
                self.assertEqual(tab[a, 0], a, name)
                self.assertEqual(tab[0, a], a, name)
                self.assertEqual(len(set(tab[a].tolist())), 8, name)
                for b in range(8):
                    for c in range(8):
                        self.assertEqual(tab[tab[a, b], c], tab[a, tab[b, c]], name)

        # Verify #6035 exact squared Frobenius norm fractions outside V_D4
        q_basis = ec3.left_regular_matrices("D4") / math.sqrt(8.0)
        p_q8 = ec3.left_regular_matrices("Q8")
        p_z42 = ec3.left_regular_matrices("Z4xZ2")
        for mat, expected_out in (
            (p_q8[2], 0.5),
            (p_q8[4], 0.625),
            (p_z42[2], 0.0),
            (p_z42[1], 0.5),
        ):
            proj = (mat @ q_basis.T) @ q_basis
            out_frac = 1.0 - float(np.sum(proj**2) / 8.0)
            self.assertAlmostEqual(out_frac, expected_out, places=6)

        # Verify #6032 exact exhaustive d1-8 unstored and wrong-generator changed counts
        expected_unst = {
            "Q8-gen2": [0, 4, 6, 16, 12, 64, 72, 256],
            "Z4xZ2-gen2": [0, 4, 4, 16, 20, 64, 64, 256],
            "D4-gen2": [0, 4, 4, 16, 16, 64, 64, 256],
        }
        expected_chg = [2, 2, 8, 8, 32, 32, 128, 128]
        for spec_name, exp_u in expected_unst.items():
            got_u, got_c, reached_u = [], [], set()
            for d in range(1, 9):
                b = ec3.generate_gen_branchfree(spec_name, [891301, 1, d], d, exhaustive=True)
                self.assertEqual(len(b.answer), 2**d)
                obs = ec3.evaluate_exact_matrix_obs(b)
                self.assertEqual(obs["joint"], len(b.answer))
                stored = set(b.stored_elements)
                unst = [int(a) for a in b.answer if int(a) not in stored]
                got_u.append(len(unst))
                reached_u.update(unst)
                w_mats = ec3.wrong_generator_mats(spec_name, len(b.answer))
                cmask = ec3.oracle_changed_mask(b, w_mats)
                got_c.append(int(cmask.sum()))
            self.assertEqual(got_u, exp_u, spec_name)
            self.assertEqual(got_c, expected_chg, spec_name)
            self.assertEqual(len(reached_u), 6, spec_name)

        # Explicit Q8 left-action order check: word (0,1) applies i then j -> j*i = -k (7);
        # word (1,0) applies j then i -> i*j = k (6).
        b_q8_d2 = ec3.generate_gen_branchfree("Q8-gen2", [891301, 3], 2, exhaustive=True)
        self.assertEqual(int(b_q8_d2.answer[1]), 7)
        self.assertEqual(int(b_q8_d2.answer[2]), 6)
        self.assertNotEqual(int(b_q8_d2.answer[1]), int(b_q8_d2.answer[2]))

        # Q8-gen4 has zero unstored answers at every odd depth
        for d in (1, 3, 5, 7):
            b4 = ec3.generate_gen_branchfree(
                "Q8-gen4", [891301, 2, d], d, exhaustive=False, size=32
            )
            stored4 = set(b4.stored_elements)
            self.assertTrue(all(int(a) in stored4 for a in b4.answer))

    def test_dd_halt_zero_leakage_triples(self):
        for grp in ("Q8", "Z4xZ2", "D4"):
            b = ec3.generate_dd_halt_triples(grp, [891301, 10, grp], n_triples=12, k=16)
            self.assertEqual(len(b.answer), 36)
            self.assertTrue((b.fields[:, :, 3] == 0).all())
            self.assertTrue((b.answer == 0).all())
            # Every matched triple shares byte-identical graph, node_ids, op_ids, start
            for tid in range(12):
                idx = np.flatnonzero(b.triple_ids == tid)
                self.assertEqual(list(b.orders[idx]), [1, 2, 4])
                np.testing.assert_array_equal(b.node_ids[idx[0]], b.node_ids[idx[1]])
                np.testing.assert_array_equal(b.node_ids[idx[0]], b.node_ids[idx[2]])
                np.testing.assert_array_equal(b.op_ids[idx[0]], b.op_ids[idx[1]])
                np.testing.assert_array_equal(b.op_ids[idx[0]], b.op_ids[idx[2]])
                np.testing.assert_array_equal(b.fields[idx[0]], b.fields[idx[1]])
                np.testing.assert_array_equal(b.fields[idx[0]], b.fields[idx[2]])
                self.assertEqual(b.start[idx[0]], b.start[idx[1]])
                self.assertEqual(b.start[idx[0]], b.start[idx[2]])
            obs = ec3.evaluate_exact_matrix_obs(b)
            self.assertEqual(obs["joint"], 36)
            self.assertEqual(obs["triple_joint"], 12)

    def test_analytic_d4_core_computes_unstored_generators_and_dd_halt_return(self):
        model = _analytic_d4_programmable_so4()
        # 1. Exhaustive D4-gen2 branch-free d1-8 (only 2 generators stored, 6 unstored!)
        reached_u = set()
        for d in range(1, 9):
            b = ec3.generate_gen_branchfree("D4-gen2", [891301, 20, d], d, exhaustive=True)
            for _, gm, om in ec3_run.STORES:
                res, _ = ec3.evaluate_panel(model, b, gm, om, "cpu")
                m = res["metrics"]
                self.assertEqual(m["joint"], len(b.answer))
                if m["unstored_n"] > 0:
                    self.assertEqual(m["unstored_joint"], m["unstored_n"])
                    reached_u.update(m["unstored_elements_reached"])
                else:
                    self.assertIsNone(m["unstored_joint"])
            # Wrong-generator on changed_output must score 0%
            wg = ec3.wrong_generator_mats("D4-gen2", len(b.answer))
            cm = ec3.oracle_changed_mask(b, wg)
            w_res, _ = ec3.evaluate_panel(
                model, b, "m8b", "m8b", "cpu", override_op_mats=wg, changed_mask=cm
            )
            self.assertEqual(w_res["metrics"]["changed_joint"], 0)
        self.assertEqual(len(reached_u), 6)

        # 2. Branched D4-gen2 at d=8
        b_br = ec3.generate_gen_branched("D4-gen2", [891301, 21], 24, 16, 8)
        for _, gm, om in ec3_run.STORES:
            res, _ = ec3.evaluate_panel(model, b_br, gm, om, "cpu")
            self.assertEqual(res["metrics"]["joint"], 24)

        # 3. dd-halt-D4: native halt_head (halt_bit=0) cap-misses 100%, decoder_return hits 100%!
        b_h = ec3.generate_dd_halt_triples("D4", [891301, 22], n_triples=8, k=16)
        res_h, _ = ec3.evaluate_panel(model, b_h, "m8b", "m8b", "cpu")
        mh = res_h["metrics"]
        self.assertEqual(mh["cap_miss"], 24)
        self.assertEqual(mh["triple_joint"], 0)
        self.assertEqual(mh["decoder_return"]["joint"], 24)
        self.assertEqual(mh["decoder_return"]["triple_joint"], 8)

    def test_fam_counterfactual_stub_and_adaptive_scoring(self):
        baked_stub = _analytic_d4_baked_stub()
        prog_d4 = _analytic_d4_programmable_so4()
        preswap_j = preswap_n = 0
        baked_chg = {"fam_D4_wrong": [0, 0], "fam_Q8_swap": [0, 0], "fam_Z4xZ2_swap": [0, 0]}
        prog_d4_wrong_chg = [0, 0]
        obs_alt_chg = {"fam_D4_wrong": [0, 0], "fam_Q8_swap": [0, 0], "fam_Z4xZ2_swap": [0, 0]}
        for d in range(1, 9):
            b = ec3.generate_gen_branchfree(
                "D4-gen2", [891301, 9809, d], d, k=16, exhaustive=True, familiar_keys=(2, 1)
            )
            r_pre, _ = ec3.evaluate_panel(baked_stub, b, "m8b", "m8b", "cpu")
            preswap_j += r_pre["metrics"]["joint"]
            preswap_n += r_pre["metrics"]["n"]
            for tag, alt_mats, alt_b, cmask in ec3_run._cartridge_controls(
                "fam-D4-preswap", "D4-gen2", 891301, f"fam-D4-preswap-k16-d{d}", b
            ):
                # Exact adaptive oracle gets 100% on alternate target
                obs_alt = ec3.evaluate_exact_matrix_obs(alt_b)
                self.assertEqual(obs_alt["joint"], obs_alt["n"])
                obs_alt_chg[tag][0] += int(cmask.sum())
                obs_alt_chg[tag][1] += int(cmask.sum())
                # Cartridge-ignoring baked stub scores 0 on every changed row
                rb, _ = ec3.evaluate_panel(
                    baked_stub,
                    b,
                    "m8b",
                    "m8b",
                    "cpu",
                    override_op_mats=alt_mats,
                    target_batch=alt_b,
                    changed_mask=cmask,
                )
                if rb["metrics"]["changed_n"] > 0:
                    baked_chg[tag][0] += rb["metrics"]["changed_joint"]
                    baked_chg[tag][1] += rb["metrics"]["changed_n"]
                # Adaptive D4 programmable core scores 100% on fam_D4_wrong changed rows
                if tag == "fam_D4_wrong":
                    rp, _ = ec3.evaluate_panel(
                        prog_d4,
                        b,
                        "m8b",
                        "m8b",
                        "cpu",
                        override_op_mats=alt_mats,
                        target_batch=alt_b,
                        changed_mask=cmask,
                    )
                    prog_d4_wrong_chg[0] += rp["metrics"]["changed_joint"]
                    prog_d4_wrong_chg[1] += rp["metrics"]["changed_n"]

        self.assertEqual((preswap_j, preswap_n), (510, 510))
        self.assertEqual(baked_chg["fam_D4_wrong"], [0, 340])
        self.assertEqual(baked_chg["fam_Q8_swap"], [0, 380])
        self.assertEqual(baked_chg["fam_Z4xZ2_swap"], [0, 225])
        self.assertEqual(prog_d4_wrong_chg, [340, 340])
        self.assertEqual(obs_alt_chg["fam_D4_wrong"], [340, 340])
        self.assertEqual(obs_alt_chg["fam_Q8_swap"], [380, 380])
        self.assertEqual(obs_alt_chg["fam_Z4xZ2_swap"], [225, 225])

    def test_aggregate_eligibility_intersections_and_run_valid(self):
        def make_row(seed, arm, gates, *, ctrl_ok=True, preswap=True, fam_fail=True, nov_j=10):
            st = {
                "fam_D4_preswap": {"joint": 510 if preswap else 0, "n": 510, "pass": preswap},
                "branch_free": {
                    sp: {"total_joint": nov_j, "total_n": 510}
                    for sp in ("D4-gen2", "Q8-gen2", "Z4xZ2-gen2")
                },
                "gates": dict(gates),
            }
            ctrls = {
                k: {"changed_lt_50pct": ctrl_ok}
                for k in (
                    "D4-gen2-bf-wrong_generator",
                    "D4-gen2-bf-random_perm",
                    "D4-gen2-br-wrong_generator",
                    "D4-gen2-br-random_perm",
                )
            }
            for k in ("fam_D4_wrong", "fam_Q8_swap", "fam_Z4xZ2_swap"):
                ctrls[k] = {"changed_lt_25pct": fam_fail}
            return {
                "name": f"ec3-S3-{seed}-{arm}",
                "seed": seed,
                "arm": arm,
                "m8b_cert": {
                    "max_abs_err": 1e-6,
                    "max_cond": 1.5,
                    "all_active": True,
                    "ids_exact": True,
                },
                "stores": {t: st for t, _, _ in ec3_run.STORES},
                "controls": ctrls,
            }

        # Repro #6039: prog-A G1-bf={302,303,304}, G1-br={301,303,304}, 304 ctrl_ok=False
        g_false = {
            "G1_unseen_bf": False,
            "G1_unseen_br": False,
            "G2_D4_bridge": True,
            "G3_dd_halt_Q8": False,
        }
        rows = []
        for s in ec3.SEEDS:
            rows.append(make_row(s, "prog-B", g_false))
            rows.append(make_row(s, "weights-baked", g_false))
        rows.append(make_row(891301, "prog-A", {**g_false, "G1_unseen_br": True}))
        rows.append(make_row(891302, "prog-A", {**g_false, "G1_unseen_bf": True}))
        rows.append(
            make_row(891303, "prog-A", {**g_false, "G1_unseen_bf": True, "G1_unseen_br": True})
        )
        rows.append(
            make_row(
                891304,
                "prog-A",
                {**g_false, "G1_unseen_bf": True, "G1_unseen_br": True},
                ctrl_ok=False,
            )
        )
        dec = ec3_run.aggregate_decision(rows)
        self.assertTrue(dec["run_valid"])
        pa = dec["arms"]["prog-A"]
        self.assertEqual(pa["eligible_seeds"], [891301, 891302, 891303])
        self.assertEqual(pa["m8b"]["G1_unseen_bf"], [891302, 891303])
        self.assertEqual(pa["m8b"]["G1_unseen_br"], [891301, 891303])
        self.assertEqual(pa["m8b"]["G1_both_bf_and_br"], [891303])
        self.assertFalse(pa["G1_unseen_bf_pass"])
        self.assertFalse(pa["G1_unseen_br_pass"])
        self.assertFalse(pa["G1_unseen_combined_pass"])
        self.assertTrue(pa["G2_D4_bridge_pass"])
        self.assertEqual(dec["known_bad_reference"]["seed"], 891304)

        # If baked sanity fails, run_valid=False blocks ALL passes while preserving raw seeds
        rows_bad = list(rows)
        rows_bad[1] = make_row(891301, "weights-baked", g_false, fam_fail=False)
        dec_bad = ec3_run.aggregate_decision(rows_bad)
        self.assertFalse(dec_bad["run_valid"])
        self.assertFalse(dec_bad["arms"]["prog-B"]["G2_D4_bridge_pass"])
        self.assertEqual(dec_bad["arms"]["prog-B"]["m8b"]["G2_D4_bridge"], list(ec3.SEEDS))

    def test_accounting_distinguishes_k_op_graph_k_and_buffers(self):
        prog = ec1.ProgrammableSO4()
        for p in prog.parameters():
            p.requires_grad_(False)
        acc = ec3.accounting_summary(prog)
        self.assertEqual(acc["total_params"], 1275)
        self.assertEqual(acc["trainable_params"], 0)
        self.assertEqual(acc["param_bytes"], 5100)
        self.assertEqual(acc["buffer_bytes"], 48)
        self.assertEqual(acc["core_total_bytes"], 5148)
        self.assertTrue(acc["uses_op_bank"])
        self.assertEqual(acc["graph_by_k"]["K=8"]["graph_m8b_total_live_bytes"], 29376)
        self.assertEqual(acc["graph_by_k"]["K=12"]["graph_m8b_total_live_bytes"], 30144)
        g16 = acc["graph_by_k"]["K=16"]
        self.assertEqual(g16["graph_m8b_matrix_bytes"], 27840)
        self.assertEqual(g16["graph_m8b_retained_keys_bytes"], 3072)
        self.assertEqual(g16["graph_m8b_total_live_bytes"], 30912)
        self.assertEqual(g16["graph_slot_bytes"], 12352)
        self.assertEqual(g16["graph_m8b_addr_macs"], 768)
        self.assertEqual(g16["graph_m8b_payload_macs"], 6960)
        self.assertEqual(g16["graph_m8b_total_read_macs"], 7728)
        k2 = acc["op_cartridge_by_k_op"]["K_op=2"]
        self.assertEqual(k2["op_slot_bytes"], 896)
        self.assertEqual(k2["op_m8b_matrix_bytes"], 12288)
        self.assertEqual(k2["op_m8b_retained_keys_bytes"], 384)
        self.assertEqual(k2["op_m8b_total_live_bytes"], 12672)
        self.assertEqual(k2["op_exact_matrix_timed_fp32_bytes"], 896)
        self.assertEqual(k2["op_exact_matrix_packed_u8_theoretical_bytes"], 400)

        baked = ec1.WeightsBakedSO4()
        for p in baked.parameters():
            p.requires_grad_(False)
        acc_b = ec3.accounting_summary(baked)
        self.assertEqual(acc_b["total_params"], 283)
        self.assertEqual(acc_b["param_bytes"], 1132)
        self.assertEqual(acc_b["buffer_bytes"], 3504)
        self.assertFalse(acc_b["uses_op_bank"])

    def test_smoke_cli_manifest_fail_closed_and_tamper_rejection(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ckpt_root = _make_synthetic_ckpt_root(td_p, analytic_d4=False)

            # Strict manifest verification must reject synthetic (non-I-028) report.json!
            with self.assertRaises(ValueError):
                ec3_run.resolve_i028_checkpoint(ckpt_root, 891301, "prog-B", verify_manifest=True)
            # And missing final.pt must fail closed
            with self.assertRaises(FileNotFoundError):
                ec3_run.resolve_i028_checkpoint(td_p / "empty", 891301, "prog-B")

            # Resume guard refuses incomplete directory by path
            partial = td_p / "ec3-S3-891301-prog-B"
            partial.mkdir()
            (partial / "plan.json").write_text("{}")
            with self.assertRaises(FileExistsError) as ctx:
                ec3_run.check_resume_cell(partial)
            self.assertIn("ec3-S3-891301-prog-B", str(ctx.exception))

            def run_cli(argv):
                orig = list(sys.argv)
                try:
                    sys.argv = argv
                    ec3_run.main()
                finally:
                    sys.argv = orig

            # Run clean smoke cells 0 (prog-B) and 1 (prog-A) and 2 (weights-baked)
            out_root = td_p / "smoke_out"
            for idx in (0, 1, 2):
                run_cli(
                    [
                        "ec3_run",
                        "eval",
                        str(out_root),
                        "--ckpt-root",
                        str(ckpt_root),
                        "--device",
                        "cpu",
                        "--smoke",
                        "--index",
                        str(idx),
                    ]
                )
                run_cli(
                    [
                        "ec3_run",
                        "verify",
                        str(out_root),
                        "--ckpt-root",
                        str(ckpt_root),
                        "--device",
                        "cpu",
                        "--smoke",
                        "--index",
                        str(idx),
                    ]
                )

            base_cell = out_root / "ec3-S3-891301-prog-B"
            arm_a_cell = out_root / "ec3-S3-891301-prog-A"
            arm_a_plan = json.loads((arm_a_cell / "plan.json").read_text())
            rep_base = json.loads((base_cell / "report.json").read_text())
            p0 = "Q8-gen2-bf-k16-d2"
            ph = "dd-halt-Q8-k16"

            # (a) Cross-arm mix-up: prog-B files placed under prog-A with A's plan.json
            mix_root = td_p / "mix_root"
            mix_root.mkdir()
            mix_cell = mix_root / "ec3-S3-891301-prog-A"
            shutil.copytree(base_cell, mix_cell)
            (mix_cell / "plan.json").write_text(json.dumps(arm_a_plan, indent=2, sort_keys=True))
            with self.assertRaises(ValueError):
                run_cli(
                    [
                        "ec3_run",
                        "verify",
                        str(mix_root),
                        "--ckpt-root",
                        str(ckpt_root),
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
                        "ec3_run",
                        "eval",
                        str(mix_root),
                        "--ckpt-root",
                        str(ckpt_root),
                        "--device",
                        "cpu",
                        "--smoke",
                        "--index",
                        "1",
                        "--resume",
                    ]
                )

            # (b) pred=99 on an already-wrong row WITH re-signed NPZ hash -> rejected in both CLIs
            c1_root = td_p / "pred99_root"
            c1_root.mkdir()
            c1 = c1_root / "ec3-S3-891301-prog-B"
            shutil.copytree(base_cell, c1)
            with np.load(c1 / f"{p0}.npz") as z:
                d = {k: z[k].copy() for k in z.files}
            wrong_rows = np.flatnonzero(d["m8b_dec"][:, 0] != d["answer"])
            row_i = int(wrong_rows[0]) if len(wrong_rows) else 0
            d["m8b_dec"][row_i, 0] = 99
            np.savez_compressed(c1 / f"{p0}.npz", **d)
            rep1 = json.loads((c1 / "report.json").read_text())
            rep1["files"][f"{p0}.npz"] = ec3_run.sha256_file(c1 / f"{p0}.npz")
            (c1 / "report.json").write_text(json.dumps(rep1))
            for subcmd in ("verify", "eval"):
                argv = [
                    "ec3_run",
                    subcmd,
                    str(c1_root),
                    "--ckpt-root",
                    str(ckpt_root),
                    "--device",
                    "cpu",
                    "--smoke",
                    "--index",
                    "0",
                ]
                if subcmd == "eval":
                    argv.append("--resume")
                with self.assertRaises(ValueError):
                    run_cli(argv)

            # (c) NaN / bad cert mutations on both m8b and wrong_generator -> rejected in both CLIs
            for sk in ("m8b", "wrong_generator"):
                for tag, field, val in (
                    ("nan_err", "max_abs_err", float("nan")),
                    ("neg_err", "max_abs_err", -1e-6),
                    ("nan_cond", "max_cond", float("nan")),
                    ("inactive", "all_active", False),
                    ("bad_ids", "ids_exact", False),
                    ("bad_kop", "k_op", 99),
                ):
                    cr = td_p / f"cert_{sk}_{tag}"
                    cr.mkdir()
                    cc = cr / "ec3-S3-891301-prog-B"
                    shutil.copytree(base_cell, cc)
                    rep3 = json.loads(json.dumps(rep_base))
                    rep3["panels"][p0]["stores"][sk]["cert"][field] = val
                    (cc / "report.json").write_text(json.dumps(rep3, allow_nan=True))
                    with self.assertRaises(ValueError):
                        run_cli(
                            [
                                "ec3_run",
                                "verify",
                                str(cr),
                                "--ckpt-root",
                                str(ckpt_root),
                                "--device",
                                "cpu",
                                "--smoke",
                                "--index",
                                "0",
                            ]
                        )

            # (d) Non-dict cert raises TypeError (TRY004-clean)
            with self.assertRaises(TypeError):
                ec3_run._validate_cert(None, "unit")

            # (e) Tampering dd-halt ret_dec (miss=0, pred=7, valid step) & step_preds -> rejected
            c_h = td_p / "halt_tamper_root"
            c_h.mkdir()
            ch_cell = c_h / "ec3-S3-891301-prog-B"
            shutil.copytree(base_cell, ch_cell)
            with np.load(ch_cell / f"{ph}.npz") as z:
                dh = {k: z[k].copy() for k in z.files}
            dh["m8b_ret_dec"][0, 0] = 7
            dh["m8b_ret_dec"][0, 1] = 1
            dh["m8b_ret_dec"][0, 2] = 0
            dh["m8b_ret_dec"][0, 5] = 0
            np.savez_compressed(ch_cell / f"{ph}.npz", **dh)
            reph = json.loads((ch_cell / "report.json").read_text())
            reph["files"][f"{ph}.npz"] = ec3_run.sha256_file(ch_cell / f"{ph}.npz")
            (ch_cell / "report.json").write_text(json.dumps(reph))
            with self.assertRaises(ValueError):
                run_cli(
                    [
                        "ec3_run",
                        "verify",
                        str(c_h),
                        "--ckpt-root",
                        str(ckpt_root),
                        "--device",
                        "cpu",
                        "--smoke",
                        "--index",
                        "0",
                    ]
                )

            # (f) Missing exact_matrix triple counts in dd-halt report -> rejected
            c_tm = td_p / "halt_missing_triples_root"
            c_tm.mkdir()
            ctm_cell = c_tm / "ec3-S3-891301-prog-B"
            shutil.copytree(base_cell, ctm_cell)
            rep_tm = json.loads(json.dumps(rep_base))
            rep_tm["panels"][ph]["exact_matrix"].pop("triples_n")
            rep_tm["panels"][ph]["exact_matrix"].pop("triple_joint")
            (ctm_cell / "report.json").write_text(json.dumps(rep_tm))
            with self.assertRaises(ValueError):
                run_cli(
                    [
                        "ec3_run",
                        "verify",
                        str(c_tm),
                        "--ckpt-root",
                        str(ckpt_root),
                        "--device",
                        "cpu",
                        "--smoke",
                        "--index",
                        "0",
                    ]
                )

            # (g) Tampering step_preds to disagree with native dec[:, 0] -> rejected
            c_sp = td_p / "halt_step_preds_root"
            c_sp.mkdir()
            csp_cell = c_sp / "ec3-S3-891301-prog-B"
            shutil.copytree(base_cell, csp_cell)
            with np.load(csp_cell / f"{ph}.npz") as z:
                dsp = {k: z[k].copy() for k in z.files}
            nat_step = int(dsp["m8b_dec"][0, 1]) - 1
            dsp["m8b_step_preds"][0, nat_step] = (int(dsp["m8b_dec"][0, 0]) + 1) % 8
            np.savez_compressed(csp_cell / f"{ph}.npz", **dsp)
            repsp = json.loads((csp_cell / "report.json").read_text())
            repsp["files"][f"{ph}.npz"] = ec3_run.sha256_file(csp_cell / f"{ph}.npz")
            (csp_cell / "report.json").write_text(json.dumps(repsp))
            with self.assertRaises(ValueError):
                run_cli(
                    [
                        "ec3_run",
                        "verify",
                        str(c_sp),
                        "--ckpt-root",
                        str(ckpt_root),
                        "--device",
                        "cpu",
                        "--smoke",
                        "--index",
                        "0",
                    ]
                )

    def test_no_forbidden_imports(self):
        forbidden = {"subprocess", "urllib", "requests", "socket", "http"}
        for mod in (ec3, ec3_run):
            tree = ast.parse(Path(mod.__file__).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], forbidden)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden)


if __name__ == "__main__":
    unittest.main()
