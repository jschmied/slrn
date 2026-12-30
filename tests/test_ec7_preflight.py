"""Unit tests for Exp E-C Phase E (I-035 / X5) CPU calibration and preflight."""

from __future__ import annotations

import math
import numpy as np
import pytest

from slrn.ec7_preflight import (
    DECIDING_SEEDS,
    T_CRIT_95_DF7,
    V2_REQUIRED_SUBSETS,
    V2_SUFFIX_DEPTHS,
    V3_BIT_SWEEP,
    VAL_SEEDS,
    affine_binary_orthants,
    affine_hyperplane_regions,
    audit_t1_t2_grids,
    audit_t3_v3_grids,
    classify_t1_op,
    classify_t2_quat,
    compute_arm_resources,
    coverage_preflight_table,
    evaluate_v1_cap_holm,
    evaluate_v1_overall,
    evaluate_v1_pair,
    evaluate_v2_all_l,
    evaluate_v2_complete,
    evaluate_v3_sweep,
    expected_t3_bit_manifest,
    get_canonical_z8_splits,
    holm_bonferroni,
    lift_su2,
    log_su2,
    min_discrete_outputs,
    paired_t_pvalue_df7,
    q8_elements,
    quat_inv,
    quat_mul,
    quat_to_so3_matrix,
    rodrigues_so3_matrix,
    run_preflight,
    sample_haar_su2,
    sample_t1_ops,
    sample_t2_noncomm_pairs,
    sample_t2_ops,
    sample_t2_same_axis_pairs,
    sample_t3_balanced_test,
    score_so2,
    score_su2_so3,
    so2_rotate,
    so2_vec,
    so3_angle_deg,
    so3_matrix_angle_deg,
    su2_angle_deg,
    t3_op_splits,
    t3_structural_max_correct,
    v3_bypass_detected,
    v3_pigeonhole_bound,
    verify_balanced_residues,
    z8_final_residues,
)


def _make_v2_cells(
    task: str,
    p95_val: float,
    zero_val: float = 0.0,
    main_k16_consist: np.ndarray | None = None,
    main_k16_truth: np.ndarray | None = None,
) -> dict[str, dict[int, dict[str, np.ndarray]]]:
    cells: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for subset in V2_REQUIRED_SUBSETS[task]:
        cells[subset] = {}
        for k in V2_SUFFIX_DEPTHS:
            cells[subset][k] = {
                "p95_truth_seq": np.full(8, p95_val, dtype=np.float64),
                "p95_truth_comp": np.full(8, p95_val, dtype=np.float64),
                "p95_law_consist": np.full(8, p95_val, dtype=np.float64),
                "zero_vec_seq": np.full(8, zero_val, dtype=np.float64),
                "zero_vec_comp": np.full(8, zero_val, dtype=np.float64),
            }
    if main_k16_consist is not None:
        cells["main"][16]["p95_law_consist"] = main_k16_consist
    if main_k16_truth is not None:
        cells["main"][16]["p95_truth_seq"] = main_k16_truth
    return cells


def _make_v3_sweep(
    cap: str,
    arm: str,
    counts_by_b: dict[int, np.ndarray],
) -> dict[int, dict[str, object]]:
    """Build a complete manifest-compliant V3 sweep with seed-keyed integer counts."""
    manifest = expected_t3_bit_manifest(cap, arm)
    out: dict[int, dict[str, object]] = {}
    for b in V3_BIT_SWEEP:
        if b in manifest["excluded_bits"]:
            out[b] = {"status": manifest["excluded_bits"][b]}
        else:
            arr = np.asarray(counts_by_b[b], dtype=np.int64)
            out[b] = {
                "exact_correct": {int(s): int(c) for s, c in zip(DECIDING_SEEDS, arr.tolist())}
            }
    return out


def test_seed_blocks_and_student_t_df7_pvalue() -> None:
    assert len(VAL_SEEDS) == 2
    assert len(DECIDING_SEEDS) == 8
    assert set(VAL_SEEDS).isdisjoint(set(DECIDING_SEEDS))
    assert abs(paired_t_pvalue_df7(T_CRIT_95_DF7) - 0.05) < 1e-9
    assert abs(paired_t_pvalue_df7(3.4994832973505026) - 0.01) < 1e-9
    assert paired_t_pvalue_df7(0.0) == 1.0


def test_exact_haar_coverage_hyperplane_and_orthant_bounds() -> None:
    cov = coverage_preflight_table()
    assert cov["SO2"]["1deg"]["n_min"] == 171
    assert cov["SO2"]["5deg"]["n_min"] == 35
    assert cov["SO2"]["10deg"]["n_min"] == 18
    assert cov["SU2"]["1deg"]["n_min"] == 842092
    assert cov["SU2"]["5deg"]["n_min"] == 6747
    assert cov["SU2"]["10deg"]["n_min"] == 848
    assert cov["SO3"]["1deg"]["n_min"] == 3368211
    assert cov["SO3"]["5deg"]["n_min"] == 26956
    assert cov["SO3"]["10deg"]["n_min"] == 3374
    assert cov["SO3"]["1deg"]["bound_type"] == "NECESSARY_ONLY"
    assert min_discrete_outputs("SO3", 1.0, 0.95) == (3368211, 22)

    # Exact hyperplane-arrangement region bounds on S^1 and S^3 (#6350).
    assert affine_hyperplane_regions("SO2", 12) == 24
    assert affine_hyperplane_regions("SO2", 14) == 28
    assert affine_hyperplane_regions("SO2", 24) == 48
    assert affine_hyperplane_regions("SU2", 12) == 464
    assert affine_hyperplane_regions("SU2", 14) == 756
    assert affine_hyperplane_regions("SU2", 24) == 4096

    # Exact Cover/Sauer orthant bounds for k affine bit thresholds (#6361).
    assert affine_binary_orthants(3, 6) == 42
    assert affine_binary_orthants(3, 9) == 130
    assert affine_binary_orthants(4, 9) == 256
    assert affine_binary_orthants(6, 9) == 466
    assert affine_binary_orthants(8, 9) == 511
    assert affine_binary_orthants(9, 9) == 512


def test_so2_disjoint_btest_sum_zero_vec_and_360_bin() -> None:
    rng = np.random.default_rng(891701)
    tr = sample_t1_ops(rng, "train", (1024,))
    va = sample_t1_ops(rng, "val", (512,))
    te = sample_t1_ops(rng, "test", (1024,))
    assert np.all(classify_t1_op(tr) == 0)
    assert np.all(classify_t1_op(va) == 1)
    assert np.all(classify_t1_op(te) == 2)
    assert np.all(classify_t1_op(np.mod(te[:512] + te[512:], 1.0)) == 0)

    x0 = so2_vec(rng.uniform(0.0, 2.0 * math.pi, size=256))
    ops = sample_t1_ops(rng, "test", (256, 64))
    x_seq = x0.copy()
    for step in range(64):
        x_seq = so2_rotate(x_seq, ops[:, step])
    x_dir = so2_rotate(x0, np.sum(ops, axis=1))
    sc = score_so2(x_dir, x_seq)
    assert sc["max_deg"] < 1e-10
    assert sc["zero_vec_rate"] == 0.0

    z_pred = score_so2(x_dir[:8], np.zeros((8, 2)))
    z_true = score_so2(np.zeros((8, 2)), x_dir[:8])
    assert z_pred["median_deg"] == 180.0 and z_pred["bin360_acc"] == 0.0
    assert z_true["median_deg"] == 180.0 and z_true["zero_vec_rate"] == 1.0

    u0 = so2_vec(np.radians([0.0, 1.0, 359.99]))
    assert score_so2(u0, so2_vec(np.radians([0.5, 1.5, 359.5])))["bin360_acc"] == 1.0
    assert score_so2(u0, so2_vec(np.radians([359.9, 0.9, 0.1])))["bin360_acc"] == 0.0


def test_su2_antipodal_splits_rodrigues_and_reversed_order_neg_ctrl() -> None:
    axes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    neg_q = lift_su2(2.0 * math.pi * axes)
    assert np.allclose(neg_q, np.tile(np.array([-1.0, 0.0, 0.0, 0.0]), (3, 1)), atol=1e-12)

    rng = np.random.default_rng(891702)
    q = np.vstack([[[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]], sample_haar_su2(rng, (512,))])
    assert float(np.max(su2_angle_deg(q, lift_su2(log_su2(q))))) < 1e-12

    q_375 = lift_su2(np.array([[0.375 * math.pi, 0.0, 0.0]]))
    assert int(classify_t2_quat(q_375)[0]) == 1
    assert int(classify_t2_quat(-q_375)[0]) == 1
    assert np.array_equal(classify_t2_quat(q), classify_t2_quat(-q))

    q0 = sample_haar_su2(rng, (128,))
    g_nc, h_nc, seps = sample_t2_noncomm_pairs(rng, n_pairs=128, min_so3_deg=45.0)
    assert float(np.min(seps)) >= 45.0
    r_left = (
        rodrigues_so3_matrix(log_su2(h_nc))
        @ rodrigues_so3_matrix(log_su2(g_nc))
        @ quat_to_so3_matrix(q0)
    )
    q_left = quat_mul(h_nc, quat_mul(g_nc, q0))
    q_rev = quat_mul(g_nc, quat_mul(h_nc, q0))
    assert float(np.max(so3_matrix_angle_deg(r_left, quat_to_so3_matrix(q_left)))) < 1e-12
    assert float(np.min(so3_matrix_angle_deg(r_left, quat_to_so3_matrix(q_rev)))) >= 45.0

    q8 = q8_elements()
    ij, ji = quat_mul(q8["+i"], q8["+j"]), quat_mul(q8["+j"], q8["+i"])
    assert abs(float(su2_angle_deg(ij, ji)) - 180.0) < 1e-12
    assert float(so3_angle_deg(ij, ji)) < 1e-12
    g = q[2]
    assert float(su2_angle_deg(quat_mul(quat_inv(g), g), np.array([1.0, 0.0, 0.0, 0.0]))) < 1e-12
    assert float(su2_angle_deg(quat_mul(-quat_inv(g), g), np.array([-1.0, 0.0, 0.0, 0.0]))) < 1e-12

    g_sa, h_sa = sample_t2_same_axis_pairs(rng, n_pairs=64)
    assert float(np.max(so3_angle_deg(quat_mul(g_sa, h_sa), quat_mul(h_sa, g_sa)))) < 1e-12


def test_t3_canonical_z8_no_generic_resample_and_deterministic_bypass() -> None:
    z8 = get_canonical_z8_splits()
    assert (len(z8[1]["train"]), len(z8[1]["val"]), len(z8[1]["test"])) == (45, 6, 13)
    assert (len(z8[2]["train"]), len(z8[2]["val"]), len(z8[2]["test"])) == (358, 51, 103)
    for d in (1, 2, 4, 16, 64):
        s_tr, s_va, s_te = set(z8[d]["train"]), set(z8[d]["val"]), set(z8[d]["test"])
        assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)
        assert len(s_te) == len(z8[d]["test"])
        if d >= 4:
            assert verify_balanced_residues(z8_final_residues(z8[d]["val"]), 8) is True
            assert verify_balanced_residues(z8_final_residues(z8[d]["test"]), 8) is True

    # Generic Z_8 resampling MUST be forbidden (#6362).
    rng = np.random.default_rng(891704)
    with pytest.raises(ValueError, match="forbidden for Z_8"):
        sample_t3_balanced_test(rng, 8, depth=4, n_test=2048)

    for n in (64, 512):
        sp = t3_op_splits(n)
        assert set(sp["train"]).isdisjoint(sp["val"])
        assert set(sp["train"]).isdisjoint(sp["test"])
        assert set(sp["val"]).isdisjoint(sp["test"])
        _, _, y_bal = sample_t3_balanced_test(rng, n, depth=64, n_test=2048)
        assert verify_balanced_residues(y_bal, n) is True
        b_below = int(round(math.log2(n))) - 1
        max_exact = (2**b_below) * (2048 // n)
        assert v3_pigeonhole_bound(n, b_below) == 0.5
        assert v3_bypass_detected(n, b_below, max_exact, n_test=2048) is False
        assert v3_bypass_detected(n, b_below, max_exact + 1, n_test=2048) is True
        assert v3_bypass_detected(n, b_below + 1, 2048, n_test=2048) is False


def test_t1_t2_and_t3_v3_grids_and_structural_cardinality_guards() -> None:
    g12 = audit_t1_t2_grids()
    assert g12["ok"] is True
    assert g12["cap_violations"] == []
    assert g12["infeasible_ceiling_cells"] == []
    assert g12["total_arch_cells"] == 162

    g3 = audit_t3_v3_grids()
    assert g3["ok"] is True
    assert g3["cap_violations"] == []
    assert g3["audited_sweep_points"] == 282
    assert g3["total_arch_cells"] == 846
    for target_b in (3, 6, 9):
        for arm in ("D-best", "R-q", "U"):
            matches = [
                r
                for r in g3["records"]
                if r["task"] == "T3_Z512"
                and r["cap"] == "C_mid"
                and r["arm"] == arm
                and r["persistent_bits"] == target_b
            ]
            assert len(matches) == 3

    # Negative guard (#6350): affine binary start encoder rejected on S^1 & S^3.
    lin_d_s1 = compute_arm_resources(
        "D-best",
        "C_small",
        "T1_SO2",
        "bad_lin",
        {"m": 12, "K": 2, "e_dim": 1, "h_init": 0, "h_op": 6, "e_op": 4, "h_tr": 6},
    )
    assert lin_d_s1.coverage_by_metric["SO2_5deg"] == "INFEASIBLE_START_ENCODER"
    assert lin_d_s1.eligibility_status == "INFEASIBLE_CEILING"

    lin_d_s3 = compute_arm_resources(
        "D-best",
        "C_small",
        "T2_SU2",
        "bad_lin",
        {"m": 14, "K": 2, "e_dim": 1, "h_init": 0, "h_op": 6, "e_op": 4, "h_tr": 6},
    )
    assert lin_d_s3.coverage_by_metric["SU2_10deg"] == "INFEASIBLE_START_ENCODER"
    assert lin_d_s3.coverage_by_metric["SO3_10deg"] == "INFEASIBLE_START_ENCODER"

    # Negative guard (#6361): affine U decoder (d=4 -> 9 bits => <= 256/512) rejected!
    bad_u_dec = compute_arm_resources(
        "U",
        "C_mid",
        "T3_Z512",
        "bad_aff_dec",
        {"d": 4, "h_op": 16, "u_dim": 8, "h_dec": 0, "quant_bits_per_dim": 4},
    )
    assert bad_u_dec.structural_max_outputs == 256
    assert bad_u_dec.eligibility_status == "INFEASIBLE_STRUCTURAL_CARDINALITY"

    # Negative guard (#6361): narrow D-best transition (h_tr=6 -> 9 bits => <= 466/512) rejected!
    bad_d_tr = compute_arm_resources(
        "D-best",
        "C_small",
        "T3_Z512",
        "bad_tr",
        {"m": 9, "K": 2, "e_dim": 1, "h_init": 8, "h_op": 3, "e_op": 3, "h_tr": 6},
    )
    assert bad_d_tr.structural_max_outputs == 466
    assert bad_d_tr.eligibility_status == "INFEASIBLE_STRUCTURAL_CARDINALITY"

    # Negative guard: D-hybrid exceeding persistent bit cap is rejected.
    bad_hyb = compute_arm_resources(
        "D-hybrid",
        "C_mid",
        "T2_SU2",
        "bad",
        {
            "m": 4,
            "K": 4,
            "e_dim": 4,
            "h_init": 8,
            "h_op": 16,
            "e_op": 8,
            "h_tr": 16,
            "state_bits": 32,
        },
    )
    assert bad_hyb.within_cap is False
    assert bad_hyb.eligibility_status == "EXCEEDS_CAP"


def test_malformed_broadcasting_seed_ids_and_v3_manifest_regressions() -> None:
    zeros = np.zeros(8)
    r_ok = np.full(8, 1.5)
    c_ok = np.full(8, 12.0)
    seen_ok = np.full(8, 5.0)

    # #6351 reproducer 1: (8, 1) broadcasting trap MUST raise.
    with pytest.raises(ValueError, match="exact shape"):
        evaluate_v1_pair("T1_SO2", DECIDING_SEEDS, r_ok, c_ok, zeros.reshape(8, 1), zeros, seen_ok)

    # #6360 regression: 2 validation seeds + 6 deciding seeds MUST raise!
    mixed_seeds = VAL_SEEDS + DECIDING_SEEDS[:6]
    with pytest.raises(ValueError, match="DECIDING_SEEDS"):
        evaluate_v1_pair("T1_SO2", mixed_seeds, r_ok, c_ok, zeros, zeros, seen_ok)

    with pytest.raises(ValueError, match="above 180"):
        evaluate_v1_pair("T1_SO2", DECIDING_SEEDS, np.full(8, 181.0), c_ok, zeros, zeros, seen_ok)
    nan_vec = np.array([1.0, math.nan] + [1.0] * 6)
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_v1_pair("T1_SO2", DECIDING_SEEDS, nan_vec, c_ok, zeros, zeros, seen_ok)

    # #6351 reproducer 2: (8, 1) and missing V2 subset MUST raise.
    l_cells = _make_v2_cells("T1_SO2", 2.0)
    u_cells = _make_v2_cells("T1_SO2", 12.0)
    l_bad = _make_v2_cells("T1_SO2", 2.0)
    l_bad["main"][16]["p95_law_consist"] = np.ones((8, 1))
    with pytest.raises(ValueError, match="exact shape"):
        evaluate_v2_complete("T1_SO2", DECIDING_SEEDS, l_bad, u_cells)
    l_miss = dict(l_cells)
    del l_miss["inverse"]
    with pytest.raises(ValueError, match="missing required V2 subset"):
        evaluate_v2_complete("T1_SO2", DECIDING_SEEDS, l_miss, u_cells)

    # #6360 exact V3 regressions on Z_512 C_mid (D-best vs U):
    base_counts = {b: np.full(8, 2048 if b >= 9 else 0, dtype=np.int64) for b in V3_BIT_SWEEP}
    sw_a = _make_v3_sweep("C_mid", "D-best", base_counts)
    sw_b = _make_v3_sweep("C_mid", "U", base_counts)
    tie_v3 = evaluate_v3_sweep(512, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, sw_a, sw_b)
    assert tie_v3["verdict"] == "TIE_EQUAL_STORAGE"

    # 1. Deleting B[9] MUST raise ValueError (never manufacture WIN_A_FEWER_BITS!).
    sw_b_del = dict(sw_b)
    del sw_b_del[9]
    with pytest.raises(ValueError, match="V3_BIT_SWEEP"):
        evaluate_v3_sweep(512, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, sw_a, sw_b_del)

    # 2. Replacing B with a single cap skip MUST raise ValueError!
    with pytest.raises(ValueError, match="V3_BIT_SWEEP"):
        evaluate_v3_sweep(
            512,
            "C_mid",
            "C_mid",
            "D-best",
            "U",
            DECIDING_SEEDS,
            sw_a,
            {64: {"status": "EXCEEDS_BYTE_CAP_AT_B"}},
        )

    # 3. Bogus skip on an eligible bit MUST raise ValueError!
    sw_b_skip = dict(sw_b)
    sw_b_skip[9] = {"status": "EXCEEDS_BYTE_CAP_AT_B"}
    with pytest.raises(ValueError, match="cannot be skipped"):
        evaluate_v3_sweep(512, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, sw_a, sw_b_skip)

    # 4. exact_correct=0 with conflicting acc=1.0 at A[2] MUST raise ValueError!
    sw_a_conf = dict(sw_a)
    sw_a_conf[2] = {
        "exact_correct": np.zeros(8, dtype=np.int64),
        "seed_ids": DECIDING_SEEDS,
        "acc": np.ones(8),
    }
    with pytest.raises(ValueError, match="conflicts with exact_correct"):
        evaluate_v3_sweep(512, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, sw_a_conf, sw_b)

    # 5. Two val seeds + six deciding seeds MUST raise ValueError!
    with pytest.raises(ValueError, match="DECIDING_SEEDS"):
        evaluate_v3_sweep(512, "C_mid", "C_mid", "D-best", "U", mixed_seeds, sw_a, sw_b)

    # 6. #6369 structural upper-bound scoring guard: C_small D-best Z_512 b=9 has max 511*4=2044!
    assert t3_structural_max_correct(512, "C_small", "D-best", 9) == 2044
    c_sm_d_2044 = {b: np.full(8, 2044 if b == 9 else (2048 if b > 9 else 0)) for b in V3_BIT_SWEEP}
    c_sm_u_12 = {b: np.full(8, 2048 if b >= 12 else 0) for b in V3_BIT_SWEEP}
    sw_d_2044 = _make_v3_sweep("C_small", "D-best", c_sm_d_2044)
    sw_u_12 = _make_v3_sweep("C_small", "U", c_sm_u_12)
    r_2044 = evaluate_v3_sweep(
        512, "C_small", "C_small", "D-best", "U", DECIDING_SEEDS, sw_d_2044, sw_u_12
    )
    assert r_2044["verdict"] == "WIN_A_FEWER_BITS"

    sw_d_2045 = dict(sw_d_2044)
    sw_d_2045[9] = {"exact_correct": {int(s): 2045 for s in DECIDING_SEEDS}}
    r_2045 = evaluate_v3_sweep(
        512, "C_small", "C_small", "D-best", "U", DECIDING_SEEDS, sw_d_2045, sw_u_12
    )
    assert r_2045["verdict"] == "INVALID_BYPASS_DETECTED"
    assert r_2045["structural_bound_violation"] is True

    # 7. #6370 anonymous array & reversed-row order guard + locked n / N_test=2048 boundary!
    a_b9 = np.array([2048] * 7 + [0])
    b_b9 = np.array([0] * 7 + [2048])
    a_9x7 = {
        b: (a_b9 if b == 9 else (np.full(8, 2048) if b >= 12 else np.zeros(8)))
        for b in V3_BIT_SWEEP
    }
    b_12x7 = {
        b: (b_b9 if b == 9 else (np.full(8, 2048) if b >= 12 else np.zeros(8)))
        for b in V3_BIT_SWEEP
    }
    sw_p_a = _make_v3_sweep("C_mid", "D-best", a_9x7)
    sw_p_b = _make_v3_sweep("C_mid", "U", b_12x7)
    assert (
        evaluate_v3_sweep(512, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, sw_p_a, sw_p_b)[
            "verdict"
        ]
        == "WIN_A_FEWER_BITS"
    )
    # Reversing anonymous B[9] array MUST raise ValueError (never silently flip verdict!).
    sw_anon = dict(sw_p_b)
    sw_anon[9] = {"exact_correct": np.array([2048] + [0] * 7, dtype=np.int64)}
    with pytest.raises(ValueError, match="anonymous exact_correct array forbidden"):
        evaluate_v3_sweep(512, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, sw_p_a, sw_anon)
    # Reversing explicit per-cell seed_ids MUST raise ValueError.
    sw_rev_id = dict(sw_p_b)
    sw_rev_id[9] = {
        "exact_correct": np.array([2048] + [0] * 7, dtype=np.int64),
        "seed_ids": tuple(reversed(DECIDING_SEEDS)),
    }
    with pytest.raises(ValueError, match="DECIDING_SEEDS"):
        evaluate_v3_sweep(512, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, sw_p_a, sw_rev_id)
    # Locked deciding boundary rejects n_test=512 and unregistered n=16!
    with pytest.raises(ValueError, match="N_test == 2048"):
        evaluate_v3_sweep(
            512, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, sw_p_a, sw_p_b, n_test=512
        )
    with pytest.raises(ValueError, match="n in"):
        evaluate_v3_sweep(16, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, sw_p_a, sw_p_b)


def test_v1_overall_v2_complete_and_v3_sweep_decisions() -> None:
    zeros = np.zeros(8)
    seen_ok = np.full(8, 5.0)
    r_good = np.array([1.2, 1.3, 1.1, 1.4, 1.2, 1.5, 1.3, 1.2])
    c_weak = np.array([12.0, 14.0, 11.5, 13.0, 12.5, 13.5, 12.0, 14.5])

    r_d = {16: {"p95": r_good, "zero_vec": zeros}, 64: {"p95": r_good, "zero_vec": zeros}}
    d_d = {16: {"p95": c_weak, "zero_vec": zeros}, 64: {"p95": c_weak, "zero_vec": zeros}}
    u_d = {16: {"p95": c_weak, "zero_vec": zeros}, 64: {"p95": c_weak, "zero_vec": zeros}}
    ov = evaluate_v1_overall("T1_SO2", DECIDING_SEEDS, r_d, d_d, u_d, seen_ok, seen_ok)
    assert ov["overall_verdict"] == "WIN"
    assert ov["joint_beat_seeds"] == 8

    r_split_16, r_split_64 = r_good.copy(), r_good.copy()
    r_split_16[0] = 20.0
    r_split_64[1] = 20.0
    ov_split = evaluate_v1_overall(
        "T1_SO2",
        DECIDING_SEEDS,
        {16: {"p95": r_split_16, "zero_vec": zeros}, 64: {"p95": r_split_64, "zero_vec": zeros}},
        d_d,
        u_d,
        seen_ok,
        seen_ok,
    )
    assert ov_split["joint_beat_seeds"] == 6
    assert ov_split["overall_verdict"] == "INCONCLUSIVE"

    assert evaluate_v1_cap_holm({"C_small": 0.04, "C_mid": 0.001, "C_large": 0.02}) == {
        "C_small": True,
        "C_mid": True,
        "C_large": True,
    }
    assert holm_bonferroni([0.02, 0.03, 0.04]) == [False, False, False]

    l_win = _make_v2_cells("T2_SU2", 3.0)
    u_lose = _make_v2_cells("T2_SU2", 18.0)
    r_ref = _make_v2_cells("T2_SU2", 1.0)
    v2_w = evaluate_v2_complete("T2_SU2", DECIDING_SEEDS, l_win, u_lose, r_cells=r_ref)
    assert v2_w["verdict"] == "WIN"
    assert v2_w["non_inferior_to_r_descriptive"] is True
    assert v2_w["v2_abs_miss_vs_r_descriptive"] is False

    l_miss = _make_v2_cells("T2_SU2", 15.0)
    v2_indep = evaluate_v2_complete("T2_SU2", DECIDING_SEEDS, l_miss, u_lose, r_cells=r_ref)
    assert v2_indep["verdict"] == "INCONCLUSIVE"
    assert v2_indep["v2_abs_miss_vs_r_descriptive"] is True

    all_l = {"L-bil": l_miss, "L-bil-n": l_miss, "L-mat-n": l_miss, "L-orth": l_win}
    v2_all = evaluate_v2_all_l("T2_SU2", DECIDING_SEEDS, "L-orth", all_l, u_lose, r_cells=r_ref)
    assert v2_all["primary_verdict"] == "WIN"
    assert v2_all["holm_4arm_secondary"]["L-orth"] is True

    # V3 complete manifest sweeps: below-floor stays INCONCLUSIVE_BELOW_FLOOR.
    low_a = _make_v3_sweep(
        "C_mid", "D-best", {b: np.full(8, 1126 if b >= 9 else 0) for b in V3_BIT_SWEEP}
    )
    low_b = _make_v3_sweep(
        "C_mid", "U", {b: np.full(8, 1024 if b >= 9 else 0) for b in V3_BIT_SWEEP}
    )
    assert (
        evaluate_v3_sweep(512, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, low_a, low_b)[
            "verdict"
        ]
        == "INCONCLUSIVE_BELOW_FLOOR"
    )

    # V3 fewer-bits win (D-best attains at b=6, U attains at b=16 on Z_64).
    sw_a = _make_v3_sweep(
        "C_mid",
        "D-best",
        {b: np.full(8, 2040 if b >= 6 else (2**b) * 32) for b in V3_BIT_SWEEP},
    )
    sw_b = _make_v3_sweep(
        "C_mid",
        "U",
        {b: np.full(8, 2040 if b >= 16 else min(1700, (2**b) * 32)) for b in V3_BIT_SWEEP},
    )
    res_v3 = evaluate_v3_sweep(64, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, sw_a, sw_b)
    assert res_v3["verdict"] == "WIN_A_FEWER_BITS"
    assert res_v3["a_summary"]["b_star_agg_7of8"] == 6
    assert res_v3["b_summary"]["b_star_agg_7of8"] == 16

    # Deterministic bypass at b=2 on Z_64 (129 > 4 * 32 = 128).
    sw_byp = dict(sw_a)
    sw_byp[2] = {"exact_correct": {int(s): 129 for s in DECIDING_SEEDS}}
    assert (
        evaluate_v3_sweep(64, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, sw_byp, sw_b)[
            "verdict"
        ]
        == "INVALID_BYPASS_DETECTED"
    )

    # Equal-bit 0.5pp win (2046 vs 2030 out of 2048 at b=6) and +/-0.25pp tie.
    hi_v = np.array([2046, 2045, 2047, 2046, 2045, 2046, 2047, 2046])
    lo_v = np.array([2030, 2031, 2030, 2029, 2030, 2031, 2030, 2030])
    tie_v = np.array([2045, 2045, 2046, 2045, 2045, 2046, 2046, 2045])
    hi_c = {b: (hi_v if b >= 6 else np.zeros(8)) for b in V3_BIT_SWEEP}
    lo_c = {b: (lo_v if b >= 6 else np.zeros(8)) for b in V3_BIT_SWEEP}
    tie_c = {b: (tie_v if b >= 6 else np.zeros(8)) for b in V3_BIT_SWEEP}
    sw_hi = _make_v3_sweep("C_mid", "D-best", hi_c)
    sw_lo = _make_v3_sweep("C_mid", "U", lo_c)
    sw_tie = _make_v3_sweep("C_mid", "U", tie_c)
    assert (
        evaluate_v3_sweep(64, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, sw_hi, sw_lo)[
            "verdict"
        ]
        == "WIN_A_EQUAL_B_ACC"
    )
    assert (
        evaluate_v3_sweep(64, "C_mid", "C_mid", "D-best", "U", DECIDING_SEEDS, sw_hi, sw_tie)[
            "verdict"
        ]
        == "TIE_EQUAL_STORAGE"
    )


def test_preflight_end_to_end() -> None:
    rep = run_preflight(seed=891701)
    assert rep["preflight_ok"] is True
    assert rep["coverage_exact_ok"] is True
    assert rep["t1_calibration"]["ok"] is True
    assert rep["t2_calibration"]["ok"] is True
    assert rep["t2_calibration"]["antipodal_invariant_ok"] is True
    assert rep["t3_calibration"]["ok"] is True
    assert rep["t1_t2_grid_audit"]["ok"] is True
    assert rep["t3_v3_grid_audit"]["ok"] is True
