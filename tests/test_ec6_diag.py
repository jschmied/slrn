"""Unit tests for I-034 (X4) CPU-only 4-part diagnostic (slrn/ec6_diag.py)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from slrn import ec6, ec6_diag


def test_train_family_only_guard_rejects_test_episode() -> None:
    rng = np.random.default_rng(891601)
    ep_test = ec6._gen_single_episode("d1_7of8", "Q8", rng, 0, {})
    with pytest.raises(ValueError, match="Non-train episode forbidden"):
        ec6_diag._assert_train_family_only([ep_test])


def test_part1_exact_rng_parity_with_ec6_train_model() -> None:
    """Verify Part 1b replay matches ec6.train_model_on_pool trace bit-for-bit."""
    pool, _ = ec6.generate_train_pool(891601, per_slice=ec6.SMOKE_POOL_PER_SLICE, group_only=False)
    m_ref = ec6.build_inducer("flat-mlp-inducer", 891601, "cpu")
    ref_logs: list[dict[str, object]] = []
    ec6.train_model_on_pool(
        m_ref,
        "flat-mlp-inducer",
        pool,
        891601,
        40,
        16,
        "cpu",
        lambda rec: ref_logs.append(rec),
    )

    rep, _ = ec6_diag.run_part1_replay(smoke=True)
    tr_list = rep["part1b_primary_seed_replay"]["flat-mlp-inducer"]["trace"]
    diag_trace = {r["step"]: r for r in tr_list}
    for rec in ref_logs:
        st = int(rec["step"])
        if st in diag_trace:
            assert diag_trace[st]["acc"] == rec["acc"]
            assert diag_trace[st]["loss"] == rec["loss"]


def test_ec6_diag_smoke_end_to_end_and_wiring_invariants() -> None:
    rep = ec6_diag.run_all_diagnostics(smoke=True)
    assert rep["schema"] == "slrn.ec6.diag.v1"
    assert rep["device"] == "cpu"
    assert rep["data_scope"] == "train_family_only"
    assert rep["capability_verdict_claimed"] is False
    assert rep["rerun_clearance_claimed"] is False

    # Part 1: exact streams + 5 neural arms replayed.
    assert "891601:full" in rep["part1_replay"]["part1a_streams"]
    assert "891601:group_only" in rep["part1_replay"]["part1a_streams"]
    for arm in ec6.NEURAL_ARMS:
        fin = rep["part1_replay"]["part1b_primary_seed_replay"][arm]["final"]
        assert len(fin["argmax_counts"]) == 9
        assert sum(fin["argmax_counts"]) == 16
        assert sum(fin["confusion_2x2"].values()) == 16

    # Part 2: all 4 core arms have 2a/2b/2c train + fresh train-family metrics.
    for arm in ec6_diag.CORE_NEURAL_ARMS:
        a = rep["part2_overfit"]["arms"][arm]
        assert "train" in a["part2a_tiny16_fixed"]
        assert "fresh_train_family" in a["part2b_frozen256_fixed"]
        assert "fresh_train_family" in a["part2c_256_relabel_enabled"]

    # Part 3: d1_7of8 100% determinate (zero abstain), 3b continues past 3a/1b, 3c separate.
    p3a = rep["part3_curves"]["part3a_d1_7of8_plain_ce"]
    assert p3a["pool_target_counts"][ec6.ABSTAIN_CLASS] == 0
    assert p3a["loss_type"] == "plain_ce_no_reweighting"
    p3b = rep["part3_curves"]["part3b_exact_continuation_original_recipe"]
    assert p3b["start_step"] == 40
    assert p3b["end_step"] == 80
    p3c = rep["part3_curves"]["part3c_mixed_inverse_prior_reweight_separate"]
    assert p3c["class_weights"][-1] == 0.25

    # Part 4: strict wiring invariants, SetEncoder order invariance, masked-padding neg ctrl.
    p4 = rep["part4_wiring"]
    assert p4["wiring_invariants_ok"] is True
    for arm in ec6_diag.CORE_NEURAL_ARMS:
        for snap in ("init", "post_overfit_256", "post_4k_replay"):
            s = p4["arms"][arm][snap]
            assert s["masked_padding_neg_ctrl_max_logit_diff"] < 1e-4
            assert s["grad_norm_masked_padding"] < 1e-6
            assert s["grad_norm_valid_obs"] > 0.0
            assert s["matched_pair_target_diff_rate"] == 1.0
            if arm == "set-inducer":
                assert s["expected_order_invariant"] is True
                assert s["permute_valid_max_logit_diff"] < 1e-4
            else:
                assert s["expected_order_invariant"] is False
                assert s["permute_valid_max_logit_diff"] > 0.0
