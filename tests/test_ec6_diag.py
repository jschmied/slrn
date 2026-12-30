"""Unit tests for I-034 (X4) CPU-only 4-part diagnostic (slrn/ec6_diag.py)."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest

from slrn import ec6, ec6_diag


def test_train_family_only_guard_uses_synthetic_invalid_tag() -> None:
    """Never sample held-out episodes; test guard via synthetic invalid family tag (#6378)."""
    rng = np.random.default_rng(891601)
    ep_train = ec6._gen_single_episode("d1_7of8", "train", rng, 0, {})
    ec6_diag._assert_train_family_only([ep_train])
    ep_bad = replace(ep_train, family="synthetic_invalid")
    with pytest.raises(ValueError, match="Non-train episode forbidden"):
        ec6_diag._assert_train_family_only([ep_bad])


def test_full_mode_fresh_check_exact_512_sizes_and_stratified_64_probes() -> None:
    """Verify exact 512 check sets and 6-slice stratified 64 wiring probes (#6377, #6378)."""
    mix_eps, mix_enc, mix_counts = ec6_diag._build_fresh_train_check(
        ec6_diag.DIAG_CHECK_SEED, smoke=False, slice_only=None
    )
    assert len(mix_eps) == 512
    assert sum(mix_counts.values()) == 512
    assert all(mix_counts[s] > 0 for s in ec6.SLICES_TRAIN)

    probe_eps = ec6_diag._select_balanced_subset(mix_eps, target_n=64)
    p_counts = {s: sum(1 for e in probe_eps if e.slice_name == s) for s in ec6.SLICES_TRAIN}
    assert sum(p_counts.values()) == 64
    assert all(p_counts[s] >= 10 for s in ec6.SLICES_TRAIN)
    _, om, _, _ = ec6.encode_episodes(probe_eps)
    assert int(np.sum(~om)) > 0

    d1_eps, d1_enc, d1_counts = ec6_diag._build_fresh_train_check(
        ec6_diag.DIAG_CHECK_SEED + 1, smoke=False, slice_only="d1_7of8"
    )
    assert len(d1_eps) == 512
    assert d1_counts == {"d1_7of8": 512}
    sym_counts = np.bincount(d1_enc[3], minlength=ec6.N_STATES + 1).tolist()
    assert sym_counts[:8] == [64] * 8
    assert sym_counts[8] == 0


def test_wiring_gate_failing_regressions() -> None:
    """Verify 5e-5 drift, 5e-7 pad grad, unchanged pairs, NaN, and 0 padding all fail (#6377)."""
    good = {
        "masked_padding_slots": 100,
        "permute_valid_max_logit_diff": 0.0,
        "permute_valid_mean_logit_diff": 0.0,
        "zero_outputs_max_logit_diff": 0.5,
        "zero_outputs_mean_logit_diff": 0.1,
        "zero_outputs_argmax_flip_rate": 0.2,
        "swap_values_max_logit_diff": 0.4,
        "swap_values_mean_logit_diff": 0.1,
        "swap_values_argmax_flip_rate": 0.2,
        "masked_padding_neg_ctrl_max_logit_diff": 1e-7,
        "grad_norm_valid_obs": 0.5,
        "grad_norm_masked_padding": 0.0,
        "matched_pair_target_diff_rate": 1.0,
        "matched_pair_max_logit_diff": 0.3,
        "matched_pair_mean_logit_diff": 0.1,
        "matched_pair_argmax_flip_rate": 0.5,
    }
    assert ec6_diag.check_wiring_gate("set-inducer", good) == (True, [])

    # 5e-5 logit drift fails (< 1e-5 locked).
    bad_drift = dict(good, masked_padding_neg_ctrl_max_logit_diff=5e-5)
    ok, fails = ec6_diag.check_wiring_gate("set-inducer", bad_drift)
    assert ok is False and "masked_padding_logit_drift" in fails

    # 5e-7 pad grad fails (exact 0.0 locked).
    bad_grad = dict(good, grad_norm_masked_padding=5e-7)
    ok, fails = ec6_diag.check_wiring_gate("transformer-inducer", bad_grad)
    assert ok is False and "masked_padding_nonzero_grad" in fails

    # Unchanged matched pair targets fail (100% locked).
    bad_pair = dict(good, matched_pair_target_diff_rate=0.5)
    ok, fails = ec6_diag.check_wiring_gate("gru-inducer", bad_pair)
    assert ok is False and "matched_pair_targets_not_100pct_changed" in fails

    # NaN logit drift fails.
    bad_nan = dict(good, masked_padding_neg_ctrl_max_logit_diff=math.nan)
    ok, fails = ec6_diag.check_wiring_gate("set-inducer", bad_nan)
    assert ok is False and "non_finite:masked_padding_neg_ctrl_max_logit_diff" in fails

    # Set-inducer permutation drift 5e-5 fails.
    bad_perm = dict(good, permute_valid_max_logit_diff=5e-5)
    ok, fails = ec6_diag.check_wiring_gate("set-inducer", bad_perm)
    assert ok is False and "set_inducer_not_order_invariant" in fails

    # Zero masked padding slots fails.
    bad_pad0 = dict(good, masked_padding_slots=0)
    ok, fails = ec6_diag.check_wiring_gate("flat-mlp-inducer", bad_pad0)
    assert ok is False and "no_masked_padding_slots" in fails


def test_historical_trace_validation_rejects_missing_dup_nonfinite_and_digest(
    tmp_path: Path,
) -> None:
    """Reject missing arms/steps, lone step 1, duplicates, non-finite, and digest mismatch."""
    exp_steps = (1, 20, 40)
    seeds = (891601,)
    streams = {
        "891601:full": {"steps": [{"step": s, "abstain_share": 0.375} for s in exp_steps]},
        "891601:group_only": {"steps": [{"step": s, "abstain_share": 0.375} for s in exp_steps]},
    }
    digests = {(891601, False): "dig_full", (891601, True): "dig_grp"}

    cell = tmp_path / "ec6-x4-891601-B6b-B"
    cell.mkdir()
    (cell / "report.json").write_text(
        json.dumps(
            {"train_pool_digest": "dig_full", "train_pool_group_only_digest": "dig_grp"}
        )
    )
    for arm in ec6.NEURAL_ARMS:
        slug = arm.replace("-", "_")
        lines = [json.dumps({"step": s, "acc": 0.375, "loss": 2.0}) for s in exp_steps]
        (cell / f"{slug}_trace.jsonl").write_text("\n".join(lines) + "\n")

    ok_res = ec6_diag.validate_historical_traces(tmp_path, streams, digests, seeds, exp_steps)
    assert ok_res["n_traces_checked"] == 5
    assert ok_res["n_rows_checked"] == 15
    assert ok_res["all_pool_digests_matched"] is True
    assert ok_res["max_abs_diff_vs_abstain_share"] == 0.0

    # Pool digest mismatch is reported explicitly.
    bad_dig = {(891601, False): "wrong_dig", (891601, True): "dig_grp"}
    mis_res = ec6_diag.validate_historical_traces(tmp_path, streams, bad_dig, seeds, exp_steps)
    assert mis_res["all_pool_digests_matched"] is False
    assert mis_res["pool_digest_mismatches"] == ["891601:full"]

    # Lone step 1 fixture MUST raise ValueError.
    tr_p = cell / "set_inducer_trace.jsonl"
    tr_p.write_text(json.dumps({"step": 1, "acc": 0.375, "loss": 2.0}) + "\n")
    with pytest.raises(ValueError, match="step set mismatch"):
        ec6_diag.validate_historical_traces(tmp_path, streams, digests, seeds, exp_steps)

    # Duplicate step MUST raise ValueError.
    dup_lines = [json.dumps({"step": 1, "acc": 0.3, "loss": 2.0})] * 2
    tr_p.write_text("\n".join(dup_lines) + "\n")
    with pytest.raises(ValueError, match="duplicate step"):
        ec6_diag.validate_historical_traces(tmp_path, streams, digests, seeds, exp_steps)

    # Non-finite value MUST raise ValueError.
    nan_lines = [json.dumps({"step": s, "acc": float("nan"), "loss": 2.0}) for s in exp_steps]
    tr_p.write_text("\n".join(nan_lines) + "\n")
    with pytest.raises(ValueError, match="non-finite"):
        ec6_diag.validate_historical_traces(tmp_path, streams, digests, seeds, exp_steps)

    # Non-int float / bool step MUST raise ValueError (#6392).
    flt_lines = [
        json.dumps({"step": float(s) + 0.5, "acc": 0.375, "loss": 2.0}) for s in exp_steps
    ]
    tr_p.write_text("\n".join(flt_lines) + "\n")
    with pytest.raises(ValueError, match="step must be int"):
        ec6_diag.validate_historical_traces(tmp_path, streams, digests, seeds, exp_steps)

    bool_lines = [json.dumps({"step": True, "acc": 0.375, "loss": 2.0})]
    tr_p.write_text("\n".join(bool_lines) + "\n")
    with pytest.raises(ValueError, match="step must be int"):
        ec6_diag.validate_historical_traces(tmp_path, streams, digests, seeds, exp_steps)

    # Missing arm trace file MUST raise ValueError.
    tr_p.unlink()
    with pytest.raises(ValueError, match="Missing historical trace file"):
        ec6_diag.validate_historical_traces(tmp_path, streams, digests, seeds, exp_steps)


def test_part1_exact_rng_parity_and_smoke_end_to_end(tmp_path: Path) -> None:
    """Verify exact RNG parity, smoke end-to-end, and CLI retains report on failure."""
    pool, _ = ec6.generate_train_pool(891601, per_slice=ec6.SMOKE_POOL_PER_SLICE, group_only=False)
    m_ref = ec6.build_inducer("flat-mlp-inducer", 891601, "cpu")
    ref_logs: list[dict[str, object]] = []
    ec6.train_model_on_pool(
        m_ref, "flat-mlp-inducer", pool, 891601, 40, 16, "cpu", lambda rec: ref_logs.append(rec)
    )

    rep = ec6_diag.run_all_diagnostics(smoke=True)
    assert rep["schema"] == "slrn.ec6.diag.v2"
    assert rep["diag_ok"] is True
    assert rep["data_scope"] == "train_only_episode_sampling"
    assert rep["part1_replay"]["replay_mode"] == "replay_only_smoke"
    assert rep["capability_verdict_claimed"] is False
    assert rep["rerun_clearance_claimed"] is False

    tr_list = rep["part1_replay"]["part1b_primary_seed_replay"]["flat-mlp-inducer"]["trace"]
    diag_trace = {r["step"]: r for r in tr_list}
    for rec in ref_logs:
        st = int(rec["step"])
        if st in diag_trace:
            assert diag_trace[st]["acc"] == rec["acc"]
            assert diag_trace[st]["loss"] == rec["loss"]

    assert rep["part2_overfit"]["paired_2b_2c_index_stream"] is True
    assert rep["part3_curves"]["checkpoint_timing"] == "post_completed_update"
    assert rep["part3_curves"]["part3a_d1_7of8_plain_ce"]["pool_target_counts"][8] == 0

    p4 = rep["part4_wiring"]
    assert p4["wiring_invariants_ok"] is True
    assert all(p4["probe_slice_counts"][s] >= 2 for s in ec6.SLICES_TRAIN)
    assert p4["probe_masked_padding_slots"] > 0
    for arm in ec6_diag.CORE_NEURAL_ARMS:
        for snap in ("init", "post_overfit_256", "post_4k_replay"):
            s = p4["arms"][arm][snap]
            assert s["gate_ok"] is True
            assert s["masked_padding_neg_ctrl_max_logit_diff"] < 1e-5
            assert s["grad_norm_masked_padding"] == 0.0
            if arm == "set-inducer":
                assert s["permute_valid_max_logit_diff"] < 1e-5
            else:
                assert s["permute_valid_max_logit_diff"] > 0.0

    # Full mode without --trace-root or --replay-only MUST raise ValueError.
    with pytest.raises(ValueError, match="--trace-root"):
        ec6_diag.run_all_diagnostics(smoke=False)

    # CLI exits non-zero when diag_ok=False while retaining the written report (#6377, #6445).
    out_p = tmp_path / "fail_report.json"
    orig_fn = ec6_diag.run_all_diagnostics

    def _fake_fail(**kw: object) -> dict[str, object]:
        bad_rep: dict[str, object] = {"diag_ok": False, "schema": "test"}
        ec6_diag._write_report_atomic(kw.get("out_path"), bad_rep)  # type: ignore[arg-type]
        return bad_rep

    try:
        ec6_diag.run_all_diagnostics = _fake_fail  # type: ignore[assignment]
        with pytest.raises(SystemExit) as exc:
            ec6_diag.main(["--smoke", "--out", str(out_p)])
        assert exc.value.code == 1
        assert json.loads(out_p.read_text())["diag_ok"] is False
    finally:
        ec6_diag.run_all_diagnostics = orig_fn


def test_partial_report_checkpointing_and_stderr_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify atomic per-part/sub-part flushes to --out and progress lines on stderr (#6441)."""
    out_p = tmp_path / "diag_partial.json"
    flushes: list[tuple[str, list[str], bool]] = []
    orig_write = ec6_diag._write_report_atomic

    def _spy_write(path: Path | None, rep: dict[str, object]) -> None:
        orig_write(path, rep)
        if path is not None and path.is_file():
            loaded = json.loads(path.read_text())
            flushes.append(
                (
                    str(loaded["status"]),
                    list(loaded["completed_parts"]),
                    loaded["part3_curves"] is not None,
                )
            )

    monkeypatch.setattr(ec6_diag, "_write_report_atomic", _spy_write)
    ec6_diag.main(["--smoke", "--out", str(out_p)])
    err = capsys.readouterr().err
    rep = json.loads(out_p.read_text())

    assert rep["status"] == "completed"
    assert rep["completed_parts"] == [
        "part1_replay",
        "part2_overfit",
        "part4_wiring",
        "part3_curves",
    ]
    assert not out_p.with_name(out_p.name + ".tmp").exists()
    # Expect exactly 7 atomic flushes via main() (no redundant 8th write, #6445):
    # part1, part2, part4, part3a, part3b, part3c, final completed.
    assert len(flushes) == 7
    assert flushes[0] == ("in_progress", ["part1_replay"], False)
    assert flushes[1] == ("in_progress", ["part1_replay", "part2_overfit"], False)
    assert flushes[2] == ("in_progress", ["part1_replay", "part2_overfit", "part4_wiring"], False)
    assert flushes[3][0] == "in_progress" and flushes[3][2] is True
    assert flushes[-1] == (
        "completed",
        ["part1_replay", "part2_overfit", "part4_wiring", "part3_curves"],
        True,
    )
    for tag in (
        "part1_replay done",
        "part2_overfit done",
        "part4_wiring done",
        "part3a_d1_7of8_plain_ce done",
        "part3b_exact_continuation_original_recipe done",
        "part3c_mixed_inverse_prior_reweight_separate done",
        "part3_curves done",
    ):
        assert tag in err
