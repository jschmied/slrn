"""Unit tests for Exp E-C Phase E (I-035 / X5) PyTorch models, runner, and verifier."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from slrn import ec7_models as mod
from slrn import ec7_preflight as pre
from slrn import ec7_run as run


def test_all_1008_pytorch_models_exact_param_and_byte_parity() -> None:
    res = mod.verify_all_1008_model_parity()
    assert res["checked_models"] == 1008
    assert res["mismatches"] == []
    assert res["all_exact_parity"] is True


def test_t2_validation_split_isolation_and_control_samplers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for #6397: val evaluation must NEVER draw from test partitions."""
    rng = np.random.default_rng(891791)
    for split, cls_id in (("train", 0), ("val", 1), ("test", 2)):
        g_nc, h_nc, seps = pre.sample_t2_noncomm_pairs(
            rng, n_pairs=64, min_so3_deg=45.0, split=split
        )
        assert np.all(pre.classify_t2_quat(g_nc) == cls_id)
        assert np.all(pre.classify_t2_quat(h_nc) == cls_id)
        assert float(np.min(seps)) >= 45.0

        g_sa, h_sa = pre.sample_t2_same_axis_pairs(rng, n_pairs=64, split=split)
        assert np.all(pre.classify_t2_quat(g_sa) == cls_id)
        assert np.all(pre.classify_t2_quat(h_sa) == cls_id)
        sa_err = float(
            np.max(pre.so3_angle_deg(pre.quat_mul(g_sa, h_sa), pre.quat_mul(h_sa, g_sa)))
        )
        assert sa_err < 1e-10

    # Spy on T1/T2/T3 samplers and FAIL immediately if split == "test" is ever called during val!
    orig_t1 = pre.sample_t1_ops
    orig_t2 = pre.sample_t2_ops
    orig_t3 = pre.sample_t3_balanced_test
    test_draws = {"t1": 0, "t2": 0, "t3": 0}

    def _guard_t1(r: np.random.Generator, split: str, shape: tuple[int, ...]) -> np.ndarray:
        if split == "test":
            test_draws["t1"] += int(np.prod(shape))
            raise AssertionError("Validation leaked into T1 test sampler!")
        return orig_t1(r, split, shape)

    def _guard_t2(
        r: np.random.Generator, split: str, shape: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        if split == "test":
            test_draws["t2"] += int(np.prod(shape))
            raise AssertionError("Validation leaked into T2 test sampler!")
        return orig_t2(r, split, shape)

    def _guard_t3(*args: Any, **kwargs: Any) -> Any:
        test_draws["t3"] += 1
        raise AssertionError("Validation leaked into T3 test sampler!")

    monkeypatch.setattr(pre, "sample_t1_ops", _guard_t1)
    monkeypatch.setattr(pre, "sample_t2_ops", _guard_t2)
    monkeypatch.setattr(pre, "sample_t3_balanced_test", _guard_t3)

    arch = pre.locked_t1_t2_arch_specs()["C_mid"]["L-orth"][0]
    m1 = mod.build_ec7_model("L-orth", "T1_SO2", arch, seed=891791)
    ev1 = run.evaluate_t1_model(
        m1, 891791, eval_split="val", device="cpu", n_eval=32, n_v2_ctrl=16, include_v2=True
    )
    assert ev1["eval_split"] == "val" and ev1["nonfinite_detected"] is False
    assert len(ev1["drift_vs_restart"]["d16"]["step_p95_deg"]) == 16

    m2 = mod.build_ec7_model("L-orth", "T2_SU2", arch, seed=891791)
    ev2 = run.evaluate_t2_model(
        m2, 891791, eval_split="val", device="cpu", n_eval=32, n_v2_ctrl=16, include_v2=True
    )
    assert ev2["eval_split"] == "val" and ev2["nonfinite_detected"] is False
    assert len(ev2["drift_vs_restart"]["d16"]["SU2_step_p95_deg"]) == 16

    _, u_archs = pre.t3_v3_arch_specs("C_mid", "U", 9)
    m3 = mod.build_ec7_model("U", "T3_Z64", u_archs[0], seed=891791)
    ev3 = run.evaluate_t3_model(
        m3, 64, 9, 891791, depth=64, eval_split="val", device="cpu", n_eval=128
    )
    assert ev3["eval_split"] == "val" and ev3["nonfinite_detected"] is False
    assert test_draws == {"t1": 0, "t2": 0, "t3": 0}


def test_ste_bit_exact_cardinality_and_u_step_reachability() -> None:
    """Regression for #6398: bit-exact STE cardinality, identity grad, and U Z512 b=9 reach."""
    # 1. R-q S^1: 16,384 evenly spaced inputs -> exact 4, 8, 64, 512 distinct rows (zero residue).
    angles = torch.linspace(0.0, 2.0 * math.pi, steps=16385, dtype=torch.float32)[:-1]
    u_circle = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
    for b in (2, 3, 6, 9):
        _, archs = pre.t3_v3_arch_specs("C_small", "R-q", b)
        m = mod.build_ec7_model("R-q", "T3_Z512", archs[0], seed=891701)
        out = m._restrict_state(u_circle)
        assert int(torch.unique(out, dim=0).shape[0]) == (1 << b)
        # Verify exact bit-for-bit equality within bin 0 (angles near 0).
        near_zero = torch.linspace(-0.05 / (1 << b), 0.05 / (1 << b), steps=32, dtype=torch.float32)
        u_bin0 = torch.stack([torch.cos(near_zero), torch.sin(near_zero)], dim=-1)
        q_bin0 = m._restrict_state(u_bin0)
        assert int(torch.unique(q_bin0, dim=0).shape[0]) == 1

    # 2. Verify identity straight-through gradients across all STE quantizers.
    x = torch.tensor([[0.3, -0.7], [-0.4, 0.9]], dtype=torch.float32, requires_grad=True)
    y_unif = mod._ste_uniform_quant(x, 3, -1.0, 1.0)
    y_unif.sum().backward()
    assert x.grad is not None and torch.allclose(x.grad, torch.ones_like(x))

    x2 = torch.tensor([[0.6, 0.8], [-0.8, 0.6]], dtype=torch.float32, requires_grad=True)
    y_ang = mod._ste_angle_quant_s1(x2, 3)
    y_ang.sum().backward()
    assert x2.grad is not None and torch.allclose(x2.grad, torch.ones_like(x2))

    # 3. Nominal bits vs achievable fp32 resolution metadata.
    assert mod.rq_resolution_info("T3_Z512", 9)["exact_grid_representable_in_fp32"] is True
    assert mod.rq_resolution_info("T3_Z512", 32)["exact_grid_representable_in_fp32"] is False
    assert mod.rq_resolution_info("T3_Z512", 64)["exact_grid_representable_in_fp32"] is False
    assert mod.rq_resolution_info("T2_SU2", 48)["exact_grid_representable_in_fp32"] is True

    # 4. Full STE + U step_state reachability audit across ALL 10 T3 layouts (incl. Z512 b=9).
    audit = run.audit_persistent_state_quantizers()
    assert audit["all_ok"] is True
    assert audit["u_step_reachability"]["9"]["reached_levels_per_dim"] == 8
    assert audit["u_step_reachability"]["9"]["ok"] is True


def test_nonfinite_rejection_unrounded_t3_ranking_and_zero_vec_grid() -> None:
    """Regression for #6400: NaN invalidation, unrounded T3 ties, all-zero-vec rejection."""
    # 1. Model emitting all NaNs on T3 MUST NOT score 256/2048; must return nonfinite_detected!
    z8 = pre.get_canonical_z8_splits()
    _, archs = pre.t3_v3_arch_specs("C_small", "U", 3)
    m_nan = mod.build_ec7_model("U", "T3_Z8", archs[0], seed=891701)
    with torch.no_grad():
        for p in m_nan.parameters():
            p.fill_(float("nan"))
    ev_nan = run.evaluate_t3_model(
        m_nan, 8, 3, 891701, depth=64, eval_split="test", device="cpu", n_eval=64, z8_canonical=z8
    )
    assert ev_nan["nonfinite_detected"] is True
    assert ev_nan["exact_correct"] is None
    assert ev_nan["bce_loss"] is None
    with pytest.raises(ValueError, match="non-finite"):
        run._int_from_bit_logits(np.full((4, 3), np.nan))

    # V3 sweep with a recorded non-finite cell MUST return INVALID_NONFINITE.
    man_u = pre.expected_t3_bit_manifest("C_mid", "U")
    sw_ok = {
        b: (
            {"status": man_u["excluded_bits"][b]}
            if b in man_u["excluded_bits"]
            else {
                "exact_correct": [2048 if b >= 3 else 0] * 8,
                "seed_ids": list(pre.DECIDING_SEEDS),
            }
        )
        for b in pre.V3_BIT_SWEEP
    }
    sw_nf = dict(sw_ok)
    sw_nf[3] = {
        "status": "INVALID_NONFINITE",
        "nonfinite_detected": True,
        "nonfinite_seeds": [891701],
    }
    v_nf = pre.evaluate_v3_sweep(8, "C_mid", "C_mid", "U", "U", pre.DECIDING_SEEDS, sw_nf, sw_ok)
    assert v_nf["verdict"] == "INVALID_NONFINITE"

    # 2. Exact #6400 unrounded tie reproducer: (2028, 2030) and (2029, 2029) at N=2048 tie exactly!
    t3_tie_cands = [
        {
            "arch_id": "a2",
            "lr": 1e-3,
            "model_bytes": 1200,
            "val_exact_correct_per_seed": [2029, 2029],
            "val_n_eval_per_seed": [2048, 2048],
            "val_mean_bce_loss": 0.042,
            "nonfinite_detected": False,
        },
        {
            "arch_id": "a1",
            "lr": 3e-3,
            "model_bytes": 1500,
            "val_exact_correct_per_seed": [2028, 2030],
            "val_n_eval_per_seed": [2048, 2048],
            "val_mean_bce_loss": 0.041,  # Lower BCE MUST win exact count tie!
            "nonfinite_detected": False,
        },
    ]
    assert run.select_best_t3_config(t3_tie_cands)["arch_id"] == "a1"

    # 3. All-zero-vector continuous grid MUST raise ValueError (not select a broken candidate).
    bad_cont = [
        {
            "arch_id": "a1",
            "lr": 1e-3,
            "model_bytes": 900,
            "max_zero_vec_rate": 0.01,
            "val_mean_p95_d16_d64": 1.0,
            "val_median_d64": 0.5,
            "nonfinite_detected": False,
        },
        {
            "arch_id": "a2",
            "lr": 3e-3,
            "model_bytes": 1000,
            "max_zero_vec_rate": 0.5,
            "val_mean_p95_d16_d64": 2.0,
            "val_median_d64": 1.0,
            "nonfinite_detected": False,
        },
    ]
    with pytest.raises(ValueError, match="ineligible"):
        run.select_best_cont_config(bad_cont)

    # All-nonfinite T3 grid MUST raise ValueError.
    with pytest.raises(ValueError, match="diverged"):
        run.select_best_t3_config(
            [{"arch_id": "a1", "lr": 1e-3, "model_bytes": 1000, "nonfinite_detected": True}]
        )


def test_deserialize_v3_sweep_and_strict_json_duplicate_guards(tmp_path: Path) -> None:
    raw_arr = {
        str(b): {
            "exact_correct": [2048 if b >= 9 else 0] * 8,
            "seed_ids": list(pre.DECIDING_SEEDS),
        }
        for b in pre.V3_BIT_SWEEP
    }
    rt_arr = pre.deserialize_v3_sweep(json.loads(json.dumps(raw_arr)))
    v = pre.evaluate_v3_sweep(
        512, "C_mid", "C_mid", "D-best", "U", pre.DECIDING_SEEDS, rt_arr, rt_arr
    )
    assert v["verdict"] == "TIE_EQUAL_STORAGE"

    with pytest.raises(ValueError, match="Duplicate bit key"):
        pre.deserialize_v3_sweep({2: {"status": "AUDITED"}, "2": {"status": "AUDITED"}})
    with pytest.raises(ValueError, match="Non-canonical"):
        pre.deserialize_v3_sweep({"02": {"status": "AUDITED"}})
    with pytest.raises(ValueError, match="Duplicate seed key"):
        pre.deserialize_v3_sweep({2: {"exact_correct": {891701: 0, "891701": 0}}})
    with pytest.raises(ValueError, match="Boolean"):
        pre.deserialize_v3_sweep({True: {"status": "AUDITED"}})

    dup_p = tmp_path / "dup.json"
    dup_p.write_text('{"a": 1, "a": 2}\n')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        run.load_json_strict(dup_p)


def test_calibrate_cpu_and_project_smoke() -> None:
    cal = run.cmd_calibrate_cpu(seed=891701)
    assert cal["calibration_ok"] is True
    assert cal["preflight_ok"] is True
    assert cal["model_parity"]["all_exact_parity"] is True
    assert cal["ste_quantizer_audit"]["all_ok"] is True
    assert cal["t3_physical_pigeonhole_ok"] is True
    assert cal["json_roundtrip_ok"] is True
    assert cal["smoke_t1"]["R"]["d4_traj_len"] == 4
    assert cal["smoke_t2"]["R"]["d4_traj_len"] == 4

    proj = run.cmd_project(device="cpu", bench_steps=2, eval_bench_n=32)
    assert set(proj["per_cap_continuous"].keys()) == {"C_small", "C_mid", "C_large"}
    assert set(proj["per_cap_t3_v3"].keys()) == {"C_small", "C_mid", "C_large"}
    assert proj["t3_eval_bench_n"] == 512
    assert "representative a3" in proj["projection_scope"]
    assert "excludes checkpoint disk I/O" in proj["projection_scope"]
    assert "R" in proj["per_cap_t3_v3"]["C_mid"]["t3_z512_ms_per_step"]
    mem_u = proj["per_cap_continuous"]["C_mid"]["t2_memory_breakdown"]["U"]
    assert mem_u["param_bytes"] > 0 and mem_u["optimizer_state_bytes"] > 0
    assert "cuda_baseline_bytes" in mem_u and "peak_cuda_delta_bytes" in mem_u
    assert proj["projected_minutes"]["total_all_stages_incl_eval_verify_min"] > 0.0


def test_hardened_verifier_replay_and_tamper_attacks(tmp_path: Path) -> None:
    """Regressions for #6399: scope-derived inventory, ckpt replay, refuse overwrite."""
    # 1. Empty manifest / unknown stage MUST fail.
    empty_dir = tmp_path / "empty_man"
    empty_dir.mkdir()
    (empty_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "slrn.ec7.stage_manifest.v2",
                "stage_type": "continuous",
                "cap": "C_mid",
                "tasks": [],
                "smoke": False,
                "code_hashes": run._code_hashes(),
                "files": {},
                "verdicts": {},
            }
        )
    )
    with pytest.raises(ValueError):
        run.cmd_verify(empty_dir)

    unk_dir = tmp_path / "unk_stage"
    unk_dir.mkdir()
    (unk_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "slrn.ec7.stage_manifest.v2",
                "stage_type": "bogus",
                "code_hashes": run._code_hashes(),
                "files": {"a": "b"},
                "verdicts": {"a": "b"},
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown stage_type"):
        run.cmd_verify(unk_dir)

    # 2. Continuous T2 smoke + strict offline checkpoint-replay verify (72 ckpts + 1 json).
    cont_dir = tmp_path / "cont_t2_smoke"
    man_c = run.run_cont_stage(cont_dir, "C_mid", tasks=("T2_SU2",), device="cpu", smoke=True)
    assert man_c["stage_type"] == "continuous"
    ver_c = run.cmd_verify(cont_dir)
    assert ver_c["verify_ok"] is True
    assert ver_c["verified_files"] == 73
    assert ver_c["replayed_checkpoints"] == 72

    # Refusing existing non-empty run outputs (#6399).
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run.run_cont_stage(cont_dir, "C_mid", tasks=("T2_SU2",), device="cpu", smoke=True)

    # Attack A (#6399 exact reproducer): delete all 72 ckpts, flip smoke->full,
    # replace U seed_ids with 8 copies of val seed 891791, drop train_metas, re-seal SHA.
    atk_dir = tmp_path / "atk_cont"
    atk_dir.mkdir()
    t2_json_orig = (cont_dir / "cont_C_mid_T2_SU2.json").read_text()
    t2_obj = json.loads(t2_json_orig)
    t2_obj["deciding"]["U"]["seed_ids"] = [891791] * 8
    t2_obj["deciding"]["U"]["train_metas"] = []
    del t2_obj["val_selected"]["U"]
    (atk_dir / "cont_C_mid_T2_SU2.json").write_text(json.dumps(t2_obj, indent=2, sort_keys=True))
    m_atk = json.loads((cont_dir / "manifest.json").read_text())
    m_atk["smoke"] = False
    m_atk["files"] = {
        "cont_C_mid_T2_SU2.json": run._sha256_file(atk_dir / "cont_C_mid_T2_SU2.json")
    }
    (atk_dir / "manifest.json").write_text(json.dumps(m_atk, indent=2, sort_keys=True))
    with pytest.raises(ValueError):
        run.cmd_verify(atk_dir)

    # Attack B: keep all 72 ckpts, tamper ONLY one saved p95 score + re-seal SHA -> replay catches!
    t2_path = cont_dir / "cont_C_mid_T2_SU2.json"
    man_path = cont_dir / "manifest.json"
    orig_man_txt = man_path.read_text()
    tampered = json.loads(t2_json_orig)
    tampered["deciding"]["R"]["seed_evals"][0]["grid"]["unseen-all"]["d64"]["SU2"]["p95_deg"] = 0.01
    t2_path.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n")
    m_tam = json.loads(orig_man_txt)
    m_tam["files"]["cont_C_mid_T2_SU2.json"] = run._sha256_file(t2_path)
    man_path.write_text(json.dumps(m_tam, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="float mismatch"):
        run.cmd_verify(cont_dir)
    # Restore cleanly.
    t2_path.write_text(t2_json_orig)
    man_path.write_text(orig_man_txt)
    assert run.cmd_verify(cont_dir)["verify_ok"] is True

    # 3. T3 V3 Z_8 smoke + checkpoint-replay verify across d in {4, 16, 64} (N_test=2048).
    t3_dir = tmp_path / "t3_z8_smoke"
    man_t3 = run.run_t3_v3_stage(t3_dir, "C_small", moduli=(8,), device="cpu", smoke=True)
    assert man_t3["stage_type"] == "t3_v3"
    ver_t3 = run.cmd_verify(t3_dir)
    assert ver_t3["verify_ok"] is True
    assert ver_t3["replayed_checkpoints"] > 0

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run.run_t3_v3_stage(t3_dir, "C_small", moduli=(8,), device="cpu", smoke=True)

    # Tamper a d64 exact_correct count + re-seal SHA -> checkpoint replay MUST reject!
    z8_path = t3_dir / "t3_C_small_Z8.json"
    z8_obj = json.loads(z8_path.read_text())
    cur = z8_obj["deciding_evidence"]["U"]["3"]["seed_evals"][0]["depths"]["d64"]["exact_correct"]
    z8_obj["deciding_evidence"]["U"]["3"]["seed_evals"][0]["depths"]["d64"]["exact_correct"] = (
        cur + 1 if cur < 2048 else cur - 1
    )
    z8_path.write_text(json.dumps(z8_obj, indent=2, sort_keys=True) + "\n")
    m_t3 = json.loads((t3_dir / "manifest.json").read_text())
    m_t3["files"]["t3_C_small_Z8.json"] = run._sha256_file(z8_path)
    (t3_dir / "manifest.json").write_text(json.dumps(m_t3, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="int mismatch"):
        run.cmd_verify(t3_dir)


def test_codex_6407_6408_validation_v2_t3_bypass_train_meta_and_fp64_ckpt(
    tmp_path: Path,
) -> None:
    """Exact regressions for #6407 and #6408 P1 exploits."""
    # --- #6407 P1 #2: T3 validation bypass, 2049/2048, float coercion, d4 structural bound ---
    # 1. Synthetic C_small D-best Z512 b=2 candidate with 2048/2048 (ceiling 16) MUST be rejected!
    bypass_cand = {
        "arch_id": "a1",
        "lr": 1e-3,
        "model_bytes": 1000,
        "val_seed_ids": list(pre.VAL_SEEDS),
        "val_exact_correct_per_seed": [2048, 2048],
        "val_n_eval_per_seed": [2048, 2048],
        "val_mean_bce_loss": 0.001,
        "bypass_detected": True,
        "nonfinite_detected": False,
    }
    with pytest.raises(ValueError, match="INVALID_BYPASS_DETECTED"):
        run.select_best_t3_config(
            [bypass_cand], n_mod=512, cap="C_small", arm="D-best", bits=2
        )
    # Even without the flag set, pigeonhole/structural bounds catch 2048/2048 vs ceiling 16!
    unflagged = dict(bypass_cand, bypass_detected=False)
    with pytest.raises(ValueError, match="INVALID_BYPASS_DETECTED"):
        run.select_best_t3_config(
            [unflagged], n_mod=512, cap="C_small", arm="D-best", bits=2
        )
    # 2. Impossible count 2049/2048 and float/bool coercion MUST raise ValueError!
    over_cand = dict(unflagged, val_exact_correct_per_seed=[2049, 2048])
    with pytest.raises(ValueError, match="impossible exact_correct"):
        run.select_best_t3_config([over_cand])
    flt_cand = dict(unflagged, val_exact_correct_per_seed=[2028.9, 2028])
    with pytest.raises(ValueError, match="expected strict int"):
        run.select_best_t3_config([flt_cand])
    bad_sids = dict(unflagged, val_seed_ids=[891791, 891791])
    with pytest.raises(ValueError, match="val_seed_ids"):
        run.select_best_t3_config([bad_sids])

    # 3. Structural bound applied at d=4 / d=16 as well as d=64 (C_small D-best Z512 b=9 -> 2044).
    _, d9_archs = pre.t3_v3_arch_specs("C_small", "D-best", 9)
    m_d9 = mod.build_ec7_model("D-best", "T3_Z512", d9_archs[0], seed=891701)
    ev_d4 = run.evaluate_t3_model(
        m_d9,
        512,
        9,
        891701,
        depth=4,
        eval_split="test",
        device="cpu",
        n_eval=2048,
        cap="C_small",
        arm="D-best",
        arch_id="a1",
    )
    assert ev_d4["structural_max_correct"] == 2044
    # A d=4 structural violation propagates into INVALID_BYPASS_DETECTED in evaluate_v3_sweep!
    man_d = pre.expected_t3_bit_manifest("C_small", "D-best")
    sw_d = {
        b: (
            {"status": man_d["excluded_bits"][b]}
            if b in man_d["excluded_bits"]
            else {
                "exact_correct": [2044 if b >= 9 else 0] * 8,
                "seed_ids": list(pre.DECIDING_SEEDS),
                "arch_id": "a1",
                "structural_bound_violation": (b == 9),
                "bypass_detected": (b == 9),
            }
        )
        for b in pre.V3_BIT_SWEEP
    }
    res_d4_viol = pre.evaluate_v3_sweep(
        512, "C_small", "C_small", "D-best", "D-best", pre.DECIDING_SEEDS, sw_d, sw_d
    )
    assert res_d4_viol["verdict"] == "INVALID_BYPASS_DETECTED"
    assert res_d4_viol["structural_bound_violation"] is True

    # Retained validation bypass cell propagates INVALID_BYPASS_DETECTED cleanly.
    sw_vb = dict(sw_d)
    sw_vb[9] = {
        "status": "INVALID_BYPASS_DETECTED",
        "bypass_detected": True,
        "structural_bound_violation": False,
        "val_bypass": True,
        "seed_ids": list(pre.DECIDING_SEEDS),
    }
    res_vb = pre.evaluate_v3_sweep(
        512, "C_small", "C_small", "D-best", "D-best", pre.DECIDING_SEEDS, sw_vb, sw_vb
    )
    assert res_vb["verdict"] == "INVALID_BYPASS_DETECTED"

    # --- #6407 P1 #1 & #6408 P1 on real sealed C_mid T1_SO2 smoke directory ---
    cont_dir = tmp_path / "cont_t1_6407"
    run.run_cont_stage(cont_dir, "C_mid", tasks=("T1_SO2",), device="cpu", smoke=True)
    assert run.cmd_verify(cont_dir)["verify_ok"] is True

    t1_path = cont_dir / "cont_C_mid_T1_SO2.json"
    man_path = cont_dir / "manifest.json"
    orig_t1 = t1_path.read_text()
    orig_man = man_path.read_text()

    def _reseal_t1(obj: dict[str, Any]) -> None:
        t1_path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
        m_obj = json.loads(orig_man)
        m_obj["files"]["cont_C_mid_T1_SO2.json"] = run._sha256_file(t1_path)
        m_obj["verdicts"]["T1_SO2"] = obj["verdicts"]
        man_path.write_text(json.dumps(m_obj, indent=2, sort_keys=True) + "\n")

    # Exploit 1 (#6407): delete selected L-bil candidate's two validation v2 maps -> must REJECT!
    obj1 = json.loads(orig_t1)
    sel_bil = obj1["val_selected"]["L-bil"]
    for cand in obj1["val_candidates"]["L-bil"]:
        if cand["arch_id"] == sel_bil["arch_id"] and cand["lr"] == sel_bil["lr"]:
            for ev in cand["val_seed_evals"]:
                ev["v2"] = {}
            cand["val_worst_v2_p95"] = 0.0
    obj1["val_selected"]["L-bil"]["val_worst_v2_p95"] = 0.0
    obj1["deciding"]["L-bil"]["selected_config"]["val_worst_v2_p95"] = 0.0
    obj1["preselected_l_arm"] = "L-bil"
    _reseal_t1(obj1)
    with pytest.raises(ValueError, match="incomplete V2 subsets"):
        run.cmd_verify(cont_dir)

    # Exploit 2 (#6408): U train_meta completed_steps=0, final_train_loss=null,
    # nonfinite_train_loss=true with nonfinite_detected=false -> must REJECT!
    obj2 = json.loads(orig_t1)
    tm_u0 = obj2["deciding"]["U"]["train_metas"][0]
    tm_u0["completed_steps"] = 0
    tm_u0["final_train_loss"] = None
    tm_u0["nonfinite_train_loss"] = True
    tm_u0["nonfinite_detected"] = False
    _reseal_t1(obj2)
    with pytest.raises(ValueError, match="inconsistent nonfinite flags"):
        run.cmd_verify(cont_dir)

    # Exploit 3 (#6408): completed_steps=0 on supposedly valid record -> must REJECT!
    obj3 = json.loads(orig_t1)
    obj3["deciding"]["U"]["train_metas"][0]["completed_steps"] = 0
    _reseal_t1(obj3)
    with pytest.raises(ValueError, match="completed_steps"):
        run.cmd_verify(cont_dir)

    # Restore JSON before Exploit 4.
    t1_path.write_text(orig_t1)
    man_path.write_text(orig_man)

    # Exploit 4 (#6408): re-save U deciding checkpoint as fp64 + update digest -> MUST REJECT!
    ckpt_name = "C_mid_T1_SO2_U_891701.pt"
    ckpt_path = cont_dir / ckpt_name
    orig_ckpt_bytes = ckpt_path.read_bytes()
    sd_fp32 = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd_fp64 = {k: v.to(torch.float64) for k, v in sd_fp32.items()}
    torch.save(sd_fp64, ckpt_path)
    m_fp64 = json.loads(orig_man)
    m_fp64["files"][ckpt_name] = run._sha256_file(ckpt_path)
    man_path.write_text(json.dumps(m_fp64, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="dtype"):
        run.cmd_verify(cont_dir)

    # Restore checkpoint -> clean verify passes again.
    ckpt_path.write_bytes(orig_ckpt_bytes)
    man_path.write_text(orig_man)
    assert run.cmd_verify(cont_dir)["verify_ok"] is True


def test_codex_6413_6414_mixed_failures_strict_ints_and_v2_keys(tmp_path: Path) -> None:
    """Exact regressions for #6413 (mixed nonfinite+bypass) and #6414 (steps/int/V2 keys)."""
    # --- 1. #6413: Mixed deciding failure gives INVALID_BYPASS_DETECTED precedence ---
    best = {"arch_id": "a1", "lr": 1e-3}
    tmetas = [
        {"seed": s, "nonfinite_detected": (i == 0)}
        for i, s in enumerate(pre.DECIDING_SEEDS)
    ]
    sevals = [
        {
            "d64_exact_correct": None if i == 0 else 2048,
            "any_nonfinite_detected": (i == 0),
            "any_bypass_detected": (i == 1),
            "any_structural_bound_violation": (i == 1),
        }
        for i in range(8)
    ]
    mixed_sw = run._build_t3_sweep_entry(best, tmetas, sevals)
    assert mixed_sw["status"] == "INVALID_BYPASS_DETECTED"
    assert mixed_sw["bypass_detected"] is True
    assert mixed_sw["structural_bound_violation"] is True
    assert mixed_sw["nonfinite_detected"] is True
    assert mixed_sw["nonfinite_seeds"] == [pre.DECIDING_SEEDS[0]]

    man_d = pre.expected_t3_bit_manifest("C_small", "D-best")
    sw_clean = {
        b: (
            {"status": man_d["excluded_bits"][b]}
            if b in man_d["excluded_bits"]
            else {"exact_correct": [0] * 8, "seed_ids": list(pre.DECIDING_SEEDS)}
        )
        for b in pre.V3_BIT_SWEEP
    }
    sw_mix = dict(sw_clean)
    sw_mix[2] = mixed_sw
    v_mix = pre.evaluate_v3_sweep(
        8, "C_small", "C_small", "D-best", "D-best", pre.DECIDING_SEEDS, sw_mix, sw_clean
    )
    assert v_mix["verdict"] == "INVALID_BYPASS_DETECTED"
    assert v_mix["structural_bound_violation"] is True
    assert v_mix["nonfinite_detected"] is True

    # Mixed validation candidate in select_best_t3_config: seed 0 nonfinite, seed 1 16/16 (>8).
    mixed_val_cand = {
        "arch_id": "a1",
        "lr": 1e-3,
        "model_bytes": 1000,
        "val_seed_ids": list(pre.VAL_SEEDS),
        "val_exact_correct_per_seed": [None, 16],
        "val_n_eval_per_seed": [16, 16],
        "val_mean_bce_loss": None,
        "bypass_detected": False,
        "nonfinite_detected": True,
    }
    with pytest.raises(ValueError, match="INVALID_BYPASS_DETECTED"):
        run.select_best_t3_config(
            [mixed_val_cand], n_mod=8, cap="C_small", arm="D-best", bits=2
        )

    # --- 2. #6413 + #6414 on real sealed T3 Z_8 smoke stage ---
    t3_dir = tmp_path / "t3_z8_6413"
    run.run_t3_v3_stage(t3_dir, "C_small", moduli=(8,), device="cpu", smoke=True)
    assert run.cmd_verify(t3_dir)["verify_ok"] is True

    z8_path = t3_dir / "t3_C_small_Z8.json"
    man_path = t3_dir / "manifest.json"
    orig_z8 = z8_path.read_text()
    orig_man = man_path.read_text()

    def _reseal_z8(obj: dict[str, Any]) -> None:
        z8_path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
        m_obj = json.loads(orig_man)
        m_obj["files"]["t3_C_small_Z8.json"] = run._sha256_file(z8_path)
        m_obj["verdicts"]["Z_8"] = obj["verdicts"]
        man_path.write_text(json.dumps(m_obj, indent=2, sort_keys=True) + "\n")

    # Exploit A (#6413): unselected D-best b=2 val cand has seed 891791 nonfinite +
    # seed 891792 unflagged 16/16 (ceiling 8) -> MUST NOT verify as normal!
    obj_a = json.loads(orig_z8)
    sel_cfg = obj_a["deciding_evidence"]["D-best"]["2"]["selected_config"]
    unsel = next(
        c
        for c in obj_a["deciding_evidence"]["D-best"]["2"]["val_candidates"]
        if not (c["arch_id"] == sel_cfg["arch_id"] and c["lr"] == sel_cfg["lr"])
    )
    unsel["val_train_metas"][0]["nonfinite_detected"] = True
    unsel["val_train_metas"][0]["nonfinite_train_loss"] = True
    unsel["val_train_metas"][0]["nonfinite_params"] = False
    unsel["val_train_metas"][0]["nonfinite_step"] = 1
    unsel["val_train_metas"][0]["completed_steps"] = 0
    unsel["val_train_metas"][0]["final_train_loss"] = None
    unsel["val_seed_evals"][0]["nonfinite_detected"] = True
    unsel["val_seed_evals"][0]["exact_correct"] = None
    unsel["val_seed_evals"][0]["exact_acc"] = None
    unsel["val_seed_evals"][0]["bce_loss"] = None
    unsel["val_seed_evals"][1]["exact_correct"] = 16
    unsel["val_seed_evals"][1]["exact_acc"] = 1.0
    unsel["val_seed_evals"][1]["bypass_detected"] = False
    unsel["val_exact_correct_per_seed"] = [None, 16]
    unsel["nonfinite_detected"] = True
    unsel["bypass_detected"] = True
    unsel["structural_bound_violation"] = True
    unsel["val_mean_exact_acc"] = None
    unsel["val_mean_bce_loss"] = None
    unsel["both_val_seeds_ge_99"] = False
    _reseal_z8(obj_a)
    with pytest.raises(ValueError, match="validation bypass not properly invalidated"):
        run.cmd_verify(t3_dir)

    # Exploit B (#6414): nonfinite_train_loss=True at step 1 with completed_steps=4 -> REJECT!
    obj_b = json.loads(orig_z8)
    vm0 = obj_b["deciding_evidence"]["D-best"]["2"]["val_candidates"][0]["val_train_metas"][0]
    vm0["nonfinite_detected"] = True
    vm0["nonfinite_train_loss"] = True
    vm0["nonfinite_params"] = False
    vm0["nonfinite_step"] = 1
    vm0["completed_steps"] = 4
    vm0["final_train_loss"] = None
    _reseal_z8(obj_b)
    with pytest.raises(ValueError, match="completed_steps=4 != expected 0"):
        run.cmd_verify(t3_dir)

    # Exploit C (#6414): deciding d4 exact_correct=int + 1e-6 float -> strict int mismatch!
    obj_c = json.loads(orig_z8)
    d4_ev = obj_c["deciding_evidence"]["U"]["3"]["seed_evals"][0]["depths"]["d4"]
    d4_ev["exact_correct"] = float(d4_ev["exact_correct"]) + 1e-6
    _reseal_z8(obj_c)
    with pytest.raises(ValueError, match="strict int mismatch"):
        run.cmd_verify(t3_dir)

    obj_c2 = json.loads(orig_z8)
    obj_c2["deciding_evidence"]["U"]["3"]["seed_evals"][0]["depths"]["d4"]["n_eval"] = 2048.000001
    _reseal_z8(obj_c2)
    with pytest.raises(ValueError, match="strict int mismatch"):
        run.cmd_verify(t3_dir)

    # Verify retained mixed-failure validation cell in an isolated stage copy passes cleanly!
    ret_dir = tmp_path / "t3_z8_retained_val_bypass"
    ret_dir.mkdir()
    for p in t3_dir.iterdir():
        if p.name.startswith("C_small_T3_Z8_D-best_b2_") and p.suffix == ".pt":
            continue
        if p.is_file():
            (ret_dir / p.name).write_bytes(p.read_bytes())
    obj_ret = json.loads(orig_z8)
    ev_b2 = obj_ret["deciding_evidence"]["D-best"]["2"]
    c0 = ev_b2["val_candidates"][0]
    c0["val_train_metas"][0]["nonfinite_detected"] = True
    c0["val_train_metas"][0]["nonfinite_train_loss"] = True
    c0["val_train_metas"][0]["nonfinite_params"] = False
    c0["val_train_metas"][0]["nonfinite_step"] = 1
    c0["val_train_metas"][0]["completed_steps"] = 0
    c0["val_train_metas"][0]["final_train_loss"] = None
    c0["val_seed_evals"][0]["nonfinite_detected"] = True
    c0["val_seed_evals"][0]["exact_correct"] = None
    c0["val_seed_evals"][0]["exact_acc"] = None
    c0["val_seed_evals"][0]["bce_loss"] = None
    c0["val_seed_evals"][1]["exact_correct"] = 16
    c0["val_seed_evals"][1]["exact_acc"] = 1.0
    c0["val_seed_evals"][1]["bypass_detected"] = True
    c0["val_exact_correct_per_seed"] = [None, 16]
    c0["nonfinite_detected"] = True
    c0["bypass_detected"] = True
    c0["structural_bound_violation"] = True
    c0["val_mean_exact_acc"] = None
    c0["val_mean_bce_loss"] = None
    c0["both_val_seeds_ge_99"] = False
    ev_b2["status"] = "INVALID_BYPASS_DETECTED"
    ev_b2["bypass_detected"] = True
    ev_b2["structural_bound_violation"] = True
    ev_b2["nonfinite_detected"] = True
    ev_b2["selected_config"] = None
    ev_b2["train_metas"] = []
    ev_b2["seed_evals"] = []
    obj_ret["arm_sweeps"]["D-best"]["2"] = {
        "status": "INVALID_BYPASS_DETECTED",
        "bypass_detected": True,
        "structural_bound_violation": True,
        "nonfinite_detected": True,
        "val_bypass": True,
        "seed_ids": list(pre.DECIDING_SEEDS),
    }
    deser_ret = {a: pre.deserialize_v3_sweep(obj_ret["arm_sweeps"][a]) for a in run.T3_ARMS}
    for i, a1 in enumerate(run.T3_ARMS):
        for a2 in run.T3_ARMS[i + 1 :]:
            obj_ret["verdicts"][f"{a1}_vs_{a2}"] = pre.evaluate_v3_sweep(
                8, "C_small", "C_small", a1, a2, pre.DECIDING_SEEDS, deser_ret[a1], deser_ret[a2]
            )
    assert obj_ret["verdicts"]["D-best_vs_U"]["verdict"] == "INVALID_BYPASS_DETECTED"
    assert obj_ret["verdicts"]["D-best_vs_U"]["nonfinite_detected"] is True
    (ret_dir / "t3_C_small_Z8.json").write_text(
        json.dumps(obj_ret, indent=2, sort_keys=True) + "\n"
    )
    m_ret = json.loads(orig_man)
    m_ret["files"] = {
        k: v for k, v in m_ret["files"].items() if not k.startswith("C_small_T3_Z8_D-best_b2_")
    }
    m_ret["files"]["t3_C_small_Z8.json"] = run._sha256_file(ret_dir / "t3_C_small_Z8.json")
    m_ret["verdicts"]["Z_8"] = obj_ret["verdicts"]
    (ret_dir / "manifest.json").write_text(json.dumps(m_ret, indent=2, sort_keys=True) + "\n")
    ver_ret = run.cmd_verify(ret_dir)
    assert ver_ret["verify_ok"] is True

    # --- 3. #6414: V2 canonical suffix keys reject "00" collision ---
    bad_v2 = {
        "main": {
            "0": {"p95_truth_seq": 180.0},
            "00": {"p95_truth_seq": 0.0},
            "1": {"p95_truth_seq": 1.0},
            "4": {"p95_truth_seq": 1.0},
            "16": {"p95_truth_seq": 1.0},
        }
    }
    with pytest.raises(ValueError, match="non-canonical suffix key"):
        run._unstringify_v2_cells(bad_v2)

    # Also test checkpoint finiteness vs nonfinite_params flag directly (#6414).
    ckpt_p = t3_dir / "C_small_T3_Z8_U_b3_891701.pt"
    _, u3_archs = pre.t3_v3_arch_specs("C_small", "U", 3)
    sel_u3 = json.loads(orig_z8)["deciding_evidence"]["U"]["3"]["selected_config"]
    with pytest.raises(ValueError, match="all tensors are finite"):
        run._load_and_check_ckpt(
            ckpt_p,
            "U",
            "C_small",
            "T3_Z8",
            sel_u3["arch_id"],
            sel_u3["spec"],
            "cpu",
            expect_nonfinite_params=True,
        )
    _ = u3_archs
