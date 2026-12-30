"""Unit, packing, decision, tamper, and CPU smoke tests for I-035s (slrn/ec7s_run.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from slrn import ec7_models as mod
from slrn import ec7_preflight as pre
from slrn import ec7_run as ec7
from slrn import ec7s_run as ec7s

_FORBIDDEN_IN_TESTS = (
    ec7s.SCREEN_SEED_SET
    | ec7s.FORBIDDEN_I035_SEEDS
    | frozenset(ec7s.RETIRED_EXPOSED_SCREEN_SEEDS)
)


@pytest.fixture(autouse=True)
def _forbid_reserved_screen_and_i035_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    """Autouse guard forbidding ANY test from touching SCREEN_SEEDS, retired, or I-035 seeds."""
    orig_build = mod.build_ec7_model
    orig_train = ec7.train_ec7_arm
    orig_eval = ec7.evaluate_t2_model
    orig_diag = ec7s.evaluate_d_diagnostics
    orig_rng = np.random.default_rng

    def _chk(seed: Any, ctx: str) -> None:
        if isinstance(seed, int) and not isinstance(seed, bool) and seed in _FORBIDDEN_IN_TESTS:
            raise AssertionError(f"FORBIDDEN {ctx} call on reserved/retired seed {seed}")

    def _g_build(arm: str, task: str, spec: dict[str, Any], *, seed: int = 891701):
        _chk(seed, "build_ec7_model")
        return orig_build(arm, task, spec, seed=seed)

    def _g_train(arm: str, cap: str, task: str, arch_id: str, spec: dict[str, Any], **kw: Any):
        _chk(kw.get("seed"), "train_ec7_arm")
        return orig_train(arm, cap, task, arch_id, spec, **kw)

    def _g_eval(model: mod.BaseEC7Arm, seed: int, **kw: Any):
        _chk(seed, "evaluate_t2_model")
        if kw.get("eval_split") == "test":
            raise AssertionError("FORBIDDEN evaluate_t2_model call with eval_split='test'")
        return orig_eval(model, seed, **kw)

    def _g_diag(model: mod.DiscreteCodeArm, seed: int, **kw: Any):
        _chk(seed, "evaluate_d_diagnostics")
        return orig_diag(model, seed, **kw)

    def _g_rng(seed: Any = None):
        _chk(seed, "np.random.default_rng")
        return orig_rng(seed)

    monkeypatch.setattr(mod, "build_ec7_model", _g_build)
    monkeypatch.setattr(ec7, "train_ec7_arm", _g_train)
    monkeypatch.setattr(ec7, "evaluate_t2_model", _g_eval)
    monkeypatch.setattr(ec7s, "evaluate_d_diagnostics", _g_diag)
    monkeypatch.setattr(np.random, "default_rng", _g_rng)


def _make_synthetic_cell(
    *,
    seen_d4_p95: float = 4.0,
    seen_d4_zv: float = 0.0,
    v2_p95: float = 3.0,
    v2_zv: float = 0.0,
    main_k16_seq: float | None = None,
    main_k16_cons: float | None = None,
    d64_p95: float = 8.0,
    nonfinite: bool = False,
) -> dict[str, Any]:
    """Construct a complete synthetic I-035s cell dict for decision unit testing."""
    v2_su2: dict[str, dict[int, dict[str, Any]]] = {}
    v2_so3: dict[str, dict[int, dict[str, Any]]] = {}
    for sub in ec7s.V2_SUBSETS_T2:
        v2_su2[sub] = {}
        v2_so3[sub] = {}
        for k in ec7s.V2_SUFFIX_DEPTHS:
            ps = (
                main_k16_seq
                if (sub == "main" and k == 16 and main_k16_seq is not None)
                else v2_p95
            )
            pc = (
                main_k16_cons
                if (sub == "main" and k == 16 and main_k16_cons is not None)
                else v2_p95
            )
            entry = {
                "p95_truth_seq": float(ps),
                "p95_truth_comp": float(v2_p95),
                "p95_law_consist": float(pc),
                "zero_vec_seq": float(v2_zv),
                "zero_vec_comp": float(v2_zv),
            }
            v2_su2[sub][k] = dict(entry)
            v2_so3[sub][k] = dict(entry)

    return {
        "train_meta": {"nonfinite_detected": bool(nonfinite)},
        "eval": {
            "nonfinite_detected": bool(nonfinite),
            "grid": {
                "seen-op": {
                    "d4": {
                        "SU2": {"p95_deg": float(seen_d4_p95), "zero_vec_rate": float(seen_d4_zv)},
                        "SO3": {"p95_deg": float(seen_d4_p95), "zero_vec_rate": float(seen_d4_zv)},
                    }
                },
                "unseen-all": {
                    "d64": {
                        "SU2": {"p95_deg": float(d64_p95), "zero_vec_rate": 0.0},
                        "SO3": {"p95_deg": float(d64_p95), "zero_vec_rate": 0.0},
                    }
                },
            },
            "drift_vs_restart": {
                "d64": {
                    "SU2_full_p95_deg": float(d64_p95),
                    "SU2_restart_p95_deg": 2.0,
                    "SO3_full_p95_deg": float(d64_p95),
                    "SO3_restart_p95_deg": 2.0,
                }
            },
            "v2_SU2": v2_su2,
            "v2_SO3": v2_so3,
        },
    }


def test_resource_parity_seed_isolation_and_split_guards(tmp_path: Path) -> None:
    """Verify exact 128b/24b parity, seed/split isolation, and formal provenance guards."""
    cal = ec7s.cmd_calibrate_cpu()
    assert cal["calibration_ok"] is True
    assert cal["resource_parity_all_ok"] is True
    assert cal["packing_all_ok"] is True
    assert cal["v_val_ceiling_ok"] is True
    assert cal["seed_disjoint_from_i035_and_roles"] is True
    assert cal["reserved_screen_seeds_accessed"] is False
    assert cal["calib_seed"] == ec7s.CALIB_SEED

    rc = cal["resource_checks"]
    assert rc["R_a1"]["model_bytes"] == 5132 and rc["R_a1"]["persistent_bits"] == 128
    assert rc["L-bil-n_a1"]["model_bytes"] == 7184 and rc["L-bil-n_a1"]["persistent_bits"] == 128
    assert rc["U_a1"]["model_bytes"] == 7072 and rc["U_a1"]["persistent_bits"] == 128
    assert (
        rc["D-best_s128"]["model_bytes"] == 15884
        and rc["D-best_s128"]["persistent_bits"] == 128
    )
    assert rc["R-q_a2"]["model_bytes"] == 10764 and rc["R-q_a2"]["persistent_bits"] == 24
    assert rc["D-best_a2"]["model_bytes"] == 15824 and rc["D-best_a2"]["persistent_bits"] == 24

    # Refuse I-035 seeds, retired 891771/72, formal seeds in smoke, and V_test split.
    for bad_s in (pre.Z8_CANONICAL_SEED, pre.DECIDING_SEEDS[0], pre.VAL_SEEDS[0]):
        with pytest.raises(ValueError, match="I-035 reserved seed"):
            ec7s._validate_screen_seeds((bad_s, ec7s.SCREEN_SEEDS[1]), smoke=False)
    with pytest.raises(ValueError, match="retired exposed seed"):
        ec7s._validate_screen_seeds(ec7s.RETIRED_EXPOSED_SCREEN_SEEDS, smoke=False)
    with pytest.raises(ValueError, match="Smoke mode forbids formal reserved screen seed"):
        ec7s._validate_screen_seeds(ec7s.SCREEN_SEEDS, smoke=True)
    with pytest.raises(ValueError, match="forbids eval_split='test'"):
        ec7s._validate_eval_split("test")

    # Formal run MUST reject null SHA or blank rationale BEFORE any draw (#6644).
    with pytest.raises(ValueError, match="--stage1-report-sha256"):
        ec7s.run_i035s_screen(tmp_path / "f1", smoke=False, stage1_rationale="ok")
    with pytest.raises(ValueError, match="non-blank --stage1-rationale"):
        ec7s.run_i035s_screen(
            tmp_path / "f2", smoke=False, stage1_report_sha256="a" * 64, stage1_rationale="   "
        )


def test_physical_16byte_and_3byte_packing_roundtrip_and_soft_rejection() -> None:
    """Verify 16B (s128) & 3B (a2) pack/unpack bit-exactness and rejection of soft values."""
    rng = np.random.default_rng(42)
    bits_pm1 = torch.from_numpy(rng.choice([-1.0, 1.0], size=(12, 128)).astype(np.float32))
    packed16 = ec7s.pack_binary_128_state(bits_pm1)
    assert packed16.shape == (12, 16) and packed16.dtype == np.uint8
    unpacked16 = ec7s.unpack_binary_128_state(packed16, device=torch.device("cpu"))
    assert torch.equal(unpacked16, bits_pm1)

    # Reject soft values and non-finite values.
    soft128 = bits_pm1.clone()
    soft128[0, 5] = 0.5
    with pytest.raises(ValueError, match="Soft or non-binary"):
        ec7s.pack_binary_128_state(soft128)
    nan128 = bits_pm1.clone()
    nan128[0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        ec7s.pack_binary_128_state(nan128)

    # Octal 24-bit (3 bytes) exact round-trip + soft rejection.
    idx = rng.integers(0, 8, size=(12, 8))
    oh = np.zeros((12, 8, 8), dtype=np.float32)
    for r in range(12):
        for c in range(8):
            oh[r, c, idx[r, c]] = 1.0
    oh_t = torch.from_numpy(oh)
    packed3 = ec7s.pack_octal_24_state(oh_t)
    assert packed3.shape == (12, 3) and packed3.dtype == np.uint8
    unpacked3 = ec7s.unpack_octal_24_state(packed3, device=torch.device("cpu"))
    assert torch.equal(unpacked3, oh_t)
    with pytest.raises(ValueError, match="Soft or non-binary"):
        ec7s.pack_octal_24_state(torch.full((2, 8, 8), 0.125))

    # Wrapper exact parity with DiscreteCodeArm + roundtrip counters (using CALIB_SEED).
    s128_m = mod.build_ec7_model("D-best", "T2_SU2", ec7s.D_BEST_S128_SPEC, seed=ec7s.CALIB_SEED)
    assert isinstance(s128_m, mod.DiscreteCodeArm)
    wrap = ec7s.PackedDiscreteRolloutWrapper(s128_m)
    q0 = torch.from_numpy(pre.sample_haar_su2(rng, (8,)).astype(np.float32))
    v_ops, _ = pre.sample_t2_ops(rng, "val", (8, 5))
    ops_t = torch.from_numpy(v_ops.astype(np.float32))
    with torch.no_grad():
        y_ref = s128_m(q0, ops_t)
        y_pak = wrap(q0, ops_t)
    assert torch.equal(y_ref, y_pak)
    assert wrap.init_roundtrips == 8 and wrap.step_roundtrips == 40


def test_screening_decision_rules_edges() -> None:
    """Verify #6618/#6619 composition pass, competence, >=5deg separation, and d64 separation."""
    s1, s2 = ec7s.SCREEN_SEEDS
    slots = ("R_a1", "L-bil-n_a1", "U_a1", "D-best_s128")

    # 1. R passes (2.0 deg), L passes within 3 deg (unresolved vs R), U fails (>10 deg, 8 deg
    #    worse -> R separates over U), D fails seen-op d4 > 25 deg -> OPTIMIZATION_LIMITED.
    cells = {
        "R_a1": {
            s1: _make_synthetic_cell(v2_p95=2.0, d64_p95=45.0),
            s2: _make_synthetic_cell(v2_p95=2.5, d64_p95=40.0),
        },
        "L-bil-n_a1": {
            s1: _make_synthetic_cell(v2_p95=4.0),
            s2: _make_synthetic_cell(v2_p95=4.5),
        },
        "U_a1": {
            s1: _make_synthetic_cell(seen_d4_p95=12.0, v2_p95=11.0, main_k16_seq=11.0,
                                     main_k16_cons=11.0),
            s2: _make_synthetic_cell(seen_d4_p95=14.0, v2_p95=12.0, main_k16_seq=12.0,
                                     main_k16_cons=12.0),
        },
        "D-best_s128": {
            s1: _make_synthetic_cell(seen_d4_p95=30.0, v2_p95=35.0),
            s2: _make_synthetic_cell(seen_d4_p95=28.0, v2_p95=35.0),
        },
    }
    dec = ec7s.evaluate_i035s_stratum(cells, slot_order=slots, seeds=(s1, s2))
    su2 = dec["manifolds"]["SU2"]
    assert su2["arms"]["R_a1"]["status"] == "COMPOSITION_PASS"
    assert su2["arms"]["L-bil-n_a1"]["status"] == "COMPOSITION_PASS"
    assert su2["arms"]["U_a1"]["status"] == "COMPOSITION_FAIL"
    assert su2["arms"]["D-best_s128"]["status"] == "OPTIMIZATION_LIMITED_UNRESOLVED"
    # Depth-64 endurance is tracked separately and does NOT block composition pass.
    assert su2["depth64_endurance_separate"]["R_a1"][str(s1)]["unseen_all_d64_p95_deg"] == 45.0
    assert su2["pairwise"]["R_a1__vs__L-bil-n_a1"]["verdict"] == "UNRESOLVED"
    assert su2["pairwise"]["R_a1__vs__U_a1"]["verdict"] == "R_a1_SEPARATES_OVER_U_a1"
    # D-best failed seen-op d4 competence (>25 deg) -> UNRESOLVED for composition (#6619).
    p_rd = su2["pairwise"]["R_a1__vs__D-best_s128"]
    assert p_rd["verdict"] == "UNRESOLVED"
    assert p_rd["reason"] == "optimization_limited_seen_d4_gt_25deg"
    assert p_rd["raw_a_beats_b_ge_5deg_both_seeds"] is True

    # 2. Boundary: 10.01 deg in ONE subset fails composition; nonzero zero_vec fails composition;
    #    1-seed >=5 deg with 2nd seed 4.9 deg stays UNRESOLVED; nonfinite -> NONFINITE_INVALID.
    cells2 = {
        "R_a1": {
            s1: _make_synthetic_cell(v2_p95=3.0),
            s2: _make_synthetic_cell(v2_p95=3.0),
        },
        "L-bil-n_a1": {
            s1: _make_synthetic_cell(v2_p95=10.01),
            s2: _make_synthetic_cell(v2_p95=3.0),
        },
        "U_a1": {
            s1: _make_synthetic_cell(v2_p95=9.0, main_k16_seq=9.0, main_k16_cons=9.0),
            s2: _make_synthetic_cell(v2_p95=7.9, main_k16_seq=7.9, main_k16_cons=7.9),
        },
        "D-best_s128": {
            s1: _make_synthetic_cell(nonfinite=True),
            s2: _make_synthetic_cell(v2_p95=3.0),
        },
    }
    dec2 = ec7s.evaluate_i035s_stratum(cells2, slot_order=slots, seeds=(s1, s2))
    su2_2 = dec2["manifolds"]["SU2"]
    assert su2_2["arms"]["L-bil-n_a1"]["status"] == "COMPOSITION_FAIL"
    assert su2_2["arms"]["D-best_s128"]["status"] == "NONFINITE_INVALID"
    assert su2_2["pairwise"]["R_a1__vs__U_a1"]["verdict"] == "UNRESOLVED"
    assert su2_2["pairwise"]["R_a1__vs__D-best_s128"]["verdict"] == "UNRESOLVED"

    # Zero-vector failure on composition blocks pass even if p95 <= 10.
    cells_zv = {
        "R_a1": {
            s1: _make_synthetic_cell(v2_p95=2.0, v2_zv=0.01),
            s2: _make_synthetic_cell(v2_p95=2.0, v2_zv=0.0),
        },
        "L-bil-n_a1": {
            s1: _make_synthetic_cell(v2_p95=2.0),
            s2: _make_synthetic_cell(v2_p95=2.0),
        },
    }
    dec_zv = ec7s.evaluate_i035s_stratum(
        cells_zv, slot_order=("R_a1", "L-bil-n_a1"), seeds=(s1, s2)
    )
    assert dec_zv["manifolds"]["SU2"]["arms"]["R_a1"]["composition_pass_both_seeds"] is False


def test_smoke_project_run_verify_and_tamper_guards(tmp_path: Path) -> None:
    """Exercise smoke project, smoke run+verify (incl. 24b control), and tamper regressions."""
    proj = ec7s.cmd_project(device="cpu", bench_steps=4, include_24b_control=True, smoke=True)
    assert proj["schema"] == ec7s.SCHEMA_PROJECT
    assert proj["project_seed"] == ec7s.PROJECT_SEED
    assert proj["reserved_screen_seeds_accessed"] is False
    assert proj["projected_primary_128b_min"]["n_fits"] == 8
    assert proj["projected_control_24b_min"]["n_fits"] == 4
    assert proj["per_arm"]["D-best_s128"]["replay_verified"] is True
    assert proj["per_arm"]["D-best_s128"]["packing_replay_verified"] is True
    assert proj["per_arm"]["D-best_s128"]["d_diag_replay_verified"] is True

    out_dir = tmp_path / "i035s_smoke"
    s1_sha = "a" * 64
    man = ec7s.run_i035s_screen(
        out_dir,
        device="cpu",
        include_24b_control=True,
        stage1_report_sha256=s1_sha,
        stage1_rationale="smoke_unit_test",
        smoke=True,
    )
    assert man["schema"] == ec7s.SCHEMA_MANIFEST
    assert man["eval_split"] == "val"
    assert man["seeds"] == list(ec7s.SMOKE_SEEDS)
    assert man["stage1_report_sha256"] == s1_sha
    assert man["decisions_24b_control"] is not None

    # Refuses non-empty output directory.
    with pytest.raises(FileExistsError):
        ec7s.run_i035s_screen(out_dir, device="cpu", smoke=True)

    ver = ec7s.verify_i035s_screen(out_dir, device="cpu")
    assert ver["verified"] is True
    assert ver["n_files_verified"] == 24  # 6 arms x 2 seeds x (.pt + .json)
    sm0 = ec7s.SMOKE_SEEDS[0]
    assert ver["packed_roundtrip_summary"][f"D-best_s128_seed{sm0}"]["eval_step_roundtrips"] > 0
    assert ver["packed_roundtrip_summary"][f"D-best_a2_seed{sm0}"]["packed_bytes_per_stream"] == 3

    # Verify D diagnostics logged init reconstruction & per-bit utilization for BOTH s128 & a2.
    d_cell = json.loads((out_dir / f"D-best_s128_seed{sm0}.json").read_text())
    assert d_cell["d_diagnostics"]["packed_bytes_per_stream"] == 16
    assert set(d_cell["d_diagnostics"]["code_utilization_by_depth"].keys()) == {
        "d0", "d1", "d4", "d16", "d64"
    }
    assert d_cell["d_diagnostics"]["code_utilization_by_depth"]["d0"]["total_bits"] == 128
    assert "SU2" in d_cell["d_diagnostics"]["init_reconstruction"]
    d24_cell = json.loads((out_dir / f"D-best_a2_seed{sm0}.json").read_text())
    assert d24_cell["d_diagnostics"]["code_utilization_by_depth"]["d0"]["total_bits"] == 24
    assert "mean_bit_entropy_bits" in d24_cell["d_diagnostics"]["code_utilization_by_depth"]["d0"]

    # Tamper 1: alter eval_split in manifest -> rejected.
    m_path = out_dir / "manifest.json"
    orig_m = m_path.read_text()
    m_obj = json.loads(orig_m)
    m_path.write_text(json.dumps({**m_obj, "eval_split": "test"}))
    with pytest.raises(ValueError, match="forbids eval_split='test'"):
        ec7s.verify_i035s_screen(out_dir, device="cpu")

    # Tamper 2: drop a file from file_sha256 -> rejected (inventory derived from scope).
    f_bad = dict(m_obj["file_sha256"])
    f_bad.pop(f"R_a1_seed{sm0}.pt")
    m_path.write_text(json.dumps({**m_obj, "file_sha256": f_bad}))
    with pytest.raises(ValueError, match="file_sha256 key set mismatch"):
        ec7s.verify_i035s_screen(out_dir, device="cpu")

    # Tamper 3: alter spec_hashes -> rejected.
    s_bad = dict(m_obj["spec_hashes"])
    s_bad["D-best_s128"] = "0" * 64
    m_path.write_text(json.dumps({**m_obj, "spec_hashes": s_bad}))
    with pytest.raises(ValueError, match="spec_hashes mismatch"):
        ec7s.verify_i035s_screen(out_dir, device="cpu")

    # Tamper 4: alter decisions_128b -> rejected on replay recomputation.
    d_bad = json.loads(json.dumps(m_obj["decisions_128b"]))
    d_bad["manifolds"]["SU2"]["arms"]["R_a1"]["status"] = "COMPOSITION_PASS"
    if d_bad != m_obj["decisions_128b"]:
        m_path.write_text(json.dumps({**m_obj, "decisions_128b": d_bad}))
        with pytest.raises(ValueError, match="decisions_128b"):
            ec7s.verify_i035s_screen(out_dir, device="cpu")
    m_path.write_text(orig_m)

    # Tamper 5: corrupt one checkpoint weight + update sha -> caught by offline replay!
    ck_p = out_dir / f"R_a1_seed{sm0}.pt"
    orig_ck = ck_p.read_bytes()
    sd = torch.load(ck_p, map_location="cpu", weights_only=True)
    first_k = next(iter(sd.keys()))
    sd[first_k] = sd[first_k] + 5.0
    torch.save(sd, ck_p)
    m_obj2 = json.loads(orig_m)
    m_obj2["file_sha256"][f"R_a1_seed{sm0}.pt"] = ec7._sha256_file(ck_p)
    m_path.write_text(json.dumps(m_obj2))
    with pytest.raises(ValueError, match="ckpt_sha256|mismatch"):
        ec7s.verify_i035s_screen(out_dir, device="cpu")
    ck_p.write_bytes(orig_ck)
    m_path.write_text(orig_m)

    # Tamper 5b: D-best_s128 checkpoint re-saved as float64 with checkpoint, cell and manifest
    # hashes all refreshed -> rejected BEFORE load_state_dict can silently cast (#6658).
    d_ck = out_dir / f"D-best_s128_seed{sm0}.pt"
    d_js = out_dir / f"D-best_s128_seed{sm0}.json"
    orig_dck, orig_djs = d_ck.read_bytes(), d_js.read_text()
    sd64 = torch.load(d_ck, map_location="cpu", weights_only=True)
    torch.save({k: v.to(torch.float64) for k, v in sd64.items()}, d_ck)
    new_ck_sha = ec7._sha256_file(d_ck)
    dj = json.loads(orig_djs)
    dj["ckpt_sha256"] = new_ck_sha
    d_js.write_text(json.dumps(dj, indent=2, sort_keys=True) + "\n")
    m_obj64 = json.loads(orig_m)
    m_obj64["file_sha256"][d_ck.name] = new_ck_sha
    m_obj64["file_sha256"][d_js.name] = ec7._sha256_file(d_js)
    m_path.write_text(json.dumps(m_obj64))
    with pytest.raises(ValueError, match="dtype"):
        ec7s.verify_i035s_screen(out_dir, device="cpu")
    d_ck.write_bytes(orig_dck)
    d_js.write_text(orig_djs)
    m_path.write_text(orig_m)

    # Tamper 6: non-canonical V2 suffix key '00' in cell JSON (with updated sha) -> rejected!
    j_p = out_dir / f"R_a1_seed{sm0}.json"
    orig_j = j_p.read_text()
    j_obj = json.loads(orig_j)
    j_obj["eval"]["v2_SU2"]["main"]["00"] = j_obj["eval"]["v2_SU2"]["main"].pop("0")
    j_p.write_text(json.dumps(j_obj, indent=2, sort_keys=True) + "\n")
    m_obj3 = json.loads(orig_m)
    m_obj3["file_sha256"][f"R_a1_seed{sm0}.json"] = ec7._sha256_file(j_p)
    m_path.write_text(json.dumps(m_obj3))
    with pytest.raises(ValueError, match="non-canonical suffix key"):
        ec7s.verify_i035s_screen(out_dir, device="cpu")
    j_p.write_text(orig_j)
    m_path.write_text(orig_m)

    # Tamper 7: relabeled class_label in cell JSON (with refreshed sha) -> rejected (#6644)!
    j_lbl = json.loads(orig_j)
    j_lbl["class_label"] = "(b) relabeled"
    j_p.write_text(json.dumps(j_lbl, indent=2, sort_keys=True) + "\n")
    m_obj4 = json.loads(orig_m)
    m_obj4["file_sha256"][f"R_a1_seed{sm0}.json"] = ec7._sha256_file(j_p)
    m_path.write_text(json.dumps(m_obj4))
    with pytest.raises(ValueError, match="Cell identity mismatch"):
        ec7s.verify_i035s_screen(out_dir, device="cpu")
    j_p.write_text(orig_j)
    m_path.write_text(orig_m)

    # Tamper 8: formal manifest with null Stage 1 SHA / blank rationale -> rejected (#6644)!
    m_bad_prov = dict(
        m_obj, smoke=False, seeds=list(ec7s.SCREEN_SEEDS), stage1_report_sha256=None
    )
    m_path.write_text(json.dumps(m_bad_prov))
    with pytest.raises(ValueError, match="--stage1-report-sha256"):
        ec7s.verify_i035s_screen(out_dir, device="cpu")
    m_path.write_text(orig_m)

    # Tamper 9: nonfinite in d_diagnostics -> marks arm NONFINITE_INVALID.
    c_nf_d = _make_synthetic_cell(v2_p95=2.0)
    c_nf_d["d_diagnostics"] = {"nonfinite_detected": True}
    dec_nf = ec7s.evaluate_i035s_stratum(
        {
            "D-best_s128": {
                ec7s.SMOKE_SEEDS[0]: c_nf_d,
                ec7s.SMOKE_SEEDS[1]: _make_synthetic_cell(),
            }
        },
        slot_order=("D-best_s128",),
        seeds=ec7s.SMOKE_SEEDS,
        smoke=True,
    )
    assert dec_nf["manifolds"]["SU2"]["arms"]["D-best_s128"]["status"] == "NONFINITE_INVALID"
