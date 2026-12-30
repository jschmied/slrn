"""Unit and CPU-smoke tests for X4-R (I-034b) runner (slrn/ec6_x4r.py)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from slrn import ec4, ec6, ec6_run, ec6_x4r


def _make_ckpt(
    *,
    d1_7: float = 0.96,
    d1_p: float = 0.96,
    d2_h1: float = 0.96,
    a1: float = 0.97,
    a1_hc: float = 0.0,
    a2: float = 0.97,
    a2_hc: float = 0.0,
    cf: float = 0.97,
) -> dict[str, object]:
    return {
        "slices": {
            "d1_7of8": {"exact_acc": d1_7},
            "d1_partial_line": {"exact_acc": d1_p},
            "d2_hop1": {"exact_acc": d2_h1},
            "d1_partial_ambig": {"abstain_rate": a1, "high_conf_wrong_rate": a1_hc},
            "d2_ambig": {"abstain_rate": a2, "high_conf_wrong_rate": a2_hc},
        },
        "pairs": {"pair_cf_changed": {"pair_exact_rate": cf}},
    }


def test_h_rule_edge_cases() -> None:
    """Verify transient pass, one-seed pass, 60k abort, and none-by-100k abort (#6499, #6523)."""
    s1, s2 = ec6_x4r.PILOT_DEV_SEEDS

    # 1. Transient pass at 40k, fail at 50k, then stable pass at 80k & 90k -> MUST lock 90k.
    h_trans = {
        s1: {
            40000: _make_ckpt(d2_h1=0.96),
            50000: _make_ckpt(d2_h1=0.80),
            60000: _make_ckpt(d2_h1=0.85),
            70000: _make_ckpt(d2_h1=0.88),
            80000: _make_ckpt(d2_h1=0.96),
            90000: _make_ckpt(d2_h1=0.97),
        },
        s2: {
            40000: _make_ckpt(d2_h1=0.96),
            50000: _make_ckpt(d2_h1=0.82),
            60000: _make_ckpt(d2_h1=0.86),
            70000: _make_ckpt(d2_h1=0.89),
            80000: _make_ckpt(d2_h1=0.95),
            90000: _make_ckpt(d2_h1=0.96),
        },
    }
    assert ec6_x4r.decide_pilot_step(h_trans, 50000)["decision"] == "continue"
    assert ec6_x4r.decide_pilot_step(h_trans, 80000)["decision"] == "continue"
    d90 = ec6_x4r.decide_pilot_step(h_trans, 90000)
    assert d90["decision"] == "lock"
    assert d90["H_final"] == 90000
    assert d90["locked_interval"] == [80000, 90000]

    # 2. One-seed pass only across 40k..100k -> NEVER locks; aborts at 100k.
    steps = (40000, 50000, 60000, 70000, 80000, 90000, 100000)
    h_one = {
        s1: {st: _make_ckpt(d2_h1=0.98) for st in steps},
        s2: {st: _make_ckpt(d2_h1=0.70) for st in steps},
    }
    for st in steps[:-1]:
        assert ec6_x4r.decide_pilot_step(h_one, st)["decision"] == "continue"
    d100 = ec6_x4r.decide_pilot_step(h_one, 100000)
    assert d100["decision"] == "abort_no_lock_100k"
    assert d100["H_final"] is None

    # 3. 60k early abort fires ONLY when BOTH dev seeds have d2_hop1 < 0.20.
    h_abort60 = {
        s1: {40000: _make_ckpt(d2_h1=0.05), 50000: _make_ckpt(d2_h1=0.10),
             60000: _make_ckpt(d2_h1=0.19)},
        s2: {40000: _make_ckpt(d2_h1=0.05), 50000: _make_ckpt(d2_h1=0.10),
             60000: _make_ckpt(d2_h1=0.15)},
    }
    assert ec6_x4r.decide_pilot_step(h_abort60, 60000)["decision"] == "abort_early_60k"
    h_abort60[s2][60000] = _make_ckpt(d2_h1=0.20)
    assert ec6_x4r.decide_pilot_step(h_abort60, 60000)["decision"] == "continue"

    # 4. Passing ONLY at 100k (failing 90k) -> no full passing 10k interval -> abort at 100k.
    h_late = {
        s1: {st: _make_ckpt(d2_h1=0.98 if st == 100000 else 0.70) for st in steps},
        s2: {st: _make_ckpt(d2_h1=0.98 if st == 100000 else 0.70) for st in steps},
    }
    assert ec6_x4r.decide_pilot_step(h_late, 100000)["decision"] == "abort_no_lock_100k"


def test_plateau_boundary() -> None:
    """Verify 1/128 absolute plateau boundary (incl. 1-item decline) and rejection of 2-item."""
    # Exact 1-item decline per 10k interval (118/128 -> 117/128 -> 116/128), all >= 0.90 -> PASS.
    hist_1drop = {40000: 118 / 128, 50000: 117 / 128, 60000: 116 / 128}
    assert ec6_x4r.slice_meets_criterion(hist_1drop, 60000) is True
    # Cannot use plateau branch before 60k.
    hist_early = {30000: 118 / 128, 40000: 117 / 128, 50000: 116 / 128}
    assert ec6_x4r.slice_meets_criterion(hist_early, 50000) is False

    # 2-item decline on one interval (118/128 -> 116/128) -> FAIL (blocks signed-gain loophole).
    hist_2drop = {40000: 118 / 128, 50000: 116 / 128, 60000: 116 / 128}
    assert ec6_x4r.slice_meets_criterion(hist_2drop, 60000) is False

    # Drop below 0.90 (115/128 = 0.8984375) -> FAIL even with 1-item step.
    hist_low = {40000: 117 / 128, 50000: 116 / 128, 60000: 115 / 128}
    assert ec6_x4r.slice_meets_criterion(hist_low, 60000) is False


def test_input_fp_family_invariance_duplicates_order_and_6query_swap() -> None:
    """Verify cross-family input_fp, duplicate preservation, 6-query swap, and graph_fp (#6514)."""
    rng = np.random.default_rng(123456)
    stats: dict[str, object] = {}
    ep = ec6._gen_single_episode("d1_7of8", "train", rng, 0, stats)

    # Family, slice_name, label, and target changes yield identical model-input fingerprint.
    ep_q8 = replace(ep, family="Q8", slice_name="d2_hop1", target=7, label="abstain")
    assert ec6_x4r.input_fp(ep) == ec6_x4r.input_fp(ep_q8)

    # Observation permutation invariance + duplicate preservation (multiset, not set).
    obs = list(ep.observations)
    assert ec6_x4r.input_fp(ep) == ec6_x4r.input_fp(
        replace(ep, observations=tuple(reversed(obs)))
    )
    assert ec6_x4r.input_fp(ep) != ec6_x4r.input_fp(
        replace(ep, observations=tuple(obs + [obs[0]]))
    )

    # Binding-swap pair flattens ALL 6 evaluated queries (ec6.py:161-162).
    sw = ec6._gen_pair_episode("pair_d2_binding_swap", "train", rng, 0, stats)
    fps = ec6_x4r.flatten_pair_input_fps(sw)
    assert len(fps) == 6
    for idx, q_ep in enumerate(list(sw.side_a) + list(sw.side_b)):
        mut = replace(q_ep, family="Q8", target=(q_ep.target + 1) % 8)
        assert ec6_x4r.input_fp(mut) == fps[idx]

    # Graph fingerprint is episode-independent.
    ds = ec6._build_downstream_graphs([ep], np.random.default_rng(77), use_target=True, k=12)
    g1 = ec6_x4r.graph_fp(ds.node_ids[0], ds.op_ids[0], ds.fields[0], int(ds.start[0]))
    f_mut = ds.fields[0].copy()
    f_mut[0, 1] = (int(f_mut[0, 1]) + 1) % 12
    g2 = ec6_x4r.graph_fp(ds.node_ids[0], ds.op_ids[0], f_mut, int(ds.start[0]))
    assert g1 != g2


def _make_fake_core_fixture(tmp_path: Path, seeds: tuple[int, ...]) -> dict[int, dict[str, object]]:
    """Build deterministic B6b-B core checkpoints + matching binding table for tests."""
    bindings: dict[int, dict[str, object]] = {}
    for c_seed in seeds:
        base_b = ec6_x4r.CORE_BINDINGS[c_seed]
        core_seed = int(base_b["core_seed"])
        cell_name = str(base_b["cell_name"])
        cdir = tmp_path / cell_name
        cdir.mkdir(parents=True, exist_ok=True)
        core = ec6_run.build_analytical_b6b(core_seed, "cpu")
        pt_p = cdir / "final.pt"
        rep_p = cdir / "report.json"
        torch.save(core.state_dict(), pt_p)
        rep_p.write_text(json.dumps({"seed": core_seed, "arm": "B6b-B"}) + "\n")
        bindings[c_seed] = {
            "core_seed": core_seed,
            "cell_name": cell_name,
            "report_sha256": ec6_run.sha256_file(rep_p),
            "final_pt_sha256": ec6_run.sha256_file(pt_p),
        }
    return bindings


def test_binding_hash_mismatch_refusal(tmp_path: Path) -> None:
    """Verify report.json or final.pt hash mismatch and unknown seed raise before load."""
    bindings = _make_fake_core_fixture(tmp_path, (891611,))
    core, meta = ec6_x4r.verify_and_load_bound_core(tmp_path, 891611, "cpu", bindings=bindings)
    assert meta["core_seed"] == 891601
    assert isinstance(core, torch.nn.Module)
    assert ec6.count_params(core) == 220

    # Against real locked CORE_BINDINGS, synthetic fixture MUST fail hash check immediately.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ec6_x4r.verify_and_load_bound_core(tmp_path, 891611, "cpu")

    # Tamper report.json -> refused before torch.load.
    rep_p = tmp_path / "ec4-s2-891601-B6b-B" / "report.json"
    orig_rep = rep_p.read_text()
    rep_p.write_text('{"tampered": true}\n')
    with pytest.raises(ValueError, match="report.json SHA-256 mismatch"):
        ec6_x4r.verify_and_load_bound_core(tmp_path, 891611, "cpu", bindings=bindings)
    rep_p.write_text(orig_rep)

    # Tamper final.pt -> refused before torch.load.
    pt_p = tmp_path / "ec4-s2-891601-B6b-B" / "final.pt"
    pt_p.write_bytes(pt_p.read_bytes() + b"x")
    with pytest.raises(ValueError, match="final.pt SHA-256 mismatch"):
        ec6_x4r.verify_and_load_bound_core(tmp_path, 891611, "cpu", bindings=bindings)

    # Unknown confirmation seed -> refused.
    with pytest.raises(ValueError, match="No locked core binding"):
        ec6_x4r.verify_and_load_bound_core(tmp_path, 891699, "cpu", bindings=bindings)


def test_pilot_zero_held_out_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Assert pilot NEVER touches val/test tables, generate_eval_suite, or overlap check."""
    orig_pick = ec6._pick_table

    def _guard_pick(family: str, rng: np.random.Generator, *, group_only: bool = False):
        if family != "train":
            raise AssertionError(f"Pilot attempted non-train family access: {family!r}")
        return orig_pick(family, rng, group_only=group_only)

    def _forbid_eval(*args: object, **kwargs: object) -> object:
        raise AssertionError("Pilot must never call ec6.generate_eval_suite")

    def _forbid_overlap(*args: object, **kwargs: object) -> object:
        raise AssertionError("Pilot must never call run_sealed_overlap_check")

    monkeypatch.setattr(ec6, "_pick_table", _guard_pick)
    monkeypatch.setattr(ec6, "generate_eval_suite", _forbid_eval)
    monkeypatch.setattr(ec6_x4r, "run_sealed_overlap_check", _forbid_overlap)

    out_p = tmp_path / "pilot_smoke.json"
    rep = ec6_x4r.run_pilot(out_p, device="cpu", smoke=True)
    assert rep["schema"] == ec6_x4r.SCHEMA_PILOT
    assert rep["status"] == "completed"
    assert rep["arm"] == "transformer-inducer"
    assert rep["data_scope"] == "train_family_only_zero_held_out"
    assert out_p.is_file()
    loaded = json.loads(out_p.read_text())
    assert loaded["status"] == "completed"
    for s in ec6_x4r.PILOT_DEV_SEEDS:
        ck1 = loaded["per_seed"][str(s)]["1"]
        assert set(ck1["slices"].keys()) == set(ec6.SLICES_TRAIN)
        assert set(ck1["pairs"].keys()) == set(ec6.SLICES_PAIR)
        assert "ce_minus_slice_prior" in ck1["slices"]["d1_7of8"]
        assert "paired_decision_flip_rate" in ck1["pairs"]["pair_cf_changed"]


def test_prelock_calibrate_project_and_lock_gating(tmp_path: Path) -> None:
    """Verify pre-lock calibration/projection refuse confirm seeds & confirmation refuses unlock."""
    with pytest.raises(ValueError, match="reserved confirmation seed"):
        ec6_x4r.calibrate_cpu_x4r(891611, smoke=True)
    with pytest.raises(ValueError, match="reserved confirmation seed"):
        ec6_x4r.project_cost_x4r("cpu", seed=891611, smoke=True)

    cal = ec6_x4r.calibrate_cpu_x4r(ec6_x4r.CALIB_SEED, smoke=True)
    assert cal["calibration_ok"] is True
    assert cal["reserved_confirm_seeds_accessed"] is False
    assert cal["overlap_checker_unit_tests"]["all_ok"] is True

    proj = ec6_x4r.project_cost_x4r("cpu", seed=ec6_x4r.PROJECT_SEED, smoke=True)
    assert proj["reserved_confirm_seeds_accessed"] is False
    assert "worst_case_100k_total_min" in proj["component_0_pilot_separate"]
    assert set(proj["prepriced_confirmation_menus_8_seeds_min"].keys()) == {"A", "B", "C"}
    c_60 = proj["prepriced_confirmation_menus_8_seeds_min"]["C"]["60000"]
    for k in (
        "c1_train_steps_min",
        "c2_setup_data_gen_min",
        "c3_eval_singles_pairs_2snap_min",
        "c4_downstream_b6b_2snap_min",
        "c5_verify_recount_2snap_min",
    ):
        assert k in c_60

    # Confirmation refuses missing, unapproved, or invalid lock files.
    missing = tmp_path / "missing_lock.json"
    with pytest.raises(ValueError, match="Missing required X4-R lock file"):
        ec6_x4r.validate_lock_file(missing, smoke=True)

    bad_lock = tmp_path / "bad_lock.json"
    bad_lock.write_text(
        json.dumps(
            {
                "schema": ec6_x4r.SCHEMA_LOCK,
                "decision": "lock",
                "user_approved": False,
                "H_final": 24,
                "menu": "C",
                "primary_arm": "transformer-inducer",
                "shuffle_primary_arm": "shuffle-ablation-transformer",
                "pilot_receipt_sha256": "0" * 64,
                "confirm_seeds": [891611, 891612],
            }
        )
    )
    with pytest.raises(ValueError, match="user_approved=true"):
        ec6_x4r.validate_lock_file(bad_lock, smoke=True)


def test_smoke_confirmation_run_verify_and_4k_qualification(tmp_path: Path) -> None:
    """Exercise sealed overlap, paired 4k+H_final snapshots, tamper detection, and 4k caveat."""
    core_dir = tmp_path / "cores"
    bindings = _make_fake_core_fixture(core_dir, (891611, 891612))

    ov = ec6_x4r.run_sealed_overlap_check((891611, 891612), smoke=True)
    assert ov["overlap_ok"] is True
    assert ov["input_fp_overlap_count"] == 0
    assert ov["target_graph_fp_overlap_count"] == 0
    assert ov["retained_graph_fp_overlap_count"] == 0

    lock = {
        "schema": ec6_x4r.SCHEMA_LOCK,
        "decision": "lock",
        "user_approved": True,
        "H_final": 24,
        "menu": "C",
        "primary_arm": "transformer-inducer",
        "shuffle_primary_arm": "shuffle-ablation-transformer",
        "pilot_receipt_sha256": "a" * 64,
        "confirm_seeds": [891611, 891612],
    }
    lock_p = tmp_path / "lock.json"
    lock_p.write_text(json.dumps(lock))
    assert ec6_x4r.validate_lock_file(lock_p, smoke=True)["H_final"] == 24

    run_root = tmp_path / "run_root"
    plan = ec6_x4r._confirm_seed_plan(891611, lock, "cpu", smoke=True)
    plan["core_report_sha256"] = bindings[891611]["report_sha256"]
    plan["core_final_pt_sha256"] = bindings[891611]["final_pt_sha256"]

    ec6_x4r.run_confirm_seed_cell(run_root, core_dir, plan, bindings=bindings)
    cell_dir = run_root / plan["name"]
    row = ec6_x4r.recount_confirm_seed_cell(cell_dir, core_dir, plan, bindings=bindings)
    assert row["core_binding"]["core_seed"] == 891601
    assert ec6_x4r.SHUFFLE_PRIMARY_ARM in row["snapshot_final"]["singles"]
    assert row["snapshot_final"]["controls"]["removed_target_all_arms_ok"] is True

    # Aggregate decision qualifies paired deltas if 4k controls fail (#6500).
    row_bad4k = json.loads(json.dumps(row))
    row_bad4k["snapshot_4k"]["controls"]["seed_valid"] = False
    dec_bad = ec6_x4r.aggregate_x4r_decision([row_bad4k], ov, "C")
    assert dec_bad["paired_deltas_validated"] is False
    assert (
        dec_bad["arms"]["transformer-inducer"]["paired_deltas_status"]
        == "descriptive_only_unvalidated_4k"
    )

    # Tampering with saved singles_final.npz MUST fail verify recount.
    sp = cell_dir / "singles_final.npz"
    sp.write_bytes(sp.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ec6_x4r.recount_confirm_seed_cell(cell_dir, core_dir, plan, bindings=bindings)


def test_two_snapshot_exact_parity_with_ec6_train() -> None:
    """Verify _train_two_snapshots matches ec6.train_model_on_pool bit-for-bit at snap_4k."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pool, _ = ec6.generate_train_pool(891611, per_slice=ec6.SMOKE_POOL_PER_SLICE, group_only=False)
    m_ref = ec6.build_inducer("transformer-inducer", 891611, "cpu")
    ec6.train_model_on_pool(
        m_ref, "transformer-inducer", pool, 891611, 8, 16, "cpu", lambda _: None
    )
    m_x4r = ec6.build_inducer("transformer-inducer", 891611, "cpu")
    snap_4k, _, _ = ec6_x4r._train_two_snapshots(
        m_x4r, "transformer-inducer", pool, 891611, 8, 16, 16, "cpu"
    )
    ref_sd = m_ref.state_dict()
    assert set(snap_4k.keys()) == set(ref_sd.keys())
    for k in ref_sd:
        assert torch.equal(snap_4k[k], ref_sd[k]), f"weight mismatch at {k}"
