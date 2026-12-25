"""Unit tests for Exp 4: M8b protected record memory capacity/stress grid."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from slrn import exp4, exp4_run


def test_graph_generation_all_k_and_traversals():
    """All K in {4,8,16,32} and traversals verify cleanly against the indexed oracle."""
    for k in exp4.K_VALUES:
        for trav in ("ordinary", "fork", "cycle_revisit"):
            g = exp4.generate_graphs(seed=101 + k, k=k, traversal=trav, count=8)
            assert g["fields"].shape == (8, k, 4)
            assert (g["lengths"] >= 3).all()
    g_long = exp4.generate_graphs(seed=202, k=16, traversal="long_revisit_32", count=8)
    assert (g_long["lengths"] == 30).all()


def test_m8b_exactness_and_near_dup_stream_vs_static_separation():
    """M8b holds 1.000 at K=32 corr_09 & near_dup_990; stream collides at 0.9995 while static holds."""
    g = exp4.generate_graphs(seed=7, k=32, traversal="fork", count=16)

    # Correlated rho=0.9: both M8b stream and static hold 1.000 strict; additive collapses
    k_c9 = exp4.generate_keys(7, "corr_09", 32, g, torch.float64)
    v_c9 = exp4.build_payloads(k_c9, g["fields"])
    r_add = exp4.evaluate_multihop(exp4.build_store("additive", k_c9, v_c9), k_c9, v_c9, g, eps=0.0)
    r_str = exp4.evaluate_multihop(exp4.build_store("m8b_dual_stream", k_c9, v_c9), k_c9, v_c9, g, eps=0.0)
    r_sta = exp4.evaluate_multihop(exp4.build_store("m8b_dual_static", k_c9, v_c9), k_c9, v_c9, g, eps=0.0)
    assert r_str["strict_pair_acc"] == 1.0
    assert r_sta["strict_pair_acc"] == 1.0
    assert r_add["strict_pair_acc"] < 0.25

    # Near-dup 0.990 (< tau=0.999): stream holds 1.000
    k_990 = exp4.generate_keys(7, "near_dup_990", 32, g, torch.float64)
    v_990 = exp4.build_payloads(k_990, g["fields"])
    r_990 = exp4.evaluate_multihop(exp4.build_store("m8b_dual_stream", k_990, v_990), k_990, v_990, g, eps=0.0)
    assert r_990["strict_pair_acc"] == 1.0

    # Near-dup 0.9995 (>= tau=0.999): streaming matcher collides, static ceiling holds 1.000
    k_9995 = exp4.generate_keys(7, "near_dup_9995", 32, g, torch.float64)
    v_9995 = exp4.build_payloads(k_9995, g["fields"])
    r_str_nd = exp4.evaluate_multihop(exp4.build_store("m8b_dual_stream", k_9995, v_9995), k_9995, v_9995, g, eps=0.0)
    r_sta_nd = exp4.evaluate_multihop(exp4.build_store("m8b_dual_static", k_9995, v_9995), k_9995, v_9995, g, eps=0.0)
    assert r_str_nd["strict_pair_acc"] < 0.5
    assert r_sta_nd["strict_pair_acc"] == 1.0


def test_rank_deficient_finite_safety_and_cost_ledger_breakeven():
    """Rank-deficient keys stay 100% finite; cost ledger reports exact K>=33 break-even."""
    g = exp4.generate_graphs(seed=9, k=8, traversal="ordinary", count=8)
    k_rd = exp4.generate_keys(9, "rank_deficient", 8, g, torch.float32)
    v_rd = exp4.build_payloads(k_rd, g["fields"])
    for sname in exp4.STORES:
        res = exp4.evaluate_multihop(exp4.build_store(sname, k_rd, v_rd), k_rd, v_rd, g, eps=0.0)
        assert res["finite_rate"] == 1.0, f"{sname} produced nonfinite values"

    c_slot_32 = exp4.cost_ledger_entry("slot_hard", 32, bytes_per_float=4)
    c_m8_32 = exp4.cost_ledger_entry("m8b_dual_stream", 32, bytes_per_float=4)
    assert c_slot_32["resident_bytes_readonly"] == 19584
    assert c_m8_32["resident_bytes_readonly"] == 20160
    assert c_m8_32["resident_bytes_mutable"] == 20160 + 2 * 4 * 32 * 48
    assert c_m8_32["slot_breakeven_k"] > 32.9 and c_m8_32["slot_breakeven_k"] < 33.0


def test_smoke_verify_and_tamper_rejection(tmp_path: Path):
    """End-to-end smoke -> verify replay round-trip and tamper rejection."""
    out = tmp_path / "exp4-smoke"
    exp4_run.run_grid("smoke", out)
    rsha = exp4_run.sha(out / "report.json")
    v = exp4_run.verify_dir(out, rsha, replay_samples=4)
    assert v["seals_valid"] is True
    assert v["max_abs_diff"] == 0.0

    # Tamper with rows.json -> verify must fail
    p = out / "rows.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(ValueError, match="file seal mismatch"):
        exp4_run.verify_dir(out, rsha)
