"""Unit tests for Track B M8b protected associative memory in selective operations."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from data.selective import streams
from slrn import m8b, m8b_run


def test_equicorrelated_keys_and_dual_biorthogonality_fp64():
    """Exact bi-orthogonal dual satisfies K^T U = I to ~1e-14 even at rho=0.9."""
    a = m8b.equicorrelated_keys(24, 32, 0.9, dtype=torch.float64)
    gram = a @ a.T
    off = gram[~torch.eye(24, dtype=torch.bool)]
    assert torch.allclose(torch.diag(gram), torch.ones(24, dtype=torch.float64), atol=1e-14)
    assert torch.allclose(off, torch.full_like(off, 0.9), atol=1e-14)

    k_buf = a[:6].unsqueeze(0)  # (1, 6, 32)
    active = torch.ones((1, 6), dtype=torch.bool)
    u_bank = m8b.precompute_dual_bank(k_buf, active, mode="dual", eps=1e-6)
    prod = torch.bmm(k_buf, u_bank.transpose(1, 2))[0]
    err = (prod - torch.eye(6, dtype=torch.float64)).abs().max().item()
    assert err < 1e-13, f"K^T U != I, max err={err}"


def test_stepwise_qr_vs_cached_dual_bank_exact_parity():
    """Cached U_buf matches per-step 2-pass MGS QR recompute to machine precision."""
    for dtype, tol in ((torch.float64, 1e-13), (torch.float32, 1e-5)):
        model = m8b.SelectiveM8b("m8_dual_match", "R2_09", seed=42).to(dtype).eval()
        a = model.addresses()
        v_tab = model.value.tanh() / 4.0
        t_tab = model.transitions()

        rng = np.random.default_rng(7)
        b, n, length = 8, 3, 64
        keys = torch.as_tensor(np.array([rng.choice(24, size=n, replace=False) for _ in range(b)]), dtype=torch.long)
        vals = torch.as_tensor(rng.integers(8, size=(b, n)), dtype=torch.long)
        slot_seq = torch.as_tensor(rng.integers(n, size=(b, length)), dtype=torch.long)
        targets = keys.gather(1, slot_seq)
        ops = torch.as_tensor(rng.integers(6, size=(b, length)), dtype=torch.long)

        with torch.no_grad():
            out_cached = model.run_episode(
                a[keys], v_tab[vals], a[targets], t_tab[ops], a[keys],
                true_target_slots=slot_seq, stepwise_qr=False,
            )
            out_step = model.run_episode(
                a[keys], v_tab[vals], a[targets], t_tab[ops], a[keys],
                true_target_slots=slot_seq, stepwise_qr=True,
            )
        diff = (out_cached["logits"] - out_step["logits"]).abs().max().item()
        assert diff < tol, f"dtype={dtype} cached vs stepwise diff={diff}"
        assert out_cached["slot_hits"].item() == float(b * length)


def test_iterated_isometry_dual_vs_ridge_contraction_at_rho09():
    """Verify the pre-registered mechanism: m8_dual preserves norm over L=128 while m8_ridge contracts."""
    model_dual = m8b.SelectiveM8b("m8_dual_match", "R2_09", seed=11).double().eval()
    model_ridge = m8b.SelectiveM8b("m8_ridge", "R2_09", seed=11).double().eval()
    model_ridge.load_state_dict(model_dual.state_dict())

    a = model_dual.addresses()
    v_tab = model_dual.value.tanh() / 4.0
    # Construct 90-degree SO(4) rotations (non-identity, so (1-c)h + c*R(h) strictly contracts)
    rot = torch.zeros((1, 3, 4, 4), dtype=torch.float64)
    for l in range(3):
        rot[0, l, 0, 1] = -1.0
        rot[0, l, 1, 0] = 1.0
        rot[0, l, 2, 3] = -1.0
        rot[0, l, 3, 2] = 1.0

    keys = torch.tensor([[0, 1, 2]], dtype=torch.long)
    vals = torch.tensor([[0, 1, 2]], dtype=torch.long)
    length = 128
    slot_seq = torch.zeros((1, length), dtype=torch.long)  # always hit slot 0
    targets = keys.gather(1, slot_seq)
    op_mats = rot.unsqueeze(1).expand(1, length, 3, 4, 4)

    with torch.no_grad():
        init_norm0 = v_tab[0].norm().item()
        out_dual = model_dual.run_episode(a[keys], v_tab[vals], a[targets], op_mats, a[keys], true_target_slots=slot_seq)
        out_ridge = model_ridge.run_episode(a[keys], v_tab[vals], a[targets], op_mats, a[keys], true_target_slots=slot_seq)

    dual_norm0 = out_dual["terminal"][0, 0].norm().item()
    ridge_norm0 = out_ridge["terminal"][0, 0].norm().item()
    # Dual preserves norm to machine precision; untouched slots 1,2 stay exact too
    assert abs(dual_norm0 - init_norm0) < 1e-12
    assert (out_dual["terminal"][0, 1] - v_tab[1]).norm().item() < 1e-12
    # Ridge contracts exponentially (c < 1 applied 128 times)
    assert ridge_norm0 < 0.05 * init_norm0, f"expected ridge contraction, got {ridge_norm0} vs {init_norm0}"


def test_autograd_and_welch_bound_in_r1():
    """R1 (d_key=8, V=24) respects Welch bound and yields finite non-zero gradients through M8b."""
    model = m8b.SelectiveM8b("m8_dual_match", "R1", seed=9)
    stats = m8b.key_gram_stats(model)
    assert stats["welch_lower_bound"] > 0.29
    assert stats["max_abs_offdiag"] >= stats["welch_lower_bound"] - 1e-6

    keys = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)
    vals = torch.tensor([[0, 2, 4], [1, 3, 5]], dtype=torch.long)
    targets = torch.tensor([[0, 1, 2, 0], [3, 4, 5, 3]], dtype=torch.long)
    ops = torch.tensor([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=torch.long)
    labels = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)

    logits = model(keys, vals, targets, ops, keys)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten())
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"nonfinite grad for {name}"
        assert p.grad.abs().sum().item() > 0.0, f"zero grad for {name}"


def test_neardup_and_eviction_stress_mechanisms():
    """Verify near-dup slot collision (match vs oracle), rank-deficient safety, and FIFO eviction."""
    book = {"op": np.arange(6), "value": np.arange(8), "answer": np.arange(8)}
    m_match = m8b.SelectiveM8b("m8_dual_match", "R2_09", seed=3).eval()
    m_oracle = m8b.SelectiveM8b("m8_dual_oracle", "R2_09", seed=3).eval()
    m_oracle.load_state_dict(m_match.state_dict())

    nd_match = m8b.eval_neardup_stress(m_match, book, seed=5, n_eval=16, length=8)
    nd_oracle = m8b.eval_neardup_stress(m_oracle, book, seed=5, n_eval=16, length=8)
    # Near-dup cos=0.9995 > tau=0.999 collides in matcher (slot_acc < 1) while oracle stays 1.0
    assert nd_match["near_dup_9995"]["slot_acc"] < 0.85
    assert nd_oracle["near_dup_9995"]["slot_acc"] == 1.0
    # Rank-deficient stays 100% finite
    assert nd_match["rank_deficient"]["finite_rate"] == 1.0
    assert nd_oracle["rank_deficient"]["finite_rate"] == 1.0

    # Eviction stress runs cleanly and prices cost ledger
    ev = m8b.eval_eviction_stress(m_match, book, seed=5, n_eval=16, n_write=8, length=8)
    assert ev["finite_rate"] == 1.0
    assert ev["evicted2_acc"] is not None
    c_delta = m8b.cost_ledger("delta", 8, 12)
    c_m8 = m8b.cost_ledger("m8_dual_match", 8, 12)
    assert c_m8["qr_method"] == "recomputed_2pass_mgs_qr"
    assert c_m8["write_flops"] > c_delta["write_flops"]
    assert c_m8["qr_workspace_bytes"] == 4 * m8b.R_MAX * 8


def test_smoke_verify_and_tamper_detection(tmp_path: Path):
    """End-to-end smoke -> verify round-trip and tamper rejection."""
    out = tmp_path / "smoke-R1"
    rep = m8b_run.run_cell("smoke", "R1", None, out, "cpu")
    rep_sha = m8b_run.sha(out / "report.json")
    v = m8b_run.verify_cell(out, rep_sha)
    assert v["seals_valid"] is True
    assert v["max_abs_diff"] == 0.0
    assert set(rep["fits"]["group"]) == set(m8b.ALL_ARMS)

    # Tamper with a saved logit npz -> verify must fail
    p = out / "delta-group-test.npz"
    p.write_bytes(p.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="file seal mismatch"):
        m8b_run.verify_cell(out, rep_sha)


def test_rep3_plan_and_compat_pin():
    """Verify --rep 3 gets a distinct non-overlapping seed and preserves rep 1/2 seeds."""
    p1 = m8b_run.make_plan("screen", "R1", 1, "cpu")
    p2 = m8b_run.make_plan("screen", "R1", 2, "cpu")
    p3 = m8b_run.make_plan("screen", "R1", 3, "cpu")
    assert (p1["seed"], p2["seed"], p3["seed"]) == (845300, 845400, 845500)
    with pytest.raises(ValueError, match="screen requires --rep 1, 2, or 3"):
        m8b_run.make_plan("screen", "R1", 4, "cpu")
    assert "d12400f3bf4b5a9c64821f6871bfd37e6ec7ef0e336730504d4d6d96d533afe3" in m8b_run.COMPAT_SOURCE_PINS
