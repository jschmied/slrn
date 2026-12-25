"""Unit tests for Exp 5: autonomous HALT plug-in heads and post-STOP drift diagnostics."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from slrn import exp5_halt, exp5_run


def test_plug_in_contract_all_halt_heads():
    """All 4 HALT head families satisfy the exact #5855/#5861 contract: [B,1] + [B,12] -> [B]."""
    hr = torch.rand(7, 1)
    h_new = torch.nn.functional.normalize(torch.randn(7, 12), dim=-1)
    for fam in exp5_halt.HEAD_FAMILIES:
        head = exp5_halt.build_halt_head(fam, seed=3)
        out = head(hr, h_new)
        assert out.shape == (7,), f"{fam} wrong shape {out.shape}"
        assert torch.isfinite(out).all()


def test_analytic_so4x3_homomorphism_and_exact_halt_zero_error():
    """Analytic D4 SO4x3 core + exact HALT achieves 1.000 stop and answer on d3-8."""
    cell = exp5_halt.StandaloneHaltCell("exact", "halt_bce", seed=1).eval()
    batch = exp5_halt.generate_halt_batch(
        seed=11, k=16, lengths_choices=(3, 4, 5, 6, 7, 8), count=64, noise_mode="clean_slot", novel=True
    )
    with torch.no_grad():
        out = cell(batch["ops_seq"], batch["halt_read_seq"])
    diag = exp5_halt.halt_diagnostics(
        out["raw_h"], out["raw_logits"], out["raw_halt_logits"], batch["lengths"], batch["answer"]
    )
    assert diag["exact_stop_acc"] == 1.0
    assert diag["joint_stop_and_answer_acc"] == 1.0
    assert diag["premature_rate"] == 0.0 and diag["overshoot_rate"] == 0.0 and diag["cap_miss_rate"] == 0.0
    # Without latch, unmasked post-STOP drift is substantial!
    assert diag["post_stop_state_l2_mean"] > 0.25
    assert diag["post_stop_answer_flip_rate"] > 0.5


def test_so4_latch_eliminates_unmasked_post_stop_drift():
    """With exact HALT + high latch_gain, unmasked post-STOP drift collapses to ~0."""
    cell = exp5_halt.StandaloneHaltCell("exact", "halt_bce_so4_latch", seed=1).eval()
    with torch.no_grad():
        cell.latch_gain.fill_(10.0)
        batch = exp5_halt.generate_halt_batch(
            seed=12, k=16, lengths_choices=(3, 4, 5, 6, 7, 8), count=64, noise_mode="clean_slot", novel=True
        )
        out = cell(batch["ops_seq"], batch["halt_read_seq"])
    diag = exp5_halt.halt_diagnostics(
        out["raw_h"], out["raw_logits"], out["raw_halt_logits"], batch["lengths"], batch["answer"]
    )
    assert diag["joint_stop_and_answer_acc"] == 1.0
    assert diag["post_stop_state_l2_max"] < 5e-3
    assert diag["post_stop_answer_flip_rate"] == 0.0


def test_smoke_verify_and_tamper_rejection(tmp_path: Path):
    """End-to-end smoke -> verify replay round-trip and tamper rejection."""
    out = tmp_path / "exp5-smoke"
    exp5_run.run_exp5("smoke", out)
    rsha = exp5_run.sha(out / "report.json")
    v = exp5_run.verify_dir(out, rsha, replay_n=2)
    assert v["seals_valid"] is True and v["max_abs_diff"] < 1e-6

    p = out / "rows.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(ValueError, match="file seal mismatch"):
        exp5_run.verify_dir(out, rsha)
