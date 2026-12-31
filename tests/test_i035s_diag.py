"""I-035s-d tests on synthetic fixtures (smoke seed 891788 only; never the diagnostic seed)."""

import numpy as np
import pytest
import torch

from slrn import ec7_preflight as pre
from slrn import i035s_diag as d


class OracleArm(d.mod.BaseEC7Arm):
    """Exact SU(2) left multiplication: state = quaternion, op = log vector."""

    def encode_init(self, s0):
        return s0

    def step_state(self, state, op):
        q = torch.from_numpy(pre.lift_su2(op.double().numpy()))
        return torch.from_numpy(pre.quat_mul(q.numpy(), state.double().numpy())).float()

    def decode_state(self, state):
        return state


class ConstArm(OracleArm):
    def decode_state(self, state):
        return torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(state.shape[0], 4)


@pytest.fixture(scope="module")
def panel():
    return d.build_panel(d.SMOKE_DIAG_SEED, n_suf=12, n_start=4, kmax=16)


def test_panel_ops_are_val(panel):
    assert np.all(pre.classify_t2_quat(panel["q_suf"].reshape(-1, 4)) == 1)
    assert np.all(pre.classify_t2_quat(panel["g"]) == 1)
    assert np.all(pre.classify_t2_quat(panel["h"]) == 1)
    assert np.all(pre.classify_t2_quat(panel["q_suf2"].reshape(-1, 4)) == 1)


def test_oracle_matches_truth(panel):
    r = d.diagnose(OracleArm(), panel)
    for k in d.K_LIST:
        row = r["q1"][f"k{k}"]
        assert row["truth_error"]["SU2"]["p95"] < 0.05
        a = row["across_starts_fixed_suffix"]
        assert abs(a["decoded"]["SU2"]["mean"] - a["truth"]["SU2"]["mean"]) < 0.05
    assert r["q1"]["k0"]["across_suffixes_fixed_start"]["truth"]["SU2"]["mean"] < 1e-9
    assert r["q2"]["step1_full_equals_restart_max_abs"] < 1e-6
    assert r["q2"]["law"]["k4"]["law_consist"]["SU2"]["p95"] < 0.05


def test_left_multiplication_preserves_start_distances(panel):
    r = d.diagnose(OracleArm(), panel)
    t0 = r["q1"]["k0"]["across_starts_fixed_suffix"]["truth"]["SU2"]["mean"]
    t16 = r["q1"]["k16"]["across_starts_fixed_suffix"]["truth"]["SU2"]["mean"]
    assert abs(t0 - t16) < 1e-6


def test_constant_output_has_zero_decoded_spread(panel):
    r = d.diagnose(ConstArm(), panel)
    row = r["q1"]["k4"]
    assert row["across_starts_fixed_suffix"]["decoded"]["SU2"]["mean"] < 1e-9
    assert row["across_suffixes_fixed_start"]["decoded"]["SU2"]["mean"] < 1e-9
    assert row["across_starts_fixed_suffix"]["hidden_l2"]["mean"] > 0.1


def test_refuses_registered_seeds(tmp_path):
    for bad in (891775, 891771, 891701, 891783, 891784, 891785, 891786):
        with pytest.raises(ValueError):
            d.run(tmp_path, tmp_path / "out.json", seed=bad)


class SuffixOnlyArm(OracleArm):
    """Ignores the start: every rollout begins at the identity."""

    def encode_init(self, s0):
        return torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(s0.shape[0], 4).clone()


class ZeroArm(OracleArm):
    def decode_state(self, state):
        return torch.zeros(state.shape[0], 4)


def test_suffix_only_erases_starts_keeps_suffix_spread(panel):
    r = d.diagnose(SuffixOnlyArm(), panel)
    row = r["q1"]["k4"]
    assert row["across_starts_fixed_suffix"]["decoded"]["SU2"]["mean"] < 1e-6
    assert row["across_suffixes_fixed_start"]["decoded"]["SU2"]["mean"] > 30.0
    assert abs(row["across_suffixes_fixed_start"]["decoded"]["SU2"]["mean"]
               - row["across_suffixes_fixed_start"]["truth"]["SU2"]["mean"]) < 0.05
    assert row["state"]["within_suffix_pca"]["effective_rank"]["mean"] == 0.0


def test_zero_norm_prediction_scores_180(panel):
    r = d.diagnose(ZeroArm(), panel)
    te = r["q1"]["k1"]["truth_error"]
    assert te["SU2"]["p50"] == 180.0 and te["zero_vec_rate"] == 1.0
    assert r["q1"]["k1"]["decoded_zero_vec_rate"] == 1.0


def test_within_suffix_rank_bounded(panel):
    r = d.diagnose(OracleArm(), panel)
    pca = r["q1"]["k4"]["state"]["within_suffix_pca"]
    assert pca["max_rank"] == panel["q_start"].shape[0] - 1
    assert pca["effective_rank"]["p95"] <= pca["max_rank"] + 1e-9


def test_refuses_unpinned_manifest(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="published"):
        d.run(tmp_path, tmp_path / "out.json", seed=d.SMOKE_DIAG_SEED)


class MixedZeroArm(OracleArm):
    """Zero output for every other row."""

    def decode_state(self, state):
        out = state.clone()
        out[::2] = 0.0
        return out


def test_mixed_zero_outputs_excluded_from_spreads_and_score_180(panel):
    r = d.diagnose(MixedZeroArm(), panel)
    row = r["q1"]["k1"]
    sp = row["across_starts_fixed_suffix"]["decoded"]
    assert 0 < sp["valid_pairs"] < sp["total_pairs"]
    assert row["truth_error"]["zero_vec_rate"] == 0.5
    assert row["truth_error"]["SU2"]["p95"] == 180.0


def test_all_zero_spread_undefined(panel):
    sp = d.diagnose(ZeroArm(), panel)["q1"]["k1"]["across_starts_fixed_suffix"]["decoded"]
    assert sp["valid_pairs"] == 0 and sp["SU2"] is None


def test_no_draw_before_checks(tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "docs/results/ec7s-i035s-2026-12-31"
    for f in src.glob("*.json"):
        shutil.copy(f, tmp_path / f.name)
    calls = []
    monkeypatch.setattr(d, "build_panel", lambda *a, **k: calls.append(1))
    with pytest.raises(FileNotFoundError):  # checkpoints absent: must fail before any draw
        d.run(tmp_path, tmp_path / "out.json", seed=d.SMOKE_DIAG_SEED)
    (tmp_path / "manifest.json").write_text((tmp_path / "manifest.json").read_text() + " ")
    with pytest.raises(ValueError, match="published"):
        d.run(tmp_path, tmp_path / "out.json", seed=d.SMOKE_DIAG_SEED)
    assert calls == []
