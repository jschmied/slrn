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
    assert np.all(pre.classify_t2_quat(panel["g"]) == 1) and np.all(pre.classify_t2_quat(panel["h"]) == 1)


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
    for bad in (891775, 891771, 891701):
        with pytest.raises(ValueError):
            d.run(tmp_path, tmp_path / "out.json", seed=bad)
