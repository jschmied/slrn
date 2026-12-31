"""I-035s-L tests on synthetic fixtures (smoke seed 891818 only; never the panel seed)."""

import numpy as np
import pytest
import torch

from slrn import ec7_preflight as pre
from slrn import i035s_ldiag as ld


class OracleArm(ld.mod.BaseEC7Arm):
    """Exact SU(2) left multiplication: state = quaternion, op = log vector."""

    def encode_init(self, s0):
        return s0

    def step_state(self, state, op):
        q = pre.lift_su2(op.double().numpy())
        return torch.from_numpy(pre.quat_mul(q, state.double().numpy())).float()

    def decode_state(self, state):
        return state


class OffsetArm(OracleArm):
    """Applies op then a fixed extra rotation c: a fitted left factor should be c * g."""

    C = pre.lift_su2(np.array([0.3, -0.2, 0.1]))

    def step_state(self, state, op):
        nxt = super().step_state(state, op).double().numpy()
        return torch.from_numpy(pre.quat_mul(np.broadcast_to(self.C, nxt.shape), nxt)).float()


@pytest.fixture(scope="module")
def panel():
    return ld.build_panel(ld.SMOKE_SEED, n_fit=24, n_test=20, n_ops=10, n_drift=12)


def test_fit_left_recovers_exact_factor():
    rng = np.random.default_rng(ld.SMOKE_SEED)
    a = pre.sample_haar_su2(rng, (5,))
    x = pre.sample_haar_su2(rng, (5, 30))
    y = pre.quat_mul(a[:, None], x)
    assert np.max(pre.su2_angle_deg(ld.fit_left(x, y), a)) < 1e-4


def test_panel_ops_are_val_and_starts_disjoint(panel):
    for k in ("val_single", "main_g", "main_h", "same_axis_g", "same_axis_h", "neg_inverse_g"):
        assert np.all(pre.classify_t2_quat(panel[k]) == 1)
    assert np.all(pre.classify_t2_quat(panel["drift_ops"].reshape(-1, 4)) == 1)
    d = pre.su2_angle_deg(panel["x_fit"][:, None], panel["x_test"][None])
    assert np.min(d) > 0.0


def test_neg_inverse_hg_is_minus_one_and_axis_masked(panel):
    hg = ld._ops_for(panel, "neg_inverse_hg")
    assert np.allclose(hg, [[-1.0, 0.0, 0.0, 0.0]] * hg.shape[0], atol=1e-9)
    r = ld.fit_section(OracleArm(), panel, "neg_inverse_hg")
    assert r["axis_masked"] == hg.shape[0]
    assert r["axis_err_deg"] == {"n": 0}
    assert r["fitted_a_vs_truth"]["SU2"]["max"] < 0.05


def test_oracle_is_exact_everywhere(panel):
    r = ld.diagnose(OracleArm(), panel, lbil=False)
    assert r["k0_reconstruction"]["SU2"]["max"] < 0.05
    for st in ld.STRATA:
        f = r["fit"][st]
        assert f["heldout_fit_residual"]["SU2"]["max"] < 0.05
        assert f["actual_vs_truth"]["SU2"]["max"] < 0.05
    for pr in ("main", "same_axis", "neg_inverse"):
        c = r["composition"][pr]
        assert c["actual_law_err"]["SU2"]["max"] < 0.05
        assert c["predicted_law_err"]["SU2"]["max"] < 0.05
    assert r["drift"]["steps"][-1]["full"]["SU2"]["max"] < 0.1


def test_offset_arm_fit_exact_but_law_breaks(panel):
    r = ld.diagnose(OffsetArm(), panel, lbil=False)
    f = r["fit"]["val_single"]
    assert f["heldout_fit_residual"]["SU2"]["max"] < 0.05      # still an exact left product
    assert f["fitted_a_vs_truth"]["SU2"]["p50"] > 10.0          # but the wrong one
    c = r["composition"]["main"]
    # predicted law error from single-op fits explains the actual law error per sample
    assert c["actual_minus_predicted_law_SU2"]["max"] < 0.05
    assert c["actual_law_err"]["SU2"]["p50"] > 10.0
    # restart error equals full error at step 1
    s1 = r["drift"]["steps"][0]
    assert abs(s1["full"]["SU2"]["p50"] - s1["restart"]["SU2"]["p50"]) < 1e-6


def test_axis_error_masks_identity():
    a = np.array([[1.0, 0.0, 0.0, 0.0], [np.cos(0.5), np.sin(0.5), 0.0, 0.0]])
    t = np.array([[1.0, 0.0, 0.0, 0.0], [np.cos(0.5), 0.0, np.sin(0.5), 0.0]])
    e, valid = ld.axis_err_deg(a, t)
    assert valid.tolist() == [False, True]
    assert abs(e[1] - 90.0) < 1e-6


def test_refuses_registered_and_used_seeds(tmp_path):
    for sd in (ld.dg.DIAG_SEED, ld.dg.SMOKE_DIAG_SEED, ld.SMOKE_SEED,
               next(iter(ld.s.FORBIDDEN_FORMAL_SEEDS))):
        with pytest.raises(ValueError, match="Refusing seed"):
            ld.run(tmp_path, tmp_path / "o.json", sd)


def test_no_draw_before_checks(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text("{}")

    def boom(*a, **k):
        raise AssertionError("panel drawn before checks")

    monkeypatch.setattr(ld, "build_panel", boom)
    with pytest.raises(ValueError, match="published I-035s manifest"):
        ld.run(tmp_path, tmp_path / "o.json")
