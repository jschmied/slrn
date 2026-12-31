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
    assert r["axis_masked_truth"] == hg.shape[0]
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
    e, t_ok, a_ok = ld.axis_err_deg(a, t)
    assert t_ok.tolist() == [False, True] and a_ok.tolist() == [False, True]
    assert abs(e[1] - 90.0) < 1e-6


def _trap(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("panel drawn")

    monkeypatch.setattr(ld, "build_panel", boom)


def _log(tmp_path, text):
    p = tmp_path / "exposure.md"
    p.write_text(text)
    return p


def test_refuses_any_seed_but_the_panel_seed(tmp_path, monkeypatch):
    _trap(monkeypatch)
    monkeypatch.setattr(ld, "load_cells", lambda rd: {})
    log = _log(tmp_path, "- RESERVED 891811 891813 891817\n")
    for sd in (891813, 891814, 891815, 891816, 891817, ld.SMOKE_SEED, ld.dg.DIAG_SEED,
               ld.dg.SMOKE_DIAG_SEED, next(iter(ld.s.FORBIDDEN_FORMAL_SEEDS))):
        with pytest.raises(ValueError, match="Refusing seed"):
            ld.run(tmp_path, tmp_path / "o.json", exposure_log=log, seed=sd)


def test_refuses_missing_parent_unreserved_or_drawn(tmp_path, monkeypatch):
    _trap(monkeypatch)
    monkeypatch.setattr(ld, "load_cells", lambda rd: {})
    log = _log(tmp_path, "- RESERVED 891811\n")
    with pytest.raises(ValueError, match="output directory"):
        ld.run(tmp_path, tmp_path / "nope" / "o.json", exposure_log=log)
    with pytest.raises(ValueError, match="not reserved"):
        ld.run(tmp_path, tmp_path / "o.json", exposure_log=_log(tmp_path, "- RESERVED 8918110\n"))
    drawn = _log(tmp_path, "- RESERVED 891811\n- 891811 DRAWN once\n")
    with pytest.raises(ValueError, match="already drawn"):
        ld.run(tmp_path, tmp_path / "o2.json", exposure_log=drawn)


def test_no_draw_before_checks(tmp_path, monkeypatch):
    _trap(monkeypatch)
    (tmp_path / "manifest.json").write_text("{}")
    log = _log(tmp_path, "- RESERVED 891811\n")
    with pytest.raises(ValueError, match="published I-035s manifest"):
        ld.run(tmp_path, tmp_path / "o.json", exposure_log=log)
    assert not (tmp_path / "o.json").exists()
    assert "DRAWN" not in log.read_text()


def test_draw_reserves_output_and_logs_once(tmp_path, monkeypatch):
    log = _log(tmp_path, "- RESERVED 891811\n")
    monkeypatch.setattr(ld, "load_cells", lambda rd: {})
    monkeypatch.setattr(ld, "_sha", lambda p: "0" * 64)

    def fake_panel(seed):
        assert (tmp_path / "o.json").exists() and "DRAWN" in log.read_text()
        return {"x": np.zeros(1)}

    monkeypatch.setattr(ld, "build_panel", fake_panel)
    ld.run(tmp_path, tmp_path / "o.json", exposure_log=log)
    with pytest.raises(ValueError):
        ld.run(tmp_path, tmp_path / "o3.json", exposure_log=log)


def _lbil(zero_core: bool):
    spec = {"arch_id": "a1", "d": 4, "r": 24, "h_op": 48, "state_bits": 32}
    torch.manual_seed(0)
    m = ld.mod.LearnedLawArm("L-bil-n", ld.s.TASK, spec)
    if zero_core:
        with torch.no_grad():
            m.bil_core.zero_()
            m.bil_bias.zero_()
    return m.eval()


def test_antipodal_break_matches_model_including_clamp(panel):
    small = {k: v for k, v in panel.items()}
    m = _lbil(zero_core=True)  # W = 0, b = 0: every pre-norm vector hits the clamp
    r = ld.weight_section(m, small)["val_single"]
    assert r["clamp_hits"] > 0 and r["clamp_hits_neg"] > 0
    assert r["antipodal_break"]["max"] == 0.0
    with torch.no_grad():  # W = 0, |b| = 2e-8 < clamp: model outputs b / 1e-6 on both signs
        m.bil_bias.copy_(torch.tensor([2e-8, 0.0, 0.0, 0.0]))
    r = ld.weight_section(m, small)["val_single"]
    assert r["clamp_hits"] == r["clamp_hits_neg"] > 0
    assert abs(r["antipodal_break"]["max"] - 0.04) < 1e-4  # unit-normalising would give 2.0
    m = _lbil(zero_core=False)
    with torch.no_grad():
        m.bil_bias.fill_(0.3)
    r = ld.weight_section(m, small)["val_single"]
    h = ld._enc(m, small["x_fit"])
    q = small["val_single"][:1]
    v = torch.from_numpy(ld.pre.log_su2(q).astype(np.float32)).expand(h.shape[0], 3)
    with torch.no_grad():
        ref = (m.step_state(h, v) + m.step_state(-h, v)).norm(dim=-1).double().numpy()
    assert r["antipodal_break"]["max"] >= ref.max() - 1e-6 > 0.0


def test_axis_masked_when_fit_is_identity():
    a = np.array([[1.0, 0.0, 0.0, 0.0]])
    t = np.array([[0.0, 1.0, 0.0, 0.0]])
    _, t_ok, a_ok = ld.axis_err_deg(a, t)
    assert t_ok.tolist() == [True] and a_ok.tolist() == [False]


def test_fit_undefined_when_resultant_vanishes():
    x = np.array([[[1.0, 0, 0, 0], [1.0, 0, 0, 0]]])
    y = np.array([[[1.0, 0, 0, 0], [-1.0, 0, 0, 0]]])
    _, rlen = ld.fit_left_with_norm(x, y)
    assert rlen[0] < ld.FIT_NORM_MIN


def test_left_matrix_and_distance():
    rng = np.random.default_rng(ld.SMOKE_SEED)
    q = pre.sample_haar_su2(rng, (3,))
    x = pre.sample_haar_su2(rng, (3,))
    for i in range(3):
        assert np.allclose(ld.left_matrix(q[i]) @ x[i], pre.quat_mul(q[i], x[i]), atol=1e-12)
    m = np.stack([2.5 * ld.left_matrix(q[i]) for i in range(3)])
    assert np.max(ld.dist_to_left_quat(m)) < 1e-12
    # right multiplication x -> x q is orthogonal but not a left product
    r = np.stack([np.stack([pre.quat_mul(e, q[0]) for e in np.eye(4)], axis=1)])
    assert ld.dist_to_left_quat(r)[0] > 0.1


def test_neg_inverse_h_is_val(panel):
    assert np.all(pre.classify_t2_quat(panel["neg_inverse_h"]) == 1)


def test_reload_failure_leaves_no_draw(tmp_path, monkeypatch):
    _trap(monkeypatch)
    log = _log(tmp_path, "- RESERVED 891811\n")

    def missing(rd):
        raise FileNotFoundError("checkpoint missing")

    monkeypatch.setattr(ld, "load_cells", missing)
    with pytest.raises(FileNotFoundError):
        ld.run(tmp_path, tmp_path / "o.json", exposure_log=log)
    assert not (tmp_path / "o.json").exists() and "DRAWN" not in log.read_text()


def test_real_lbil_arm_diagnose_is_finite(panel):
    import json
    r = ld.diagnose(_lbil(zero_core=False), panel, lbil=True)
    json.dumps(r, allow_nan=False)
    assert "decoded_frame_linear_approx_Q" in r["weights"]["val_single"]
    assert set(r["end_to_end_antipodal"]) == set(ld.STRATA)


def test_concurrent_callers_draw_once(tmp_path, monkeypatch):
    import threading
    log = _log(tmp_path, "- RESERVED 891811\n")
    barrier = threading.Barrier(2)
    draws, errors = [], []

    def synced_load(rd):
        barrier.wait()  # both callers pass the early check before either locks
        return {}

    def trap(seed):
        draws.append(seed)
        return {"x": np.zeros(1)}

    monkeypatch.setattr(ld, "load_cells", synced_load)
    monkeypatch.setattr(ld, "build_panel", trap)
    monkeypatch.setattr(ld, "_sha", lambda p: "0" * 64)

    def call(name):
        try:
            ld.run(tmp_path, tmp_path / name, exposure_log=log)
        except ValueError as e:
            errors.append(str(e))

    ts = [threading.Thread(target=call, args=(n,)) for n in ("a.json", "b.json")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(draws) == 1 and len(errors) == 1 and "already drawn" in errors[0]
    assert log.read_text().count("DRAWN") == 1


def test_status_tokens_exact(tmp_path, monkeypatch):
    _trap(monkeypatch)
    monkeypatch.setattr(ld, "load_cells", lambda rd: {})
    with pytest.raises(ValueError, match="not reserved"):
        ld.run(tmp_path, tmp_path / "o.json", exposure_log=_log(tmp_path, "- UNRESERVED 891811\n"))


class TinyDecoderArm(OracleArm):
    def decode_state(self, state):
        return 1e-8 * state


def test_undefined_fits_score_180(panel):
    r = ld.diagnose(TinyDecoderArm(), panel, lbil=False)
    f = r["fit"]["val_single"]
    assert f["fit_undefined"] == f["n_ops"] and f["fit_zero_vec_rate"] == 1.0
    assert f["fitted_a_vs_truth"]["SU2"]["p50"] == 180.0
    c = r["composition"]["main"]
    assert all(c["fit_meta"][k]["fit_undefined"] == c["n_pairs"] for k in ("g", "h", "hg"))
    assert c["predicted_law_err"]["SU2"]["p50"] == 180.0
    assert c["predicted_law_err"]["zero_vec_rate"] == 1.0


class CancelArm(OracleArm):
    """Outputs that nearly cancel in the fit: resultant length far below FIT_NORM_MIN."""

    def step_state(self, state, op):
        out = torch.zeros_like(state, dtype=torch.float64)
        out[:, 0] = 1.0  # starts alternate +1 / -1, outputs stay near +1: y conj(x) cancels
        out[1::2, 1] = 1e-7
        return out


def test_near_cancellation_propagates_as_undefined():
    x = np.tile(np.array([[1.0, 0, 0, 0], [-1.0, 0, 0, 0]]), (2, 1))
    p = {"x_fit": x, "x_test": x, "val_single": pre.lift_su2(np.array([[0.3, 0.0, 0.0]]))}
    r = ld.fit_section(CancelArm(), p, "val_single")
    assert r["fit_undefined"] == 1
    assert r["fitted_a_vs_truth"]["SU2"]["p50"] == 180.0
    assert r["heldout_fit_residual"]["zero_vec_rate"] == 1.0
    assert r["rot_angle_err_deg"] == {"n": 0}
