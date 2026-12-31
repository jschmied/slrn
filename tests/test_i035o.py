"""I-035o tests: solver recovery, exact/identity/negated-decoder controls, labels, ledger.
Smoke seed 891823 only; the panel seed 891821 is never drawn here."""

import math

import numpy as np
import pytest
import torch
from torch import nn

from slrn import ec7_models as mod
from slrn import ec7_preflight as pre
from slrn import i035o as o

S = o.SMOKE_SEED


def _orth(rng, n, det=1.0):
    m, _ = np.linalg.qr(rng.normal(size=(n, n)))
    if np.sign(np.linalg.det(m)) != det:
        m[:, 0] = -m[:, 0]
    return m


@pytest.mark.parametrize("det", [1.0, -1.0])
def test_solver_recovers_conjugated_left_action(det):
    rng = np.random.default_rng([S, 1])
    m = _orth(rng, 4, det)
    ls = o.left_matrix(pre.sample_haar_su2(rng, (64,)))
    qs = m @ ls @ m.T
    sol = o.solve_intertwiner(qs, ls)
    assert np.max(o.resid(qs, ls, sol["M"], 2.0)) < 1e-9
    assert sol["degenerate"] and not sol["nonidentifiable"]  # generic 4-dim commutant only
    assert np.allclose(sol["M"].T @ sol["M"], np.eye(4), atol=1e-12)


def test_solver_rank_degenerate_and_wrong_rep():
    rng = np.random.default_rng([S, 2])
    ax = np.array([0.0, 0.0, 1.0])
    ls = o.left_matrix(pre.lift_su2(ax * rng.uniform(0, 2 * math.pi, (32, 1))))
    sol = o.solve_intertwiner(ls, ls)  # one commuting family: large commutant
    assert np.max(o.resid(ls, ls, sol["M"], 2.0)) < 1e-9 and sol["nonidentifiable"]
    gen = o.left_matrix(pre.sample_haar_su2(rng, (64,)))
    bad = np.tile(np.eye(4), (64, 1, 1))  # identity map cannot intertwine a nontrivial action
    assert np.percentile(o.resid(bad, gen, o.solve_intertwiner(bad, gen)["M"], 2.0), 95) > 0.2


def test_solver_recovers_plane_in_8d():
    rng = np.random.default_rng([S, 3])
    basis = _orth(rng, 8)
    t = rng.uniform(0, 1, 64)
    blocks = [o.rot2(2 * math.pi * t), o.rot2(2 * math.pi * 0.37 * t), o.rot2(1.3 * t),
              np.tile(np.eye(2), (64, 1, 1))]
    q = np.zeros((64, 8, 8))
    for k, b in enumerate(blocks):
        q[:, 2 * k:2 * k + 2, 2 * k:2 * k + 2] = b
    q = basis @ q @ basis.T
    sol = o.solve_intertwiner(q, o.rot2(2 * math.pi * t))
    assert np.max(o.resid(q, o.rot2(2 * math.pi * t), sol["M"], math.sqrt(2))) < 1e-9


# ---------------------------------------------------------------- exact controls

def _t2_model(kind="exact"):
    spec = dict(o.SELECTED[("T2_SU2", "L-orth")])
    m = mod.build_ec7_model("L-orth", "T2_SU2", spec, seed=S)
    lin = nn.Linear(3, 6, bias=False)
    w = torch.zeros(6, 3, dtype=torch.float32)
    if kind != "identity":
        for i in range(3):
            a = o.E_L[i] / 2.0
            w[:, i] = torch.as_tensor(a[m._triu_r, m._triu_c], dtype=torch.float32)
    lin.weight.data = w
    m.op_enc = lin
    with torch.no_grad():
        m.init_enc.weight.copy_(torch.eye(4))
        m.init_enc.bias.zero_()
        m.dec.weight.copy_(-torch.eye(4) if kind == "negated" else torch.eye(4))
        m.dec.bias.zero_()
    return m.eval()


def _t1_model():
    spec = dict(o.SELECTED[("T1_SO2", "L-orth")])
    m = mod.build_ec7_model("L-orth", "T1_SO2", spec, seed=S)
    lin = nn.Linear(1, 28, bias=False)
    w = torch.zeros(28, 1)
    idx = list(zip(m._triu_r, m._triu_c)).index((0, 1))
    w[idx, 0] = -2 * math.pi  # A[0,1] = -theta gives R(theta) on the first plane
    lin.weight.data = w
    m.op_enc = lin
    with torch.no_grad():
        m.init_enc.weight.zero_()
        m.init_enc.bias.zero_()
        m.init_enc.weight[:2, :2] = torch.eye(2)
        m.dec.weight.zero_()
        m.dec.bias.zero_()
        m.dec.weight[:2, :2] = torch.eye(2)
    return m.eval()


@pytest.fixture(scope="module")
def panels():
    return {"T2_SU2": o.build_panel_t2(S, n=128, n_start=64),
            "T1_SO2": o.build_panel_t1(S, n=128, n_start=64)}


def test_exact_t2_oracle_passes_everything(panels):
    m = _t2_model()
    p = panels["T2_SU2"]
    op, dec = o.t2_operator(m, p), o.t2_decoded(m, p)
    for k in ("main", "neg_inverse", "same_axis", "order_sensitive", "inverse", "identity"):
        assert op["intertwiner"][k]["p95"] < 1e-5 and op["law"][k]["p95"] < 1e-5
    assert op["law"]["assoc_triple"]["p95"] < 1e-5
    assert abs(op["bracket_c"] - 1) < 1e-5 and op["linearity_heldout"] < 1e-5
    assert op["axes_to_minus1"]["max_resid"] < 1e-5 and op["su2L_fraction"] > 0.999
    assert o.operator_label("T2_SU2", op) == "OPERATOR_MATCH"
    assert o.decoded_label("T2_SU2", dec) == "DECODED_CORRECT"
    assert dec["pair_distance_d64"]["p95_abs_err_deg"] < 0.01


def test_identity_map_passes_laws_and_fails_intertwiner_and_truth(panels):
    m = _t2_model("identity")
    p = panels["T2_SU2"]
    op, dec = o.t2_operator(m, p), o.t2_decoded(m, p)
    assert all(v["p95"] < 1e-9 for v in op["law"].values())
    assert op["intertwiner"]["main"]["p95"] > 0.2
    assert op["intertwiner"]["val_single"]["p95_lower_bound_any_M"] > 0.2  # any M fails
    assert o.operator_label("T2_SU2", op) == "OPERATOR_MISS"
    assert o.decoded_label("T2_SU2", dec) == "DECODED_MISS"


def test_negated_decoder_keeps_operator_and_distances_fails_truth(panels):
    m = _t2_model("negated")
    p = panels["T2_SU2"]
    op, dec = o.t2_operator(m, p), o.t2_decoded(m, p)
    assert o.operator_label("T2_SU2", op) == "OPERATOR_MATCH"
    assert dec["pair_distance_d64"]["p95_abs_err_deg"] < 0.01
    assert dec["main"]["comp"]["p95_deg"] > 179.0
    assert o.decoded_label("T2_SU2", dec) == "DECODED_MISS"
    assert o.combined("T2_SU2", "OPERATOR_MATCH", "DECODED_MISS") != "REPRESENTATION_EVIDENCE"


def test_exact_t1_plane_passes_with_fp16_path(panels):
    m = _t1_model()
    p = panels["T1_SO2"]
    op, dec = o.t1_operator(m, p), o.t1_decoded(m, p)
    assert op["plane"]["main"]["p95"] < 1e-3 and op["explained"] > 0.999
    assert op["geometric_leakage_p95"] < 1e-3
    assert o.operator_label("T1_SO2", op) == "PLANE_MATCH"
    assert o.decoded_label("T1_SO2", dec) == "DECODED_CORRECT"
    assert "fp32_shadow_d64" in dec


def test_labels_unresolved_on_unsupported_family():
    op = {"intertwiner": {"a": {"n": 10, "p95": 0.0}}, "law": {"a": {"n": 512, "p95": 0.0}},
          "linearity_heldout": 0.0, "bracket_resid": 0.0}
    assert o.operator_label("T2_SU2", op) == "UNRESOLVED"
    assert o.operator_label("T2_SU2", op, solver_ok=False) == "UNRESOLVED"


def test_pins_and_guarded_load():
    pins = o.pinned_inputs("T2_SU2")
    a = pins["arms"]["L-orth"]
    m = o.load(o.Path(a["checkpoints"][891701]["path"]), "L-orth", "T2_SU2", a["arch_id"],
               a["spec"])
    assert m.d == 4 and m.state_bits == 32
    assert o.pinned_inputs("T1_SO2")["arms"]["L-orth"]["spec"]["state_bits"] == 16


def test_ledger_rules(tmp_path):
    log = tmp_path / "exp.md"
    log.write_text("- RESERVED 891821\n")
    o._exposure_ok(log.read_text(), 891821, log)
    log.write_text("- RESERVED 891821\n- DRAWN 891821\n")
    with pytest.raises(ValueError, match="already drawn"):
        o._exposure_ok(log.read_text(), 891821, log)
    with pytest.raises(ValueError, match="not reserved"):
        o._exposure_ok("", 891821, log)
    (tmp_path / "x.json").write_text("")
    with pytest.raises(ValueError, match="exists"):
        o.run(tmp_path / "x.json", smoke=True)


def test_t1_tied_planes_are_unresolved_and_decoder_use_formula():
    rng = np.random.default_rng([S, 4])
    t = rng.uniform(0, 1, 64)
    r = o.rot2(2 * math.pi * t)
    q = np.zeros((64, 8, 8))
    for k in range(4):
        q[:, 2 * k:2 * k + 2, 2 * k:2 * k + 2] = r  # four equivalent frequency-1 planes
    sol = o.solve_intertwiner(q, r)
    assert sol["nonidentifiable"]
    op = {"solver": sol, "plane": {"a": {"n": 512, "p95": 0.0}}, "explained": 1.0}
    assert o.operator_label("T1_SO2", op) == "UNRESOLVED"
    # E = 1 - sum|W(I-P)c|^2 / sum|Wc|^2 is <= 1 for a non-orthogonal decoder (#6915)
    x = rng.normal(size=(100, 2))
    c = np.concatenate([x, x, np.zeros((100, 4))], 1)
    w = np.concatenate([np.eye(2), -0.5 * np.eye(2), np.zeros((2, 4))], 1)
    pm = np.zeros((8, 8))
    pm[:2, :2] = np.eye(2)
    e = 1 - np.sum((c @ (np.eye(8) - pm) @ w.T) ** 2) / np.sum((c @ w.T) ** 2)
    assert abs(e) < 1e-12  # no credit for a decoder that cancels the plane (old ratio gave 4)
