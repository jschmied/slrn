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
    return o.exact_t2(kind)


def _t1_model():
    return o.exact_t1()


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


def _good_t2_op(**over):
    op = {"solver": {"objective": 0.0, "rank_deficient": False},
          "intertwiner": {k: {"n": 512, "p95": 0.0} for k in o.T2_INTERTWINER_KEYS},
          "law": {k: {"n": 512, "p95": 0.0} for k in o.T2_LAW_KEYS},
          "linearity_heldout": 0.0, "bracket_resid": 0.0}
    op.update(over)
    return op


def test_insufficient_evidence_takes_precedence():
    assert o.operator_label("T2_SU2", _good_t2_op()) == "OPERATOR_MATCH"
    assert o.operator_label("T2_SU2", _good_t2_op(intertwiner={}, law={})) == "UNRESOLVED"
    small = _good_t2_op()
    small["intertwiner"]["main"]["n"] = 10
    assert o.operator_label("T2_SU2", small) == "UNRESOLVED"
    nan = _good_t2_op(bracket_resid=float("nan"))
    assert o.operator_label("T2_SU2", nan) == "UNRESOLVED"
    rd = _good_t2_op(solver={"objective": 1.0, "rank_deficient": True})
    rd["intertwiner"]["val_single"]["p95_lower_bound_any_M"] = 0.5
    assert o.operator_label("T2_SU2", rd) == "OPERATOR_MISS"  # spectral fallback, every M fails
    assert o.operator_label("T2_SU2", rd, solver_ok=False) == "UNRESOLVED"
    rd["intertwiner"]["val_single"]["p95_lower_bound_any_M"] = 0.01
    assert o.operator_label("T2_SU2", rd) == "UNRESOLVED"
    rd["intertwiner"]["main"]["n"] = 2
    rd["intertwiner"]["val_single"]["p95_lower_bound_any_M"] = 0.5
    assert o.operator_label("T2_SU2", rd) == "UNRESOLVED"  # support before the fallback
    t1 = {"solver": {"objective": 0.0}, "explained": float("nan"),
          "plane": {k: {"n": 512, "p95": 0.0} for k in o.T1_PLANE_KEYS}}
    assert o.operator_label("T1_SO2", t1) == "UNRESOLVED"


def test_row_max_catches_tail_only_composite_failure():
    rng = np.random.default_rng([S, 5])
    g, h, c = (rng.uniform(0, 0.01, 512) for _ in range(3))
    c[-40:] = 0.5  # 7.8% of rows fail only in the composite
    assert np.quantile(np.concatenate([g, h, c]), 0.95) <= o.TOL  # pooled 1,536 would pass
    assert o._fam(o._rows(g, h, c))["p95"] > o.TOL


def test_clean_json_nulls_nonfinite():
    bad = []
    out = o.clean_json({"a": float("nan"), "b": [1.0, float("inf")], "c": np.float64(2.0)}, "",
                       bad)
    assert out == {"a": None, "b": [1.0, None], "c": 2.0} and bad == ["/a", "/b/1"]


def test_portable_guarded_load(tmp_path):
    spec = dict(o.SELECTED[("T2_SU2", "L-orth")])
    m = o.mod.build_ec7_model("L-orth", "T2_SU2", spec, seed=S)
    torch.save(m.state_dict(), tmp_path / "ok.pt")
    o.load(tmp_path / "ok.pt", "L-orth", "T2_SU2", "a1", spec)
    sd = {k: v.double() for k, v in m.state_dict().items()}
    torch.save(sd, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        o.load(tmp_path / "bad.pt", "L-orth", "T2_SU2", "a1", spec)


def test_controls_on_a_panel_and_selftest(panels):
    assert o.solver_selftest()
    c = o.run_controls(panels)
    assert o.controls_pass(c), {k: v["checks"] for k, v in c.items()}
    assert not o.controls_pass({k: v for k, v in c.items() if k != "T1_exact"})


def test_negated_control_checks_every_entry(panels):
    p = panels["T2_SU2"]
    neg, ex = o.exact_t2("negated"), o.exact_t2("exact")
    op = o.t2_operator(neg, p)
    mixed = o.t2_decoded(ex, p)  # exact decoder everywhere ...
    mixed["d0"] = o.t2_decoded(neg, p)["d0"]  # ... except d0 (#6933)
    assert not o.control_expectation("T2_negated", op, mixed)["pass"]
    assert o.control_expectation("T2_negated", op, o.t2_decoded(neg, p))["pass"]


def test_failed_controls_suppress_every_label(panels):
    m = o.exact_t2("exact")
    p = panels["T2_SU2"]
    cell = {"task": "T2_SU2", "arm": "L-orth", "decoded": o.t2_decoded(m, p),
            "operator": o.t2_operator(m, p)}
    o.label_cell(cell, True, True)
    assert cell["label"] == "REPRESENTATION_EVIDENCE"
    o.label_cell(cell, True, False)
    assert not set(o.LABEL_FIELDS) & set(cell) and cell["labels_suppressed"]
    assert "decoded" in cell and "operator" in cell


def test_pair_distance_zero_outputs_are_penalised():
    q = pre.sample_haar_su2(np.random.default_rng([S, 7]), (64,))
    ps = np.stack([q, -q], 1)  # antipodal starts
    z = np.zeros_like(q)
    d = o._pair_distance(z, z, ps, True)
    assert d["zero_vec_rate"] == 1.0 and d["p95_abs_err_deg"] == 180.0 and d["n_valid"] == 0


@pytest.mark.skipif(not o.LEDGER.exists(), reason="integration: needs the GB10 Stage 1 ledger")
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


def test_zero_output_is_not_normalised_away():
    q = pre.sample_haar_su2(np.random.default_rng([S, 6]), (64,))
    y = q.copy()
    y[:8] = 1e-9
    assert o.su2_err(q, y)["zero_vec"] > 0
    ps = np.stack([q, q[::-1]], 1)
    assert o._pair_distance(y, q[::-1], ps, True)["zero_vec_rate"] > 0


def _stub_run(monkeypatch, tmp_path, selftest=True):
    """Formal-path run with the panel seed swapped for the smoke seed and heavy parts stubbed:
    the formal seed is never drawn in tests."""
    drawn = []
    monkeypatch.setattr(o, "PANEL_SEED", S)
    monkeypatch.setattr(o, "pinned_inputs", lambda t: {"manifest_sha256": "x", "arms": {}})
    monkeypatch.setattr(o, "solver_selftest", lambda: selftest)
    monkeypatch.setattr(o, "build_panel_t2", lambda sd: drawn.append(sd) or {"a": np.zeros(1)})
    monkeypatch.setattr(o, "build_panel_t1", lambda sd: drawn.append(sd) or {"a": np.zeros(1)})
    monkeypatch.setattr(o, "run_controls", lambda p: {"c": {"pass": True}})
    monkeypatch.setattr(o, "audit", lambda *a: {"cells": {}, "label_counts": {}})
    return drawn


def test_predraw_trap_and_concurrent_caller(monkeypatch, tmp_path):
    log = tmp_path / "exp.md"
    log.write_text(f"- RESERVED {S}\n")
    drawn = _stub_run(monkeypatch, tmp_path, selftest=False)
    with pytest.raises(RuntimeError, match="self-test"):
        o.run(tmp_path / "a.json", exposure_log=log)
    assert drawn == [] and "DRAWN" not in log.read_text() and not (tmp_path / "a.json").exists()
    drawn = _stub_run(monkeypatch, tmp_path)
    o.run(tmp_path / "b.json", exposure_log=log)
    assert drawn == [S, S] and log.read_text().count("DRAWN") == 1
    with pytest.raises(ValueError, match="already drawn"):
        o.run(tmp_path / "c.json", exposure_log=log)  # a second caller sees the DRAWN line
    assert drawn == [S, S]
