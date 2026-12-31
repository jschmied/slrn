"""I-035t tests on smoke seed 891818 only (never the fit or projection seeds)."""

import numpy as np
import pytest
import torch

from slrn import ec7_preflight as pre
from slrn import ec7_run as ec7
from slrn import i035t as t

S = t.SMOKE_SEED


@pytest.mark.parametrize("slot", t.ARMS)
def test_aux_none_matches_train_ec7_arm_bitwise(slot):
    e = t._entries()[slot]
    ref, _ = ec7.train_ec7_arm(e["arm"], t.s.CAP, t.s.TASK, e["arch_id"], e["spec"], lr=1e-3,
                               seed=S, steps=5, batch_size=32, device="cpu")
    got, meta = t.train_arm(e, lr=1e-3, seed=S, steps=5, aux="none", batch_size=32)
    assert meta["completed_steps"] == 5
    for a, b in zip(ref.state_dict().values(), got.state_dict().values()):
        assert torch.equal(a, b)


def test_d0_changes_training_and_logs_aux():
    e = t._entries()["U_a1"]
    a, ma = t.train_arm(e, lr=1e-3, seed=S, steps=5, aux="none", batch_size=32)
    b, mb = t.train_arm(e, lr=1e-3, seed=S, steps=5, aux="d0", batch_size=32)
    assert ma["final_aux_loss"] is None and mb["final_aux_loss"] is not None
    assert any(not torch.equal(x, y) for x, y in zip(a.state_dict().values(),
                                                    b.state_dict().values()))


def test_stop_after_is_a_prefix_of_the_full_schedule():
    e = t._entries()["U_a1"]
    a, _ = t.train_arm(e, lr=1e-3, seed=S, steps=40, aux="none", batch_size=32, stop_after=3)
    b, _ = t.train_arm(e, lr=1e-3, seed=S, steps=40, aux="none", batch_size=32, stop_after=3)
    c, _ = t.train_arm(e, lr=1e-3, seed=S, steps=10, aux="none", batch_size=32, stop_after=3)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    # different schedule length -> different warmup/cosine -> different prefix
    assert any(not torch.equal(x, y) for x, y in zip(a.state_dict().values(),
                                                    c.state_dict().values()))


def test_readout_panel_registered_stream_val_only():
    p = t.readout_panel(S)
    q = t.readout_panel(S)
    assert all(np.array_equal(p[k], q[k]) for k in p)
    for k in ("q_suf", "g", "h", "q_suf2"):
        assert np.all(pre.classify_t2_quat(p[k].reshape(-1, 4)) == 1)
    assert p["q_start"].shape == (16, 4) and p["v_suf2"].shape == (512, 16, 3)
    assert not np.array_equal(t.readout_panel(S, tag=t.READOUT_TAG + 1)["g"], p["g"])


def _ev(p95, zv=0.0):
    cell = {"p95_deg": p95, "zero_vec_rate": zv}
    v2 = {sub: {k: {"zero_vec_seq": 0.0, "zero_vec_comp": 0.0} for k in t.s.V2_SUFFIX_DEPTHS}
          for sub in t.s.V2_SUBSETS_T2}
    return {"grid": {"seen-op": {"d4": {"SU2": cell, "SO3": cell}}}, "v2_SU2": v2, "v2_SO3": v2}


def test_fit_status_rules():
    ok = {"nonfinite_train_loss": False, "nonfinite_params": False, "steps": 5,
          "completed_steps": 5}
    assert t.fit_status(ok, _ev(25.0), None)["competent"]
    assert not t.fit_status(ok, _ev(25.0000001), None)["competent"]
    assert not t.fit_status(ok, _ev(10.0, zv=1e-9), None)["competent"]
    bad = t.fit_status({"nonfinite_params": True}, None, None)
    assert not bad["valid"] and "nonfinite_params" in bad["reasons"]
    assert not t.fit_status(ok, {**_ev(1.0), "nonfinite_detected": True}, None)["valid"]
    short = t.fit_status({**ok, "completed_steps": 0}, _ev(1.0), None)
    assert not short["valid"] and "short_training" in short["reasons"]


def _grid(p95_by_setting, seeds=(1, 2), drop=None, replay_bad=None, invalid=None):
    status, replay = {}, {}
    for slot, st, lr, aux in t.settings():
        for sd in seeds:
            n = t.cell_name(slot, st, lr, aux, sd)
            if n == drop:
                continue
            p = p95_by_setting.get((slot, st, lr, aux, sd), 100.0)
            status[n] = {"valid": n != invalid, "competent": p <= 25.0 and n != invalid,
                         "seen_d4_su2_p95": p, "reasons": [] if n != invalid else ["x"]}
            replay[n] = n != replay_bad
    return t.grid_outcome(status, seeds, replay)


def test_grid_outcome_none_incomplete_and_selection():
    assert _grid({})["U_a1"]["outcome"] == "NONE_COMPETENT_IN_GRID"
    name = t.cell_name("U_a1", 10000, 1e-3, "none", 1)
    assert _grid({}, drop=name)["U_a1"]["outcome"] == "INCOMPLETE"
    assert _grid({}, drop=name)["D-best_s128"]["outcome"] == "NONE_COMPETENT_IN_GRID"
    assert _grid({}, replay_bad=name)["U_a1"]["outcome"] == "INCOMPLETE"
    inv = _grid({}, invalid=name)["U_a1"]
    assert inv["outcome"] == "INCOMPLETE" and inv["incomplete_cells"] == [name]
    ok40 = {("U_a1", 40000, 1e-3, "none", sd): 10.0 for sd in (1, 2)}
    part = _grid(ok40, invalid=name)["U_a1"]
    assert part["outcome"] == "INCOMPLETE" and len(part["competent"]) == 1
    # competent only if the same setting passes on both seeds
    one = {("U_a1", 10000, 1e-3, "none", 1): 10.0}
    assert _grid(one)["U_a1"]["outcome"] == "NONE_COMPETENT_IN_GRID"
    two = {("U_a1", 40000, 1e-3, "d0", 1): 12.0, ("U_a1", 40000, 1e-3, "d0", 2): 20.0,
           ("U_a1", 10000, 3e-3, "none", 1): 20.0, ("U_a1", 10000, 3e-3, "none", 2): 20.0,
           ("U_a1", 10000, 1e-3, "none", 1): 20.0, ("U_a1", 10000, 1e-3, "none", 2): 19.0}
    g = _grid(two)["U_a1"]
    assert g["outcome"] == "COMPETENT" and len(g["competent"]) == 3
    # ties on max-seed p95 (20.0) broken by fewer updates, then lower lr, then aux none
    assert (g["selected"]["updates"], g["selected"]["lr"], g["selected"]["aux"]) == (
        10000, 1e-3, "none")


def test_ledger_rules(tmp_path):
    log = tmp_path / "exp.md"
    log.write_text("- RESERVED 891813 891814\n")
    t.mark_drawn(log, t.FIT_SEEDS, tmp_path / "run")
    with pytest.raises(ValueError, match="already drawn"):
        t.mark_drawn(log, t.FIT_SEEDS, tmp_path / "loser")
    assert not (tmp_path / "loser").exists() and log.read_text().count("DRAWN") == 2
    log.write_text("- UNRESERVED 891813 891814\n")
    with pytest.raises(ValueError, match="not reserved"):
        t.check_exposure(log.read_text(), t.FIT_SEEDS, log)


def test_formal_run_needs_ledger_before_any_training(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("trained before ledger checks")

    monkeypatch.setattr(t, "train_arm", boom)
    with pytest.raises(ValueError, match="exposure log required"):
        t.run(tmp_path / "r")
    log = tmp_path / "exp.md"
    log.write_text("- RESERVED 891813\n")
    with pytest.raises(ValueError, match="not reserved"):
        t.run(tmp_path / "r", exposure_log=log)
    assert not (tmp_path / "r").exists() and "DRAWN" not in log.read_text()


def test_smoke_run_verify_and_tamper(tmp_path):
    root = tmp_path / "smoke"
    rep = t.run(root, smoke=True)
    assert len(rep["status"]) == 24
    v = t.verify(root, smoke=True)
    assert v["mode"] == "smoke"
    assert all(v["replay_ok"].values()) and len(v["replay_ok"]) == 24
    assert set(v["outcome"]) == set(t.ARMS)
    name = t.cell_name("U_a1", 10000, 1e-3, "d0", S) + ".json"
    (root / name).write_bytes((root / name).read_bytes().replace(b'"d0"', b'"none"', 1))
    with pytest.raises(ValueError, match="hash mismatch"):
        t.verify(root, smoke=True)


def test_verify_rejects_untrained_checkpoint_with_consistent_hashes(tmp_path):
    """A checkpoint that does not match its saved evaluation fails replay even if every hash and
    the manifest were rewritten consistently."""
    import json
    root = tmp_path / "smoke"
    t.run(root, smoke=True)
    name = t.cell_name("U_a1", 10000, 1e-3, "none", S)
    e = t._entries()["U_a1"]
    fresh = t.mod.build_ec7_model(e["arm"], t.s.TASK, e["spec"], seed=S)
    torch.save(fresh.state_dict(), root / f"{name}.pt")
    doc = json.loads((root / f"{name}.json").read_text())
    doc["ckpt_sha256"] = t._sha(root / f"{name}.pt")
    (root / f"{name}.json").write_bytes(t._dump(doc))
    man = json.loads((root / "manifest.json").read_text())
    man[f"{name}.pt"] = t._sha(root / f"{name}.pt")
    man[f"{name}.json"] = t._sha(root / f"{name}.json")
    (root / "manifest.json").write_bytes(t._dump(man))
    v = t.verify(root, smoke=True)
    assert v["replay_ok"][name] is False
    assert v["outcome"]["U_a1"]["outcome"] == "INCOMPLETE"


def test_verify_rejects_missing_inventory(tmp_path):
    root = tmp_path / "smoke"
    t.run(root, smoke=True)
    name = t.cell_name("D-best_s128", 40000, 3e-3, "d0", S)
    (root / f"{name}.pt").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        t.verify(root, smoke=True)


def _rewrite(root, name, doc=None, pt_from=None):
    import json
    import shutil
    if pt_from is not None:
        shutil.copy(root / f"{pt_from}.pt", root / f"{name}.pt")
    if doc is not None:
        (root / f"{name}.json").write_bytes(t._dump(doc))
    man = json.loads((root / "manifest.json").read_text())
    for ext in (".pt", ".json"):
        man[f"{name}{ext}"] = t._sha(root / f"{name}{ext}")
    (root / "manifest.json").write_bytes(t._dump(man))


def test_verify_rejects_swapped_weights_and_edited_train_meta(tmp_path):
    import json
    root = tmp_path / "smoke"
    t.run(root, smoke=True)
    src = t.cell_name("U_a1", 10000, 3e-3, "none", S)
    dst = t.cell_name("U_a1", 10000, 1e-3, "none", S)
    sdoc = json.loads((root / f"{src}.json").read_text())
    ddoc = json.loads((root / f"{dst}.json").read_text())
    for k in ("eval", "readout", "d_diagnostics", "packing_verification", "status"):
        ddoc[k] = sdoc.get(k)
    ddoc["ckpt_sha256"] = t._sha(root / f"{src}.pt")
    _rewrite(root, dst, ddoc, pt_from=src)
    rep = json.loads((root / "report.json").read_text())
    rep["status"][dst] = sdoc["status"]
    (root / "report.json").write_bytes(t._dump(rep))
    man = json.loads((root / "manifest.json").read_text())
    man["report.json"] = t._sha(root / "report.json")
    (root / "manifest.json").write_bytes(t._dump(man))
    v = t.verify(root, smoke=True)
    assert v["replay_ok"][dst] is False and v["outcome"]["U_a1"]["outcome"] == "INCOMPLETE"
    dname = t.cell_name("D-best_s128", 10000, 1e-3, "d0", S)
    doc = json.loads((root / f"{dname}.json").read_text())
    doc["train_meta"]["lr"] = 0.25
    doc["train_meta"]["aux_weight"] = 0.0
    _rewrite(root, dname, doc)
    with pytest.raises(ValueError, match="identity, budget or digest"):
        t.verify(root, smoke=True)
