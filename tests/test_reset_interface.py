import os
from pathlib import Path

import pytest
import torch

from slrn import reset_interface as r


def test_reject_checkpoint_before_load(tmp_path, monkeypatch):
    file = tmp_path / "test.pt"
    file.write_bytes(b"bad")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("loaded"))
    with pytest.raises(ValueError, match="digest"):
        r.load_core(file)


def test_refusals_and_scoped_restore():
    w = r.e0.worlds(r.DOMAIN)
    bank = r.cartridge(w["commuting"], w["two_orbits"])
    before = r.snapshot(bank)
    for name, n, status in (("impostor", 6, "ambiguous"), ("outside", 7, "unsupported")):
        result, info = r.acquire(r.e0.prefix(w[name], n))
        assert info["status"] == status and not r.patch(bank, result)
        assert before == r.snapshot(bank)
    invalid = (r.DOMAIN, w["dihedral"][1])
    with pytest.raises(ValueError, match="changed A"):
        r.patch(bank, invalid)
    assert before == r.snapshot(bank)
    new, info = r.acquire(r.e0.prefix(w["dihedral"], 7))
    assert new == info["direct"] == w["dihedral"]
    assert r.patch(bank, new) and r.snapshot(bank) != before
    assert r.patch(bank, w["commuting"]) and r.snapshot(bank) == before


def test_goal_verification():
    w = r.e0.worlds(r.DOMAIN)
    pairs = w["commuting"], w["two_orbits"]
    answers = r.direct(pairs)
    assert len(answers) == 4080
    goals = r.witnesses(answers)
    assert r.verify(goals, pairs) == 32
    goals[0][0][0] = None
    with pytest.raises(ValueError, match="false impossibility"):
        r.verify(goals, pairs)
    goals[0][0][0] = (0, 0, 0, 0)
    with pytest.raises(ValueError, match="witness"):
        r.verify(goals, pairs)


@pytest.mark.skipif("SLRN_B6B_CHECKPOINT" not in os.environ, reason="archived core required")
@torch.inference_mode()
def test_frozen_native_path():
    core = r.load_core(Path(os.environ["SLRN_B6B_CHECKPOINT"]))
    h = r.fingerprint(core)
    row = r.panel(core, r.DOMAIN, r.layout())
    assert r.fingerprint(core) == h and not any(p.requires_grad for p in core.parameters())
    a, b, c = row["stages"]
    assert a["memory"] == c["memory"] != b["memory"]
    assert a["goals"] == c["goals"] != b["goals"]
    assert a["goals"][1] == b["goals"][1]
    assert row["changed_answers"] > 0
