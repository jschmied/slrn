import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from slrn import i034j as j


def test_spacing_uses_only_count():
    m = np.arange(40)[None, :] < np.array([13, 14])[:, None]
    x = np.arange(2 * 40 * 3).reshape(2, 40, 3) * m[..., None]
    q = np.array([[1], [4]])
    y, b, r = j.spaced((x, m, q))
    assert tuple(np.flatnonzero(b[0])) == j.e.GAP_SLOTS
    assert tuple(np.flatnonzero(b[1])) == (0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19)
    assert np.array_equal(y[b], x[m]) and np.array_equal(r, q) and not y[~b].any()
    assert np.array_equal(j.spaced((-x, m, -q))[1], b)
    with pytest.raises(ValueError, match="compact"):
        j.spaced((y, b, q))


def test_guard_individual_veto_and_movement():
    moved = np.array([True, True])
    a = {"exact": 1, "forced": 2, "exact_rows": [True, False], "forced_rows": [True, True]}
    b = dict(a, exact_rows=[False, True])
    r = j.preservation(a, b, moved)
    assert r["tested"] and not r["preserved"] and r["lost"]["exact_rows"] == [0]
    assert not j.preservation(a, dict(a, forced_rows=[True, False]), moved)["preserved"]
    assert not j.preservation(a, a, ~moved)["tested"]
    no = dict(a, exact=0, forced=0, exact_rows=[False] * 2, forced_rows=[False] * 2)
    assert not j.preservation(no, no, moved)["tested"]


def test_joint_screen():
    good = {
        "W3": {"spaced": {"both": 28}, "contrast": {"gain": 4, "ci95": [0.25, 8]}},
        "W0": {"contrast": {"gain": 0}},
        "d2": {"tested": True, "preserved": True},
        "changed": {"tested": True, "preserved": True},
    }
    cells = {name: deepcopy(good) for name in j.FITS}
    assert j.screen(cells)["decision"] == "formatter_only"
    for fit in j.FITS:
        for guard in j.GUARDS:
            for field in ("preserved", "tested"):
                bad = deepcopy(cells)
                bad[fit][guard][field] = False
                assert j.screen(bad)["decision"] == "hold"
        for w, source, metric, val in (
            ("W3", "spaced", "both", 27.75),
            ("W3", "contrast", "gain", 3.75),
            ("W3", "contrast", "ci95", [0, 10]),
            ("W0", "contrast", "gain", -0.25),
        ):
            bad = deepcopy(cells)
            bad[fit][w][source][metric] = val
            assert (j.screen(bad)["decision"] == "hold") == fit.endswith("-offq")


def test_smoke_and_history(monkeypatch, tmp_path):
    torch.set_num_threads(1)
    model = j.e.i034c.create_model(891823, "11", "cpu").eval()
    monkeypatch.setattr(j.h, "load", lambda: {k: (model, "mock") for k in j.FITS})
    monkeypatch.setattr(j.h.f, "historical_inputs", set)
    used = j.history()
    assert len(used) == 2 * 864 + 2014 + 2016
    out = tmp_path / "smoke"
    with pytest.raises(ValueError, match="exposure ledger required"):
        j.run(out)
    assert not out.exists()
    r = j.run(out, smoke=True)
    assert r == json.loads(out.read_bytes()) and r["complete"] and r["seed"] == 891823
    assert r["n"] == 4 and not r["screen"] and not used.intersection(r["fingerprints"])
    assert set(r["cells"]) == set(j.FITS)
    for cell in r["cells"].values():
        assert cell["double_max_abs"] < 1e-6
        for g in j.GUARDS:
            assert cell[g]["moved"] == 16 and cell[g]["compact"]["n"] == 16
        for w in ("W3", "W0"):
            assert np.shape(cell[w]["spaced"]["ok"]) == (4, 4)
            assert len(cell[w]["contrast"]["per_pair"]) == 4
    with pytest.raises(ValueError, match="new output"):
        j.run(out, True)
    monkeypatch.setattr(j, "history", lambda: used.union(r["fingerprints"]))
    fail = tmp_path / "collision"
    with pytest.raises(ValueError, match="collision|historical"):
        j.run(fail, True)
    assert not json.loads(fail.read_bytes())["complete"]
