import json

import numpy as np
import pytest
import torch

from slrn import i034h as h


def test_pin_history(monkeypatch):
    monkeypatch.setattr(h.f, "historical_inputs", set)
    assert len(h.history()) == 1728
    monkeypatch.setattr(h, "G_SHA", "wrong")
    with pytest.raises(ValueError, match="history pin"):
        h.history()


def test_panel():
    p, g, fps = h.panel_for(h.SMOKE_SEED, True, set())
    assert len(fps) == len(set(fps)) and len(g["d2"]) == 16
    for v in h.VIEWS[14]:
        (_, m, _), _, rows = h.f.batch(p, v, True)
        assert np.all(m.sum(1) == 14)
        assert h.g.role_masks(rows, 13)[2].sum() == 3 * len(rows)
    with pytest.raises(ValueError, match="collision"):
        h.panel_for(h.SMOKE_SEED, True, set(fps))


def test_replay(monkeypatch, tmp_path):
    torch.set_num_threads(1)
    model = h.e.i034c.create_model(h.SMOKE_SEED, "11", "cpu").eval()
    monkeypatch.setattr(
        h, "load", lambda: {f"{s}-{a}": (model, "mock") for s in h.d.DEV_SEEDS for a in h.d.ARMS}
    )
    monkeypatch.setattr(h.f, "historical_inputs", set)
    out = tmp_path / "smoke"
    result = h.run(out, True)
    assert result == json.loads(out.read_text()) and result["complete"]
    assert len(result["cells"]) == 4
    for cell in result["cells"].values():
        assert cell["double_max_abs"] < 1e-6
        for size in ("13", "14", "20"):
            for w in ("W3", "W0"):
                rows = cell["paths"][size][w]
                assert rows["cells"]["SVR"]["ok"] == rows["cells"]["state"]["ok"]
                assert all(
                    k in rows["access"] for k in ("slot_both", "control_L2", "slot_incoming_direct")
                )
        assert set(cell["relevant"]) == {"d2", "changed"}
    assert all(v["gain"] == 0 for rows in result["offq_minus_base"].values() for v in rows.values())
    with pytest.raises(ValueError, match="new output"):
        h.run(out, True)
