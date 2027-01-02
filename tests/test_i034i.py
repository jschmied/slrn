import json

import numpy as np
import pytest
import torch

from slrn import i034i as i


def test_layouts():
    a = i.layouts([(n, n, "key") for n in range(14)])
    assert len(a) == 21
    for end in (18, 19, 20):
        for length in (14, 16, 18):
            row = a[f"L{length}_{end}"]
            assert len(row) == end and row.index((0, 0, "key")) == end - length
            assert len(i.real(row)) == 14
    assert a["move20"] == a["last_late"]
    for k in ("first", "last"):
        for pattern, holes in i.HOLES.items():
            row = a[k + "_" + pattern]
            assert [n + 1 for n, x in enumerate(row) if x == i.PAD] == list(holes)
            assert row[0 if k == "first" else -1][0] == 13


def test_screen_and_resampling():
    a = {"ok": [[1] * 4, [0] * 4]}
    b = {"ok": [[0] * 4, [1] * 4]}
    d = i.contrast(np.array([[0, 0], [1, 1]]), (1, a), (-1, b))
    assert d["gain"] == 0 and d["gains"] == d["losses"] == 1 and d["ci95"][0] < 0
    m = {
        key: {"gain": 4, "ci95": [1, 6]}
        for key in ("advantage", "gain", "loss", "specific_gain", "specific_loss")
    }
    assert i.screen([m, m])["content_specific"]
    assert not i.screen([m, dict(m, specific_loss=d)])["content_specific"]
    assert not i.screen([m, dict(m, loss=d)])["transfer"]
    x = torch.arange(32)
    assert i.rotate({"state": x, "second": (x,)})["state"].tolist() == list(range(8, 32)) + list(
        range(8)
    )


def test_smoke(monkeypatch, tmp_path):
    torch.set_num_threads(1)
    model = i.e.i034c.create_model(i.SMOKE_SEED, "11", "cpu").eval()
    monkeypatch.setattr(
        i.h,
        "load",
        lambda: {f"{s}-{a}": (model, "mock") for s in i.h.d.DEV_SEEDS for a in i.h.d.ARMS},
    )
    monkeypatch.setattr(i.f, "historical_inputs", set)
    out = tmp_path / "smoke"
    r = i.run(out, True)
    assert json.loads(out.read_text()) == r and r["complete"] and r["seed"] == 891826
    assert not r["screen"] and r["n"] == 4 and len(r["cells"]) == 4
    for cell in r["cells"].values():
        assert cell["double_max_abs"] < 1e-6
        for w in ("W3", "W0"):
            assert len(cell[w]["contrasts"]) == 24
            for p in cell[w]["patches"].values():
                assert "records" in p["reverse"]["cells"]
                assert p["measures"]["loss"]["gain"] == -p["reverse"]["effects"]["SR"]["gain"]
    assert all(x["gain"] == 0 for rows in r["offq_minus_base"].values() for x in rows.values())
    with pytest.raises(ValueError, match="new output"):
        i.run(out, True)
    with pytest.raises(ValueError, match="history|historical|collision"):
        i.panel_for(i.SMOKE_SEED, True, set(r["fingerprints"]))
