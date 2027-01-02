import numpy as np
import pytest

from slrn import ig_chart_fit as c


@pytest.mark.parametrize("size", [3, 6])
def test_gradient_and_inverse(size):
    assert max(c.gradients(size).values()) < 1.0e-6
    x = np.arange(20).reshape(-1, 2) / 4
    starts = list(c.starts(size))
    assert len(starts) == 9
    for p, bounds in starts:
        assert len(p) == len(bounds) == (30 if size == 3 else 114)
        y = c.encode(x, p, size)
        np.testing.assert_allclose(c.encode(y, p, size, inverse=True), x, atol=1.0e-11)


def test_train_labels_match_both_views():
    original, twisted, _ = c.transfer.paired(c.cpu.SMOKE, 0)
    target = c.labels(original[0])
    assert target.shape == (128, 2) and target.nbytes == 1024
    for data, control in ((original, c.f.control), (twisted, c.transfer.control)):
        chart = control(data[1][:, :32], "inverse", data[0])[0]
        np.testing.assert_allclose(chart(data[1][:, :32].reshape(-1, 2)), target, atol=2.0e-6)
        with pytest.raises(ValueError, match="label"):
            c.evaluate(data, "original", "blind", 3, target)


def test_matches_frozen_neural_and_records_diagnostics():
    a, b, _ = c.transfer.paired(c.cpu.SMOKE, 0)
    p = c.parent(0, 3)
    scores = c.summarize([p])
    for view, data in zip(c.VIEWS, (a, b), strict=True):
        expected, _ = c.r.nested(data, 32, "neural")
        row = p[view]["blind"]
        for key in ("train", *c.r.PROBES):
            assert row[key] == [expected[key]["within"], expected[key]["n"]]
        for key in c.r.CURVES:
            assert row[key] == expected[key]
        for x, y in zip(
            row["optimizer"]["attempts"], expected["optimizer"]["attempts"], strict=True
        ):
            assert x[:-1] == y[:-1]
        assert scores[view + "/inverse"]["passed"]
        assert scores[view + "/supervised"]["latent"]["support"][1] == 128
        for arm in c.ARMS:
            m = p[view][arm]
            assert m["label_bytes"] == (1024 if arm == "supervised" else 0)
            assert max(m["roundtrip"]) < 1.0e-8 and min(m["local_condition"]) >= 1.0
            assert ("latent" in m) == (arm == "supervised")
            if arm not in c.r.CONTROLS:
                opt = m["optimizer"]
                assert opt["selected"] == np.argmin([t[0] for t in opt["attempts"]])
                assert len(opt["attempts"]) == 9


def test_reject_formal(monkeypatch, tmp_path):
    out = tmp_path / "report.json"
    monkeypatch.setattr(
        "sys.argv", ["chart", "--exposure-log", "unused", "--out", str(out), "--panel"]
    )
    with pytest.raises(SystemExit):
        c.main()
    assert not out.exists()
