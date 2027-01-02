import pytest

from slrn import ig_chart_effort as effort


def test_supervised_baseline_parity():
    baseline = effort.c.parent(0, 3)
    actual = effort.parent(0, limit=80)
    for view in effort.c.VIEWS:
        expected = baseline[view]["supervised"]
        row = actual[view]["supervised"]
        for key in ("train", "latent", "bytes", "roundtrip", *effort.c.r.GATES):
            assert row[key] == expected[key]
        for key in ("selected", "starts_sha256"):
            assert row["optimizer"][key] == expected["optimizer"][key]
        for x, y in zip(
            row["optimizer"]["attempts"], expected["optimizer"]["attempts"], strict=True
        ):
            assert x[:-1] == y[:-1]


def test_800_iteration_diagnostic():
    report = {"systems": 1}
    assert effort.work(report, lambda: None)
    assert set(report["scores"]) == {f"{v}/{a}" for v in effort.c.VIEWS for a in effort.ARMS}
    for view in effort.c.VIEWS:
        opt = report["parents"][0][view]["supervised"]["optimizer"]
        trials = opt["attempts"]
        assert len(trials) == 9 and 80 < max(t[2] for t in trials) <= 800
        assert opt["selected"] == min(range(9), key=lambda j: trials[j][0])
        assert report["scores"][view + "/inverse"]["passed"]
    assert report["both_passed"] == all(
        report["scores"][v + "/supervised"]["passed"] for v in effort.c.VIEWS
    )


def test_no_formal_mode(monkeypatch, tmp_path):
    out = tmp_path / "unused.json"
    monkeypatch.setattr(
        "sys.argv", ["effort", "--panel", "--exposure-log", "unused", "--out", str(out)]
    )
    with pytest.raises(SystemExit):
        effort.main()
    assert not out.exists()
