import pytest

from slrn.routing_fit import batches
from slrn.routing_matched import check_pair, matched, plans
from slrn.routing_run import run


def test_matched_recipe():
    a, b = plans("cuda", False)
    assert a["seed"] == 891101 and a["family"] == "scalar" and a["law"] == "D4"
    assert a["steps"] == 12000 and a["size"] == 96
    assert (a["regime"], b["regime"]) == ("A", "B")
    assert {k for k in a if a[k] != b[k]} == {"name", "regime", "supervision"}
    x = next(batches(b["seed"], b["law"], b["steps"], b["size"], b["schedule"]))
    assert x.ids.shape == (96, 12)


def test_separate_control(tmp_path):
    root, extra = tmp_path / "chain", tmp_path / "matched"
    a, b = plans("cpu", True)
    baseline = run(root, a)
    with pytest.raises(ValueError, match="separate"):
        matched(root, root / "nested", "cpu", True)
    receipt = matched(root, extra, "cpu", True)
    assert set(receipt["cells"]) == {a["name"], b["name"]}
    assert list(root.iterdir()) == [root / a["name"]]
    assert matched(root, extra, "cpu", True, verify_only=True) == receipt
    with pytest.raises(FileExistsError):
        matched(root, extra, "cpu", True)
    with pytest.raises(ValueError, match="initialization"):
        check_pair(baseline, {**baseline, "files": {"init.pt": "bad"}})
    with pytest.raises(ValueError, match="stream"):
        check_pair(baseline, {**baseline, "stream": {}})
