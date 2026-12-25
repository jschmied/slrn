from itertools import islice

import pytest

from slrn.routing_fit import batches
from slrn.routing_long_confirm import replication
from slrn.routing_long_grid import ARMS, CASES, GRID, check_pair, decision, grid_plan, held_out


def test_matched_grid():
    assert CASES == (("D4", 891103), ("D4", 891104), ("D4", 891105), ("D4", 891106), ("S3", 891104))
    assert ARMS == (("scalar", "A"), ("scalar", "B"), ("mlp", "B"))
    assert len({grid_plan(*key, "cuda", False)["name"] for key in GRID}) == len(GRID) == 15
    for case, arm in GRID:
        law, seed = case
        p = grid_plan(case, arm, "cuda", False)
        old = replication(law, seed, "cuda", False)
        delta = {k for k in old if p[k] != old[k]}
        assert delta <= {"name", "family", "regime", "supervision"}
        assert p["name"].startswith(f"grid-confirm-{law}-{seed}-{'-'.join(arm)}-")
        assert p["steps"] == 12000 and p["stage"] == "confirm"
        assert (p["family"], p["regime"]) == arm
        assert p["supervision"] == ("answer-only" if arm[1] == "A" else "privileged")
        stream = batches(seed, law, p["steps"], p["size"], p["schedule"])
        assert all(b.ids.shape == (96, 12) for b in islice(stream, 3))
        assert grid_plan(case, arm, "cpu", True)["steps"] == 6


def test_joint_by_depth():
    rows = {
        f"novel-{k}-d{d}": {"n": 96, "joint": 96} for k in (8, 12, 16) for d in range(1, k // 2 + 1)
    }
    rows["id-16-d8"] = rows["novel-16-twin3"] = {"n": 96, "joint": 0}
    for depth, minimum, n in [(4, 274, 288), (6, 183, 192), (8, 92, 96)]:
        row = rows[f"novel-16-d{depth}"]
        row["joint"] = 96 - (n - minimum)
        result = held_out(rows)
        assert result["pass"]
        assert result["depths"][f"d{depth}"] == {"joint": minimum, "n": n, "pass": True}
        row["joint"] -= 1
        assert not held_out(rows)["pass"]
        row["joint"] = 96
    rows["novel-16-d8"]["n"] = 95
    with pytest.raises(ValueError):
        held_out(rows)
    del rows["novel-16-d8"]
    with pytest.raises(KeyError):
        held_out(rows)


def test_same_arm_across_seeds():
    scores = {
        (case, arm): {"pass": case[0] == "S3" or (case[1] <= 891104) == (arm == ARMS[0])}
        for case, arm in GRID
    }
    assert not decision(scores)["success"]
    scores[(("D4", 891105), ARMS[0])]["pass"] = True
    result = decision(scores)
    assert result["success"] and result["winners"] == ["scalar-A"]
    assert result["D4_pass_seeds"]["scalar-A"] == [891103, 891104, 891105]
    del scores[GRID[-1]]
    with pytest.raises(ValueError, match="incomplete"):
        decision(scores)


def test_pairing():
    streams, starts = {}, {}

    def check(family="scalar", law="D4", init="a", order="x", multiset="y"):
        check_pair(
            {"law": law, "seed": 891104, "family": family},
            {"files": {"init.pt": init}, "stream": {"order": order, "multiset": multiset}},
            streams,
            starts,
        )

    check()
    check(law="S3", init="b", order="z")
    check(family="mlp", init="b")
    with pytest.raises(ValueError, match="initialization"):
        check(init="b")
    with pytest.raises(ValueError, match="graph"):
        check(family="mlp", order="z")
    with pytest.raises(ValueError, match="graph"):
        check(multiset="z")


def test_refuse_mixed_root_and_missing_receipts(tmp_path, monkeypatch):
    import json
    import sys

    from slrn.routing_long_grid import main

    monkeypatch.setattr(sys, "argv", ["grid", str(tmp_path), "--smoke", "--verify-only"])
    with pytest.raises(FileNotFoundError):
        main()
    assert not list(tmp_path.iterdir())
    plan = grid_plan(*GRID[-1], "cuda", False)
    out = tmp_path / plan["name"]
    out.mkdir()
    (out / "plan.json").write_text(json.dumps(plan))
    monkeypatch.setattr(sys, "argv", ["grid", str(tmp_path), "--smoke", "--resume", "--index", "0"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and list(tmp_path.iterdir()) == [out]
    out.rename(tmp_path / "pilot-D4")
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and len(list(tmp_path.iterdir())) == 1
