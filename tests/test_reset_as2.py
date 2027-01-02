"""AS-2 E0 regression controls. No draws, training or held inputs."""

import hashlib
import json
import sys
from copy import deepcopy
from fractions import Fraction
from itertools import permutations, product

import pytest

from slrn import reset_as2 as runner
from slrn.reset_twin_check import Checker
from slrn.reset_twin_search import Search
from slrn.reset_twins import CAP, FAMILIES, Solver, problem


@pytest.fixture(scope="module")
def smoke():
    return runner.layout(False, False)


@pytest.mark.parametrize(("swap", "reverse"), list(product((False, True), repeat=2)))
def test_tables_and_certificates(swap, reverse):
    for family in FAMILIES:
        public = problem(family, swap, reverse)
        c = Checker(public, family, swap, reverse)
        s = Solver(public)
        result = runner.audit(s, c)
        assert "conflict" in result["rejected"]
        assert s.root == (() if family == "conflict" else c.ids)
        if family == "contingent":
            assert set(result["rejected"]) == {"survivor", "table", "separator", "conflict"}
            tree = Search(s)
            assert tree.tree(s.root) == (2, 8, 3 if reverse else 4)
            assert [v["solved"] for v in tree.fixed_orders] == [0, 1, 2, 4, 4]
            assert [tree.ceiling(s.root, k) for k in range(5)] == [0, 1, 4, 4, 4]


def test_relabeling(smoke):
    # Exercise the opposite numbering and bit convention without a formal run.
    alternate = runner.layout(True, True)
    assert runner.signature(smoke) == runner.signature(alternate)
    assert smoke["qualified"] == alternate["qualified"] == ["eig", "ec2", "minimax"]
    assert sum(len(f["pairs"]) for f in smoke["families"].values()) == 8


def test_checker_independent_of_table_simulator(monkeypatch):
    from slrn import reset_twins

    public = problem("exchange")
    monkeypatch.setattr(reset_twins, "observe", lambda *_: 1)
    oracle = Checker(public, "exchange", False, False)
    assert oracle.menu[0][-2:] == (0, 0) and oracle.menu[1][-2:] == (1, 0)
    with pytest.raises(ValueError, match="checker mismatch"):
        runner.audit(Solver(public), oracle)


def test_tampering():
    public = problem("direct")
    damaged = dict(public, menu=public["menu"][:-1])
    with pytest.raises(ValueError, match="legal probes"):
        Checker(damaged, "direct", False, False)
    damaged = dict(public, tables=public["tables"][::-1])
    with pytest.raises(ValueError, match="action table"):
        Checker(damaged, "direct", False, False)
    s = Solver(public)
    c = Checker(public, "direct", False, False)
    log = public["passive"]
    cert = s.submit(s.root, log)
    cert["queries"]["visible"]["answer"] = 0
    with pytest.raises(ValueError, match="submitted answer"):
        c.verify(cert, log)
    cert = s.submit(s.root, log)
    cert["queries"]["theta"]["permanent"] = True
    with pytest.raises(ValueError, match="permanence"):
        c.verify(cert, log)


def test_impossible_and_conflicts(smoke):
    f = smoke["families"]
    for row in f["hidden"]["policies"].values():
        assert len(row["nodes"]) == 1
        assert all(t["calls"] == 0 and t["visible"] == 1 and not t["rule"] for t in row["curve"])
    sub = f["hidden"]["submissions"][0]["submission"]
    assert sub["queries"]["theta"]["permanent"]
    assert "separator" not in sub["queries"]["theta"]
    conflict = f["conflict"]
    assert all(t["conflict"] and t["calls"] == 0 for t in conflict["policies"].values())
    assert conflict["submissions"][0]["submission"] == {
        "status": "INCONSISTENT",
        "ids": (),
        "conflict": (2, 4),
    }
    assert conflict["canonical"][0]["restore"] == conflict["canonical"][0]["remove_last"]
    s = Solver(problem("exchange"))
    # Default W cannot reveal a hidden toggle. An impossible reply must override V.
    log = s.public["passive"] + ((s.public["menu"][-1], 1),)
    assert not s.filter(log)
    assert "queries" not in s.submit((), log)


def test_partial_and_edit_controls(smoke):
    f = smoke["families"]["partial"]
    assert f["search"]["objective"] == "i"
    assert len(f["canonical"]) == 2
    for row in f["policies"].values():
        assert all(t["rule"] == t["j"] == t["vector"] == 0 for t in row["curve"])
    assert f["policies"]["minimax"]["curve"][1]["i"] == 1
    assert f["policies"]["random"]["curve"][4]["i"] == Fraction(2, 3)
    for x in f["edit_comparisons"]:
        assert x["posterior"]["changed"] == ["i"] and not x["frozen"]["changed"]
    f = smoke["families"]["contingent"]
    for row in f["canonical"]:
        before = f["submissions"][row["deletion"]]["submission"]
        assert row["deletion"] == row["before"]
        assert runner.certified(before, "i") and not runner.certified(before, "j")
        assert all(
            runner.certified(f["submissions"][r]["submission"], "rule") for r in row["by_bit"]
        )
    assert f["submissions"][0]["brier"]["0"]["rule"] == Fraction(3, 4)


def test_order_vs_envelope(smoke):
    f = smoke["families"]["contingent"]
    assert f["search"]["adaptive"][1] == 1
    for method in ("minimax", "ec2", "eig"):
        row = f["policies"][method]
        assert [x["solved"] for x in row["curve"]] == [0, 0, 1, 1, 1]
        assert row["curve"][2]["paired_edit"] == 1
        assert row["curve"][4]["calls"] == 2
        assert row["curve"][4]["transitions"] == 4
    assert f["policies"]["fixed"]["curve"][2]["solved"] == Fraction(1, 2)
    assert f["policies"]["passive"]["curve"][4]["matched_cost"] == 5


@pytest.mark.parametrize("family", ["direct", "exchange", "contingent", "partial"])
def test_random_exact_vs_unrolled_orders(smoke, family):
    # Separate calculation from the specification. Every ordered sample without
    # replacement has equal mass. Exhaust all length-four completions after stops.
    f = smoke["families"][family]
    if family in ("direct", "exchange"):
        matrix = [(1, 1, 0, 0) + ((i, i, 0) if family == "direct" else (i, 0)) for i in range(2)]
    else:
        matrix = [
            (1, 1, 0, 0, i) + (((1 - i) * j, i * j, 0) if family == "contingent" else (0,))
            for i, j in product(range(2), repeat=2)
        ]
    target = 2 if family == "partial" else 1
    n = len(matrix)
    orders = list(permutations(range(len(matrix[0])), CAP))
    for k, t in enumerate(f["policies"]["random"]["curve"]):
        hits = calls = flips = 0
        for order in orders:
            for i, world in enumerate(matrix):
                ids = set(range(n))
                for p in order[:k]:
                    calls += 1
                    prev = ids
                    ids = {a for a in ids if matrix[a][p] == world[p]}
                    if (i ^ 1) in prev and (i ^ 1) not in ids and len(ids) == len(prev - ids) == 1:
                        flips += 1
                    if len(ids) == target:
                        hits += 1
                        break
        denom = n * len(orders)
        assert t["solved"] == Fraction(hits, denom)
        assert t["calls"] == Fraction(calls, denom)
        if target == 1:
            assert t["paired_edit"] == Fraction(flips, denom)
            assert t["paired_edit"] + t["absent"] + t["inconclusive"] == 1


def test_fail_closed(smoke):
    f = smoke["families"]["direct"]
    public = f["public"]
    ev = runner.Evidence(Solver(public), Checker(public, "direct", False, False))
    tree = deepcopy(runner.decision_log(Search(ev.s), "minimax", ev))
    p, left, _ = tree[0][1][0]
    tree[0][1][0] = (p, left, None)
    with pytest.raises(ValueError, match="split mismatch"):
        runner.score(tree, ev)


def test_smoke_receipt(monkeypatch, tmp_path):
    out = tmp_path / "twins.json"
    monkeypatch.setattr(sys, "argv", ["runner", "--smoke", "--out", str(out)])
    assert runner.run() == 0
    data = json.loads(out.read_bytes())
    assert data["artifact_bytes"] == out.stat().st_size
    assert data["outcome"] == "SMOKE" and data["complete"] and len(data["layouts"]) == 1
    assert data["limit_s"] == 600 and data["cap"] == 4 and len(data["pins"]) == 4
    for f in data["layouts"][0]["families"].values():
        assert f["input_sha256"] == hashlib.sha256(runner.encode(f["public"])).hexdigest()
    before = out.read_bytes()
    with pytest.raises(FileExistsError):
        runner.run()
    assert out.read_bytes() == before


@pytest.mark.parametrize("exc", [MemoryError, TimeoutError, ValueError])
def test_interrupt(monkeypatch, tmp_path, exc):
    def fail(*_):
        raise exc("interrupted")

    monkeypatch.setattr(runner, "layout", fail)
    out = tmp_path / "partial.json"
    monkeypatch.setattr(sys, "argv", ["runner", "--open", "--out", str(out)])
    if exc == ValueError:
        with pytest.raises(ValueError):
            runner.run()
    else:
        assert runner.run() == 2
    data = json.loads(out.read_bytes())
    assert not data["complete"]
    assert data["outcome"] == ("INVALID" if exc == ValueError else "INCOMPLETE")


def test_interruption_preserves_completed_layout(smoke, monkeypatch, tmp_path):
    out = tmp_path / "interrupted.json"

    def interrupt(swap, reverse):
        if swap or reverse:
            assert len(json.loads(out.read_bytes())["layouts"]) == 1
            raise TimeoutError("second layout")
        return smoke

    monkeypatch.setattr(runner, "layout", interrupt)
    monkeypatch.setattr(sys, "argv", ["runner", "--open", "--out", str(out)])
    assert runner.run() == 2
    data = json.loads(out.read_bytes())
    assert data["outcome"] == "INCOMPLETE" and not data["complete"]
    assert len(data["layouts"]) == 1 and data["artifact_bytes"] == out.stat().st_size


def test_reject_policy_support_and_early_stop():
    public = problem("exchange")
    ev = runner.Evidence(Solver(public), Checker(public, "exchange", False, False))
    tree = runner.decision_log(Search(ev.s), "random", ev)
    tree[0][1].pop()
    with pytest.raises(ValueError, match="random support"):
        runner.score(tree, ev, policy="random")
    tree[0][1].clear()
    with pytest.raises(ValueError, match="stop mismatch"):
        runner.score(tree, ev, policy="minimax")
