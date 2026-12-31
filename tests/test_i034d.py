"""I-034d tests on smoke seed 891818 only (never the formal or projection seeds)."""

import collections

import pytest

from slrn import ec6
from slrn import ec6_solver as solver
from slrn import ec6_x4r as pilot
from slrn import i034d as d
from slrn import i034d_pool as dp

S = d.SMOKE_SEED


@pytest.fixture(scope="module")
def pools():
    return d.build_pools((S,), smoke=True)[S]


def test_selection_rule_balance():
    sel = dp.selected_rows(400)
    assert len(sel) == 200
    assert collections.Counter(sel.values()) == {1: 67, 2: 67, 3: 66}
    assert collections.Counter(i % 8 for i in sel) == {t: 25 for t in range(8)}
    assert all(i % 2 == (i // 8) % 2 for i in sel)


def test_offq_pool_preserves_rows_and_certifies(pools):
    base, offq = pools["base"], pools["offq"]
    changed = [(a, b) for a, b in zip(base, offq) if a is not b]
    assert changed and all(a.slice_name in dp.OFFQ_SLICES for a, _ in changed)
    for a, b in changed:
        assert (a.q_s, a.q_op, a.label, a.target) == (b.q_s, b.q_op, b.label, b.target)
        assert len(a.observations) == len(b.observations)
        direct = {(x, ops[0]): y for x, ops, y in b.observations if len(ops) == 1}
        for (x0, ops0, y0), (x1, ops1, y1) in zip(a.observations, b.observations):
            if ops1 == ops0 and x1 == x0:
                continue
            # word replaces the removed fact (u, [b], y) via a retained anchor (x, [a], u)
            assert len(ops1) == 2 and ops1[1] == ops0[0] != b.q_op and y1 == y0
            assert direct[(x1, ops1[0])] == x0
        cert = solver.solve_query(list(b.observations), b.q_s, b.q_op)
        assert cert.label == a.label and (a.label != "forced" or cert.value == a.target)


def test_offq_transform_is_deterministic(pools):
    again = d.build_pools((S,), smoke=True)[S]["offq"]
    assert ec6.digest_pool(again) == ec6.digest_pool(pools["offq"])


def test_offq_singles_every_row_and_seed_required():
    singles, _ = pilot.build_pilot_check_suite(S, smoke=True)
    with pytest.raises(TypeError):
        dp.offq_singles(singles)
    out = dp.offq_singles(singles, seed=S)
    for sn in dp.OFFQ_SLICES:
        assert len(out[sn]) == len(singles[sn])
        ks = [sum(len(o[1]) > 1 for o in e.observations) for e in out[sn]]
        assert ks == [dp.K_CYCLE[i % 3] for i in range(len(ks))]


def test_overlap_check_refuses_collisions(pools):
    fp = set(map(pilot.input_fp, pools["base"][:3]))
    with pytest.raises(ValueError, match="overlaps a panel"):
        d.overlap_check(fp, set(), {S: pools})
    with pytest.raises(ValueError, match="historical"):
        d.overlap_check({"x"}, {"x"}, {S: pools})
    # within-panel repeats are not cross-panel collisions
    assert d.overlap_check({"a", "b"}, {"c"}, {S: pools})


def test_exposure_ledger_rules(tmp_path):
    log = tmp_path / "exp.md"
    seeds = d.DEV_SEEDS + (d.PANEL_SEED,)
    log.write_text("- RESERVED 891815 891816 891817\n")
    d.check_exposure(log.read_text(), seeds, log)
    d.mark_drawn(log, seeds, tmp_path / "run")
    with pytest.raises(ValueError, match="already drawn"):
        d.check_exposure(log.read_text(), seeds, log)
    log.write_text("- UNRESERVED 891815 891816 891817\n")
    with pytest.raises(ValueError, match="not reserved"):
        d.check_exposure(log.read_text(), seeds, log)


def test_formal_run_requires_ledger_before_any_draw(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("drawn before ledger checks")

    monkeypatch.setattr(d, "build_panel", boom)
    monkeypatch.setattr(d, "build_pools", boom)
    with pytest.raises(ValueError, match="exposure log required"):
        d.run(tmp_path / "r")
    log = tmp_path / "exp.md"
    log.write_text("- RESERVED 891815\n")
    with pytest.raises(ValueError, match="not reserved"):
        d.run(tmp_path / "r", exposure_log=log)
    assert not (tmp_path / "r").exists() and "DRAWN" not in log.read_text()


def _summary(w0, w3, w3_20, d1=120, d2f=100, d2e=100, amb=(0, 0)):
    by = lambda a, b: {"0": {"both": a}, "3": {"both": b}}  # noqa: E731
    return {
        "binding": {"13": {"common": {"by_words": by(w0, w3)}},
                    "20": {"common": {"by_words": by(0, w3_20)}}},
        "original_d1_7of8": {"exact": d1},
        "original_d2_hop1": {"forced": d2f, "exact": d2e},
        "original_d1_partial_ambig": {"wrong_commit": amb[0]},
        "original_d2_ambig": {"wrong_commit": amb[1]},
    }


def test_decision_supported_and_boundaries():
    base = _summary(30.0, 10.0, 10.0)
    good = _summary(30.0, 18.0, 12.0)
    r = d.seed_decision(base, good)
    assert all(r["primary"].values()) and all(r["guards"].values()) and all(r["baseline"].values())
    assert d.verdict({"a": r, "b": r}) == "SUPPORTED"
    # gain just below 8 (unrounded) fails
    assert not d.seed_decision(base, _summary(30.0, 17.99, 12.0))["primary"]["gain"]
    # d2_hop1: drop 12 passes, drop 13 blocks
    assert d.seed_decision(base, _summary(30.0, 18.0, 12.0, d2f=88))["guards"]["d2_no_regression"]
    r13 = d.seed_decision(base, _summary(30.0, 18.0, 12.0, d2e=87))
    assert not r13["guards"]["d2_no_regression"]
    assert d.verdict({"a": r, "b": r13}) == "UNRESOLVED"
    # ambiguous false commits: +2 passes, +3 fails
    assert d.seed_decision(base, _summary(30.0, 18.0, 12.0, amb=(2, 2)))["guards"]["ambig"]
    assert not d.seed_decision(base, _summary(30.0, 18.0, 12.0, amb=(3, 0)))["guards"]["ambig"]


def test_decision_not_supported_needs_baseline():
    base = _summary(30.0, 10.0, 10.0)
    flat = d.seed_decision(base, _summary(30.0, 11.0, 10.0))
    assert d.verdict({"a": flat, "b": flat}) == "NOT_SUPPORTED"
    # base at ceiling (W3 > 24): no room for +8 -> UNRESOLVED, not NOT_SUPPORTED
    ceil = d.seed_decision(_summary(30.0, 25.0, 10.0), _summary(30.0, 26.0, 10.0))
    assert d.verdict({"a": flat, "b": ceil}) == "UNRESOLVED"
    # base incompetent (d1 < 116) -> UNRESOLVED even with a gain
    weak = d.seed_decision(_summary(30.0, 10.0, 10.0, d1=115), _summary(30.0, 18.0, 12.0))
    assert d.verdict({"a": weak, "b": weak}) == "UNRESOLVED"
    lowb = d.seed_decision(_summary(25.9, 10.0, 10.0), _summary(25.9, 11.0, 10.0))
    assert d.verdict({"a": flat, "b": lowb}) == "UNRESOLVED"


def test_smoke_run_and_verify(tmp_path):
    root = tmp_path / "smoke"
    rep = d.run(root, smoke=True)
    assert rep["decision"] is None
    census = rep["word_census"][str(S)]
    assert census["base"]["d1_7of8"]["offq_words"] == 0
    assert census["offq"]["d1_7of8"]["offq_words"] > 0
    again = d.run(root, smoke=True, verify=True)
    assert again["pool_digests"] == rep["pool_digests"]


def test_verify_detects_tamper(tmp_path):
    root = tmp_path / "smoke"
    d.run(root, smoke=True)
    rp = root / "report.json"
    data = rp.read_bytes()
    rp.write_bytes(data.replace(b'"smoke": true', b'"smoke": false', 1))
    with pytest.raises(ValueError):
        d.run(root, smoke=True, verify=True)


def test_historical_i034c_branch_includes_every_view():
    from slrn import i034c as c
    singles, pairs = pilot.build_pilot_check_suite(S, smoke=True)
    panel = c.Panel(singles, pairs, S)
    got = d.historical_panel_fps(S, smoke=True)  # any seed other than 891695 takes the Panel branch
    assert got == set(panel.fps)
    renamed = set()
    for (view, sn), (eps, _cols) in c.probe.views(singles, S).items():
        if view == "renamed":
            renamed |= set(map(pilot.input_fp, eps))
    raw = set(map(pilot.input_fp, [e for g in singles.values() for e in g]))
    unique = renamed - raw
    assert unique and unique <= got
    with pytest.raises(ValueError, match="historical"):
        d.overlap_check({next(iter(unique))}, got, {})


def test_losing_concurrent_caller_leaves_no_directory(tmp_path):
    log = tmp_path / "exp.md"
    seeds = d.DEV_SEEDS + (d.PANEL_SEED,)
    log.write_text("- RESERVED 891815 891816 891817\n")
    d.mark_drawn(log, seeds, tmp_path / "winner")
    with pytest.raises(ValueError, match="already drawn"):
        d.mark_drawn(log, seeds, tmp_path / "loser")
    assert (tmp_path / "winner").is_dir() and not (tmp_path / "loser").exists()
    assert log.read_text().count("DRAWN") == 3
