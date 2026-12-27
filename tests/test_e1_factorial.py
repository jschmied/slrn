import numpy as np
import pytest
import torch

from data.dihedral import ORDERS
from data.e1_floor import twins
from slrn.e1 import build
from slrn.e1_factorial import EVENTS, VIEWS, decode, first_event, replay, score
from slrn.e1_factorial_run import load_fit, paired, summarize


@pytest.mark.parametrize(("law", "depth"), [("D4", 3), ("S3", 2)])
def test_oracles_and_contrasts(law, depth):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(943)
        b = twins(84, law, 8, depth, True)
        a = replay(build("SO4x3", 2 * ORDERS[law]), b, law)
    assert a["ok"].shape == (24, len(b.start))
    assert np.all(a["kind"][~a["ok"]] > 0)
    for j, (mem, route, ops, time) in enumerate(VIEWS):
        if route == "route" and time == "time":
            assert a["route_ok"][j].all()
            if ops == "ops":
                assert a["ok"][j].all()
        if ops == "head":
            for key in ("step", "route_ok", "branch_ok"):
                np.testing.assert_array_equal(a[key][j], a[key][j + 2])
        if time == "time":
            assert a["stop_ok"][j].all()
        if mem == "m8b" and route == "route":
            assert a["m8b_route_payload_l2"].max() < 1e-4
    stats = summarize(a)
    assert len(stats["pair_edges"]) == 60
    for x, y, gain, loss in stats["pair_edges"]:
        assert stats["counts"][y]["both"] - stats["counts"][x]["both"] == gain - loss


def test_ties_and_first_event():
    assert decode(torch.tensor([[0.0, 0.0], [2.0, 1.0]])).tolist() == [-1, 0]
    assert paired(np.array([1, 0, 1, 1], bool)).tolist() == [True, False]
    flags = np.zeros((2, 3, len(EVENTS)), bool)
    flags[0, 1, 3:] = True
    flags[0, 2, 0] = True
    hop, kind = first_event(flags)
    assert hop.tolist() == [2, 0] and kind.tolist() == [4, 0]


def test_distinguish_early_halt_and_bad_prefix():
    b = twins(97, "D4", 8, 3)
    a = replay(build("SO4x3", 8), b, "D4")
    t = {k.removeprefix("slot_route_"): v for k, v in a.items() if k.startswith("slot_route_")}
    t["hazard"][:] = 1
    t["pred"][:] = -1
    result = score(b, t, a["truth"], True, False, False)
    assert np.all(result["kind"] == EVENTS.index("halt") + 1)
    assert np.all(result["probe_kind"] == EVENTS.index("execution") + 1)
    assert not result["branch_ok"].any()
    assert not result["route_ok"].any()
    t["hazard"][:] = -1
    result = score(b, t, a["truth"], True, True, False)
    assert np.all(result["step"] == b.route.shape[1])
    assert np.all(result["hop"] == 3)
    assert np.all(result["kind"] == EVENTS.index("halt") + 1)


def test_wrong_report_rejected_before_weights(tmp_path):
    d = tmp_path / "floor-D4-SO4x3-841301"
    d.mkdir()
    (d / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="unrecognized"):
        load_fit(tmp_path, "D4", 841301)
