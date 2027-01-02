import runpy
from pathlib import Path

import numpy as np
import pytest

from slrn import ig_restarts as r


@pytest.mark.parametrize("arm", r.FACTORS)
def test_nested_matches_both_frozen_fits(arm):
    data = r.f.fixture(r.cpu.SMOKE, 0)
    effort = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "docs/results/i069-2027-01-02/effort.py")
    )
    expected = effort["expanded"](data, arm, 9, 80)
    baseline = r.f.evaluate(data, 32, arm)
    nine, three = r.nested(data, 32, arm)
    assert nine["prefix"][-1] == expected["long"]
    assert nine["edit_prefix"][-1] == expected["edited"]
    assert nine["independent_prefix"][-1] == expected["refit"]
    for k in ("train", *r.PROBES, *r.CURVES):
        assert three[k] == baseline[k]
    trials = nine["optimizer"]["attempts"]
    assert [(x[0], x[1], x[4]) for x in trials] == expected["attempts"]
    assert three["optimizer"]["selected"] in (0, 3, 6)
    assert nine["optimizer"]["selected"] == np.argmin([row[0] for row in trials])


def test_boundary_resampling_and_ceiling():
    def case(success):
        row = {k: [success, 20] for k in r.PROBES}
        row.update({k: [32] * 6 for k in r.CURVES})
        return row

    def parent(value):
        methods = {a: case(20) for a in (*r.FACTORS, "inverse", "degree10", "cheb10")}
        methods.update({a + "-3": case(20) for a in r.FACTORS})
        methods["cubic"] = case(value)
        return {"original": {size: methods for size in r.SIZES}}

    parents = [parent(18), parent(20)]
    summary = r.summarize(parents, ("original",), r.cpu.SMOKE)
    assert summary["primary"]["original"]
    assert summary["scores"]["original/32/cubic"]["failed_parents"] == [0]
    np.testing.assert_allclose(
        summary["paired"]["original/32/cubic vs original/32/cubic-3"][0], [-0.05, -0.10, 0]
    )
    parents[1]["original"]["32"]["cubic"]["edit"] = [19, 20]
    assert not r.summarize(parents, ("original",), r.cpu.SMOKE)["primary"]["original"]
    parents[0]["original"]["32"]["inverse"]["outside"] = [19, 20]
    with pytest.raises(ValueError, match="inverse"):
        r.summarize(parents, ("original",), r.cpu.SMOKE)
