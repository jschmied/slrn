import numpy as np
import pytest

from slrn.routing_eval import panels
from slrn.routing_fit import batches
from slrn.routing_long_confirm import GRID, replication, token_map
from slrn.routing_run import cell, plan_for


@pytest.mark.parametrize(("law", "seed"), GRID)
def test_long_training_with_confirm_panels(law, seed):
    p = replication(law, seed, "cuda", False)
    old = plan_for(cell("confirm", seed, "scalar", "A", law), "cuda", False)
    assert old["steps"] == 1250 and p["steps"] == 12000
    assert {k for k in old if old[k] != p[k]} == {"name", "steps"}
    assert p["supervision"] == "answer-only" and p["post_pilot"]
    b = next(batches(seed, law, p["steps"], p["size"], p["schedule"]))
    assert b.ids.shape == (96, 12) and sorted(b.lengths) == [1] * 48 + [2] * 48
    grid = {k: v for k, v, _ in panels(seed, law, p["stage"], False)}
    assert len(grid) == 51 and grid["novel-16-d8"].ids.min() >= 512
    assert grid["id-12-twin3"].ids.max() < 512
    assert replication(law, seed, "cpu", True)["steps"] == 6


def test_token_map():
    x = np.array([[0, 0, 9], [0, 2, 0]])
    assert token_map(x)["permutation"] and token_map(x)["map"] == [1, 0]
    for row in ([0, 0, 0], [1, 0, 9], [0, 1, 1], [0, 1, 0]):
        x[0] = row
        assert not token_map(x)["permutation"]
