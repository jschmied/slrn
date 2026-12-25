import numpy as np
import pytest

from data.priority_a import LAWS, triples, world
from slrn.m7 import Book, Tracker
from slrn.priority_a_extra import consensus
from slrn.priority_a_trace import observe, replace


@pytest.mark.parametrize("law", LAWS)
def test_consensus(law):
    w = world(law, 915100)
    (x, y), _ = triples(w, 915106, "corrupt")
    t, info = consensus(x, y, 915108)
    np.testing.assert_allclose(t, w.operators, atol=1e-10)
    assert set(info["inliers"]) == {len(w.labels) - round(len(w.labels) / 4)}


@pytest.mark.parametrize("arm", ["O5", "HH4"])
def test_traces(arm):
    net = Tracker(arm, Book("gen", 1), 3).eval().requires_grad_(False)
    orig = net.tables()
    obs = observe(net, 5)
    shapes = [(v.size(1), v.size(2)) for v in orig]
    tables, cost, cubic = replace(obs, shapes, "polar", 6)
    assert cost > 0 and cubic > 0
    for a, b in zip(orig, tables, strict=True):
        np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-5)
