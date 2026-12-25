import numpy as np
import pytest
import torch

from slrn.m7 import Book, Tracker
from slrn.m7b import calibrate, correct, metric


def test_leave_one_out():
    rng = np.random.default_rng(128)
    h = rng.standard_normal((960, 12))
    y = rng.permutation(np.repeat(np.arange(120), 8))
    choice, centers, scores = calibrate(h, y, np.ones(12), [5, 5, 2])
    expected = []
    for z in np.split(h, [5, 10], axis=1):
        sums = np.zeros((120, z.shape[1]))
        np.add.at(sums, y, z)
        hits = 0
        for i, k in enumerate(y):
            removed = sums.copy()
            removed[k] -= z[i]
            scores_i = removed @ z[i] / np.linalg.norm(removed, axis=1)
            hits += int(scores_i.argmax() == k)
        expected.append(hits)
    assert [s[0] for s in scores] == expected
    assert expected[choice] == max(expected)
    assert [c.shape for c in centers] == [(120, 5), (120, 5), (120, 2)]


def test_ties_and_selection():
    h = np.tile(np.eye(4), (240, 1))
    y = np.repeat(np.arange(120), 8)
    assert not correct(h, y).all()
    assert metric(np.ones((960, 120)), y)["pairs"] == 0
    with pytest.raises(ValueError):
        calibrate(h, y * 0, np.ones(4), [4])


@pytest.mark.parametrize("arm", ["O5", "HH4"])
def test_frozen_heads(arm):
    net = Tracker(arm, Book("gen", 33), 17).eval().requires_grad_(False)
    x = torch.tensor([[1, 2, 3, 4], [4, 2, 1, 1]])
    ops = net.tables()
    h = net.run(x, ops)
    y = torch.cat((x[:, :2], torch.zeros(2, 1, dtype=x.dtype), x[:, 2:]), 1)
    assert torch.equal(h, net.run(y, ops))
