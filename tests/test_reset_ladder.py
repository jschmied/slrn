import numpy as np
import pytest
import torch

from slrn import reset_ladder as l
from slrn import reset_maps as m

SEED = l.cpu.SMOKE


def test_paired_sensor_and_disclosure():
    left, x = l.prepared("squareD", SEED, True)
    right, y = l.prepared("fifthD", SEED, True)
    np.testing.assert_array_equal(left.q, right.q)
    for k in x:
        for i in [0, 1]:
            np.testing.assert_array_equal(x[k][i], y[k][i])
    s = x["train"][0][:, 0]
    f = (left.render(s) - right.render(s)) @ right.q
    np.testing.assert_allclose(np.delete(f, 2, axis=1), 0, atol=1e-12)
    np.testing.assert_array_equal(l.sensor("hiddenD", SEED).q, l.sensor("givenD", SEED).q)
    c = l.checks(right, y, SEED)
    assert c["quadratic"]["passed"] and not c["linear"]["passed"]
    assert c["oracle_fit"]["pass"] and not c["shuffled"]["pass"]


@pytest.mark.parametrize("name", l.B)
def test_reference_no_answer_channel(name):
    view, panels = l.prepared(name, SEED, True)
    _, a, o = panels["train"]
    with pytest.raises(ValueError):
        m.fit("joint", o, a, SEED, 1, view)
    api, meta = m.fit("reference", o, a, SEED, 0, view)
    assert meta["common_objective"] < 1e-20
    assert l.evaluate(api, view, panels, l.cpu.unit(l.flat(o)))["pass"]


def test_gradient_block():
    _, p = l.prepared("squareD", SEED, True)
    _, a, x = p["train"]
    torch.manual_seed(SEED)
    model = m.Chart(8, 3, "blocked").double()
    for block in (True, False):
        model.zero_grad()
        m.losses(model, torch.tensor(x), torch.tensor(a), block)[1:].sum().backward()
        assert bool(model.lin.weight.grad.abs().max() == 0) == block


def test_time_and_invalid():
    assert l.schedule(40, 10) == list(l.B[1:])
    assert l.schedule(30, 10) == list(l.B[1:-1])
    assert l.schedule(10, 10) == ["squareC"]
    assert not l.summary([0, np.nan])["passed"]
    assert len(l.A) == 8 and len(l.B) * len(m.KINDS) == 45
