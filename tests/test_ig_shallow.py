import numpy as np
import pytest
import torch

from slrn import ig_shallow as sh
from slrn.ig_cells import ARMS, Model


def test_shape_match_and_shared_initialization():
    rows = {}
    saved = None
    for name in ARMS:
        torch.manual_seed(sh.SMOKE)
        model = Model(name)
        rows[name] = sh.inventory(model)
        assert rows[name]["bank_bytes"] == 384 and rows[name]["state_bytes"] == 80
        if saved is not None:
            for k, v in model.state_dict().items():
                if not k.startswith("core."):
                    assert torch.equal(v, saved[k])
        saved = model.state_dict()
    sh.matched(rows)
    rows["loop"]["core"] *= 2
    with pytest.raises(ValueError):
        sh.matched(rows)


@pytest.mark.parametrize("name", ARMS)
def test_edit_and_gradients(name):
    torch.manual_seed(sh.SMOKE)
    model = Model(name)
    records = torch.randn(4, 4, 6, 4)
    bank = model.bank(records)
    slot = torch.tensor([0, 1, 1, 0])
    altered = model.edit(bank, slot, torch.zeros(4, 6, 4))
    mask = torch.arange(4)[None, :] != slot[:, None]
    assert torch.equal(bank[mask], altered[mask])
    assert not torch.equal(bank[~mask], altered[~mask])
    ex = torch.randn(4, 23)
    ex[:, 8:10] = torch.tensor([0.0, 1.0])
    ex[:, 22] = torch.tensor([1, 2, 4, 5])
    ns = torch.ones(4, dtype=torch.long)
    q = ex[:, :10]
    result = model(bank, q, ns)
    assert all(torch.equal(a, b) for a, b in zip(result, model(altered, q, ns), strict=True))
    loss = sh.cells.losses(result, ex, sh.twin(model, bank, ns, q))
    loss.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_shallow_joint_and_latch():
    ex = np.zeros((5, 23))
    ex[:, 22] = [1, 2, 3, 4, 5]
    halt = np.where(np.arange(1, 5)[None, :] >= ex[:, 22, None], 1.0, -1.0)
    state = np.zeros((5, 4, 2))
    state[0, 1:] = 100
    route = np.zeros((5, 4, 2))
    reject = np.full(5, -1.0)
    result = np.zeros((5, 2)), state, route, halt, reject
    assert sh.unpack(result, ex)["solved"].all()
    reject[0] = 1
    state[1, 0, 0] = 0.021
    route[2, 0, 1] = 1
    halt[3, 3] = -1
    halt[4, 0] = 1
    assert not sh.unpack(result, ex)["solved"].any()


def test_gate_and_complete_matrix():
    m = {"shallow": [90, 100], "changed": [80, 100], "retained": [99, 100], "premature": [2, 100]}
    assert sh.passes(m)
    for k, v in (
        ("shallow", [89, 100]),
        ("changed", [79, 100]),
        ("retained", [0, 0]),
        ("premature", [3, 100]),
    ):
        assert not sh.passes({**m, k: v})
    arms = {k: {"final": {"identity": m, "hidden": m.copy()}} for k in ARMS}
    assert sh.decide(arms)["disposition"] == "DEPTH_REVIEW"
    arms["ig"]["final"]["hidden"]["shallow"] = [0, 10]
    assert sh.decide(arms)["disposition"] == "STOP"
    del arms["gru"]
    with pytest.raises(ValueError):
        sh.decide(arms)


def test_smoke_data_and_scores():
    data, h = sh.fixture(True, torch.device("cpu"))
    banks, train, dev = data
    assert len(h) == 64 and banks.shape == (12, 2, 4, 32, 4)
    assert train.shape == (128, 25)
    assert train[:, 0].max() == 7 and train[:, -1].max() == 5
    assert torch.equal(dev[:, 0, :, :10], dev[:, 1, :, :10])
    assert (dev[:, 0, :, -1] <= 4).sum() == 32
    r = sh.evaluate(Model("ig"), data, True)
    assert r["memory"][0] == r["memory"][2] != r["memory"][1]
    assert r["hidden"]["shallow"][1] == 16 and r["identity"]["shallow"][1] == 16
