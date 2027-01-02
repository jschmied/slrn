import numpy as np
import pytest
import torch

from slrn import ig_blind as blind
from slrn import ig_blind_data as data


def test_generic_fit_roundtrip_and_operator():
    rng = np.random.default_rng(42)
    x, y = rng.uniform(-1, 1, (2, 32))
    row = np.column_stack((x, y, 0.2 + x * y - 0.5 * y**6, 0.3 - y + x**4 * y))
    fit = data.fit_record(row)
    assert np.array_equal(fit, fit.astype(np.float32))
    assert np.array_equal(fit, data.fit_record(row[::-1]))
    assert np.max(fit) < 2**24
    coeff = blind.unpack(torch.tensor(fit.reshape(1, 24), dtype=torch.float32))
    reference = data.regress(row)
    for k in range(7):
        a, b = k * (k + 1) // 2, (k + 1) * (k + 2) // 2
        bound = 1.19 * np.abs(reference[a:b]).max() / 254 + 1e-8
        assert np.max(np.abs(coeff[0, a:b].numpy() - reference[a:b])) <= bound
    points = rng.uniform(-0.9, 0.9, (12, 2))
    result = blind.fitted(torch.tensor(points), blind.expand_basis(coeff).expand(len(points), -1))
    u, v = points.T
    features = np.stack([u ** (d - j) * v**j for d in range(7) for j in range(d + 1)], 1)
    np.testing.assert_allclose(result.numpy(), features @ coeff[0].numpy(), atol=1e-8)
    np.testing.assert_allclose(
        result.numpy(), np.column_stack((0.2 + u * v - 0.5 * v**6, 0.3 - v + u**4 * v)), atol=0.015
    )
    assert not data.fit_record(np.zeros((32, 4))).any()
    assert not blind.unpack(torch.zeros(5, 24)).any()


@pytest.fixture(scope="module")
def smoke():
    return blind.fixture(True, torch.device("cpu"))[0]


def test_inputs_and_indexed_control(smoke):
    banks, train, dev = smoke
    assert banks.shape == (12, 2, 4, 38, 4) and train.shape == (256, 25)
    for record in banks.reshape(-1, 38, 4).numpy():
        np.testing.assert_array_equal(data.fit_record(record[:32]), record[32:])
    indexed = blind.evaluate(blind.Indexed(), smoke, True)
    goal = blind.public_goal_report(indexed, dev.numpy())
    full = blind.unpacked_control(banks[-len(dev) :].numpy(), dev.numpy())
    assert goal == {key: indexed[key] for key in blind.VIEWS}
    assert goal["identity"]["shallow"] == full["identity"]["shallow"] == [16, 16]
    assert full["hidden"]["refused_twin"] == 24


def test_paired_budget():
    rows = {}
    shared = None
    for name in blind.cells.ARMS:
        torch.manual_seed(blind.SMOKE)
        model = blind.Model(name)
        rows[name] = blind.work(model)
        assert rows[name]["bank_bytes"] == 384 and rows[name]["state_bytes"] == 88
        if shared is not None:
            for k, v in model.state_dict().items():
                if not k.startswith("core."):
                    assert torch.equal(v, shared[k])
        shared = model.state_dict()
    blind.matched(rows)


@pytest.mark.parametrize("name", blind.cells.ARMS)
def test_correction_edits_and_paired_stop(name, smoke):
    model = blind.Model(name)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    trace = blind.step(model, opt, smoke, 7, (2, 4, 6, 8))
    assert trace.shape == (6,) and torch.isfinite(trace).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    active = blind.evaluate(model, smoke, True)
    paired = blind.public_goal_report(active, smoke[2].numpy())
    for v in blind.VIEWS:
        assert active[v]["diagnostics"] == paired[v]["diagnostics"]
    for raw in active["outputs"]:
        raw[3] = blind.encode(np.full((48, 4), 100, dtype=np.float32))
    assert paired == blind.public_goal_report(active, smoke[2].numpy())
    if name != "direct":
        model.no_correction = True
        off = blind.evaluate(model, smoke, True)
        assert active["memory"] == off["memory"]
        assert active["outputs"][0][1] != off["outputs"][0][1]
