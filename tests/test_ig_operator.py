import numpy as np
import pytest
import torch

from slrn import ig_operator as op


def test_chart_transport_and_discrete_read():
    z = np.array([[0.2, -0.4], [-0.12, 0.53], [0.3, 0.8]])
    a, b = 0.24, -0.31
    rot = np.exp(0.39j)

    def render(points):
        u, v = points.T
        v = v + a * u**2
        y = (u + b * v**3 + 1j * v) * rot
        return torch.tensor(np.column_stack((y.real, y.imag)))

    coeff = np.array([[0.8, -0.4], [0.4, 0.8], [0.05, -0.05]])
    params = torch.tensor([rot.real, rot.imag, a, b, *coeff.ravel()])
    expected = render(np.c_[z, np.ones(len(z))] @ coeff)
    torch.testing.assert_close(op.fitted(render(z), params.expand(len(z), -1)), expected)
    options = torch.stack((params, params * 2)).expand(3, 2, -1)
    actual = op.pick(options, torch.tensor([[0.0, 0.0], [2.0, 1.0], [0.0, 1.0]]))
    assert torch.equal(actual, torch.stack((params, params, 2 * params)))


@pytest.fixture(scope="module")
def smoke():
    return op.fixture(True, torch.device("cpu"))[0]


def test_indexed_and_fits(smoke):
    banks, train, dev = smoke
    assert banks.shape == (12, 2, 4, 35, 4) and train.shape == (256, 25)
    assert torch.equal(dev[:, 0, :, :10], dev[:, 1, :, :10])
    report = op.evaluate(op.Indexed(), smoke)
    assert report["identity"]["shallow"] == [16, 16]
    assert report["identity"]["refused_twin"] == 24
    # In the identity view the affine map should fit every support.
    packed = banks[::2].reshape(-1, 35, 4)
    coeff = packed[:, 32:].flatten(1)[:, :10]
    predicted = op.fitted(packed[:, :32, :2].reshape(-1, 2), coeff.repeat_interleave(32, 0))
    torch.testing.assert_close(predicted, packed[:, :32, 2:].reshape(-1, 2), atol=2e-6, rtol=1e-5)


def test_paired_parameters():
    rows = {}
    shared = None
    for name in op.cells.ARMS:
        torch.manual_seed(op.SMOKE)
        model = op.Model(name)
        rows[name] = op.work(model)
        assert rows[name]["bank_bytes"] == 384 and rows[name]["state_bytes"] == 88
        if shared is not None:
            for k, v in model.state_dict().items():
                if not k.startswith("core."):
                    assert torch.equal(shared[k], v)
        shared = model.state_dict()
    op.matched(rows)


@pytest.mark.parametrize("name", op.cells.ARMS)
def test_gradients_edits_and_correction_control(name, smoke):
    model = op.Model(name)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    trace = op.step(model, opt, smoke, 7, (2, 4, 6, 8))
    assert trace.shape == (6,) and torch.isfinite(trace).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    active = op.evaluate(model, smoke, True)
    if name != "direct":
        model.no_correction = True
        raw = op.evaluate(model, smoke, True)
        assert active["memory"] == raw["memory"]
        assert active["outputs"][0][1] != raw["outputs"][0][1]
        assert active["outputs"][0][0] == raw["outputs"][0][0]
