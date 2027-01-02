import numpy as np
import pytest
import torch

from slrn import ig_curriculum as c


def test_order_interaction_and_no_reference_input():
    q = torch.zeros(4, 10)
    q[:, 2] = 1
    q[:, 4] = 0.2
    q[:2, 9] = 1
    q[2:, 8] = 1
    decoded = torch.tensor([[-0.1, 0], [0.5, 0]] * 2)
    torch.testing.assert_close(c.oriented_margin(decoded, q), torch.tensor([-0.3, 0.3, 0.3, -0.3]))
    q[:, :2] = 100
    torch.testing.assert_close(c.oriented_margin(decoded, q), torch.tensor([-0.3, 0.3, 0.3, -0.3]))


@pytest.mark.parametrize("cap", [1, 2, 4])
def test_prefix_masks_include_first_hit_and_censor(cap):
    examples = torch.zeros(5, 23)
    examples[:, 22] = torch.arange(1, 6)
    result = [
        torch.ones(5, *shape, requires_grad=True) for shape in [(2,), (4, 2), (4, 2), (4,), ()]
    ]
    parts = c.losses(result, examples, torch.zeros(5), cap)
    torch.testing.assert_close(parts[:2], torch.ones(2))
    torch.testing.assert_close(parts[2], torch.tensor(np.log(2), dtype=torch.float32))
    c.objective(parts).backward()
    active = (torch.arange(4)[None, :] < examples[:, 22, None]) & (torch.arange(4) < cap)
    for pred in result[1:4]:
        assert torch.equal(pred.grad.reshape(5, 4, -1).abs().sum(2) > 0, active)
    assert (result[3].grad[0, 0] < 0) and (result[3].grad[-1, 0] > 0)


def test_matching_and_smoke_stages(tmp_path):
    import signal
    import time

    rows = {name: c.inventory(c.Model(name)) for name in c.cells.ARMS}
    c.matched(rows)
    assert rows == {name: c.inventory(c.cells.Model(name)) for name in c.cells.ARMS}
    report = {"seed": c.SMOKE}
    state = signal.signal(signal.SIGALRM, c.expired)
    try:
        c.screen(report, tmp_path / "smoke.json", torch.device("cpu"), True, time.monotonic())
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, state)
    assert "decision" not in report and len(report["arms"]) == 7
    for arm in report["arms"].values():
        assert np.shape(arm["loss_trace"]) == (8, 6)
        assert [x["step"] for x in arm["checkpoints"]] == [2, 4, 6, 8]
        assert arm["selected"] == max(arm["checkpoints"][2:], key=lambda x: x["hits"])["step"]
        for v in c.VIEWS:
            diag = arm["checkpoints"][0]["first"][v]
            assert diag["both1"] <= min(diag["state1"], diag["route1"]) <= diag["n"] == 16
