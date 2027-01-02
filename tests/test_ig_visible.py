import numpy as np
import torch

from slrn import ig_visible as v


@torch.no_grad()
def test_locked_first_four_and_no_feedback():
    data, truth = v.panel(v.cpu.SMOKE, 0)
    records, q, _ = data
    for name, m in v.frozen().items():
        if name == "direct":
            continue
        out = v.rollout(m, data)
        expected = m(
            m.bank(records).expand(len(q), -1, -1), q, torch.zeros(len(q), dtype=torch.long)
        )
        for got, want in zip(out[:3], expected[1:4], strict=True):
            torch.testing.assert_close(got[:, :4], want)
        reset = v.rollout(m, data, "reset")
        for a in reset[:3]:
            torch.testing.assert_close(a, a[:, :1].expand_as(a))
    ref = v.rollout(v.b.Indexed(), data, "full")
    rows, clean = v.score(ref, truth)
    assert rows["4"]["joint"] >= len(q) - 1
    shock = v.rollout(v.b.Indexed(), data, "full", 1)
    torch.testing.assert_close(shock[0][:, :4], ref[0][:, :4])
    assert not torch.equal(shock[0][:, 4], ref[0][:, 4])
    assert v.score(shock, truth, clean)[0]["64"]["eligible"] == int(
        (clean[64] & (truth["depth"] > 4)).sum()
    )


def test_early_stop_and_censoring():
    d = np.array([1, 5, 65, 65])
    truth = {
        "states": np.zeros((4, 65, 2)),
        "actions": np.zeros((4, 64)),
        "depth": d,
        "boundary": np.zeros(4, bool),
    }
    halt = -torch.ones(4, 64)
    halt[0, 0] = halt[1, 4] = halt[3, 9] = 1
    state = torch.zeros(4, 64, 2)
    state[1, 6:] = 1
    out = (state, torch.zeros_like(state), halt, -torch.ones(4))
    scores, _ = v.score(out, truth)
    assert scores["4"]["joint"] == scores["8"]["joint"] == 4
    assert scores["8"]["bin_joint"] == 1
    assert scores["64"]["joint"] == 3 and scores["64"]["false_stop"] == 1
    state[2, 60:] = 1
    assert v.score(out, truth)[0]["64"]["wrong_stable"] == 1
