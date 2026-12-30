import torch

from slrn import i015b, m7, m7_spinor


def test_reflection_tables_are_rotations():
    b = m7.Book("gen", 1)
    net = m7_spinor.SpinorTracker("PS6x2", b, 3)
    (t,) = net.continuous(net.raw.double())
    eye = torch.eye(6, dtype=torch.float64)
    assert torch.allclose(t @ t.mT, eye.expand_as(t), atol=1e-10)
    assert torch.allclose(torch.linalg.det(t), torch.ones(t.shape[:2], dtype=torch.float64))


def test_ablation_arms_build_and_smoke(tmp_path):
    for arm in i015b.ARMS:
        out = tmp_path / f"{arm}.json"
        rows = i015b.run(arm, [1], 1, "cpu", smoke=True)
        assert rows[0]["arm"] == arm and 0 <= rows[0]["acc"]["16"] <= 100
