import math

import pytest
import torch

from slrn.m3_bench import householder_seq, householder_wy_chunked, make_householder_inputs
from slrn.m9 import Ring, chunked, kernels, quaternion_exp, serial, window_reference
from slrn.m9_run import compare, probe, protocol, run, sha, skew, verify


@pytest.fixture(autouse=True)
def threads():
    t = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(t)


@pytest.mark.parametrize("f,c,n", [(1, 1, 7), (1, 5, 21), (2, 8, 16), (2, 7, 3)])
@pytest.mark.parametrize("tiled", [False, True])
def test_delta(f, c, n, tiled):
    x = make_householder_inputs(2, 2, n, f, 5, 3, seed=12, device="cpu", dtype=torch.float64)
    x[2][:, :, ::3] = 0
    ref = probe(lambda *z: serial(*z, c), x)
    y = probe(lambda *z: chunked(*z, c, tiled), x)
    assert all(v["ok"] for v in compare(y, ref, "abcdefg").values())
    k, v, b, h, q = x
    torch.testing.assert_close(y[0], householder_seq(*x))
    torch.testing.assert_close(y[1][:, :, -1], householder_seq(k, v, b, h))
    if n % c == 0:
        torch.testing.assert_close(y[0], householder_wy_chunked(k, v, b, h, c, q))
    assert torch.equal(chunked(k, v, b * 0, h, q, c, tiled)[1], h.unsqueeze(2).expand_as(y[1]))


@pytest.mark.parametrize("tiled", [True, False])
def test_aot(tiled):
    x = make_householder_inputs(1, 1, 9, 2, 4, 4, seed=71, device="cpu")
    ops = kernels(True, backend="aot_eager")
    a = probe(lambda *z: chunked(*z, 4, tiled, ops), x)
    b = probe(lambda *z: serial(*z, 4), x)
    assert all(v["ok"] for v in compare(a, b, "abcdefg").values())


@pytest.mark.parametrize("angle", [0.0, 1e-12, 0.3, math.pi, 2 * math.pi])
def test_exp_limits(angle):
    x = torch.eye(6, dtype=torch.float64) * angle
    x = torch.cat([x, x[:3] + x[3:], x[:3] - x[3:]])
    z = compare(probe(quaternion_exp, (x,)), probe(skew, (x,)), ("op", "grad"))
    assert z["op"]["ok"] and z["grad"]["ok"]


@pytest.mark.parametrize("w", [1, 3, 32])
def test_ring(w):
    k, v, b, h, q = make_householder_inputs(
        2, 2, 17, 1, 5, 3, seed=12, device="cpu", dtype=torch.float64
    )
    expected = householder_seq(k, v, b, h)
    k, v, b = k.squeeze(3), v.squeeze(3), b.squeeze(3)
    r = Ring(h, w)
    assert r.resident == 2 * 2 * (5 * 3 + w * 8) * 8
    for _ in range(2):
        r.reset(h)
        y = r.prefill(k, v, b, q)
        torch.testing.assert_close(y, window_reference(k, v, b, h, q, w))
        torch.testing.assert_close(r.h, expected)
        assert r.size == min(w, 17)
    with pytest.raises(ValueError):
        Ring(h, 0)


def test_seals(tmp_path):
    p = tmp_path / "smoke"
    run(p, protocol("smoke", "cpu"))
    h = sha(p / "report.json")
    assert verify(p, h) == "smoke"
    (p / "rotation-32.json").write_text("{}")
    with pytest.raises(ValueError):
        verify(p, h)
