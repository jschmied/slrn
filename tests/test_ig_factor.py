import numpy as np
import pytest

from slrn import ig_factor as f


@pytest.mark.parametrize("kind", ["neural", "cubic", "joint", "geometric"])
def test_profile_derivative_and_inverse(kind):
    rng = np.random.default_rng(42)
    rows = rng.normal(size=(2, 32, 4))
    p = 0.15 * rng.normal(size={"neural": 30, "joint": 24}.get(kind, 12))
    d = rng.normal(size=len(p))

    def fun(z):
        return f.fit.objective(z, rows, kind)

    eps = 1.0e-6
    numerical = (fun(p + d * eps)[0] - fun(p - d * eps)[0]) / (2 * eps)
    np.testing.assert_allclose(numerical, fun(p)[1] @ d, atol=2e-7, rtol=1e-6)
    x = rows.reshape(-1, 2)
    chart = p[:12] if kind == "joint" else p
    y = f.fit.transform(x, chart, kind == "neural")
    np.testing.assert_allclose(f.fit.transform(y, chart, kind == "neural", True), x, atol=1.0e-10)


def test_positive_control_and_disjoint_refit():
    data = f.fixture(f.cpu.SMOKE, 0)
    assert not np.array_equal(data[1], data[2])
    for n in (32, 64, 128):
        r = f.evaluate(data, n, "inverse")
        for key in ("inside", "outside", "refit", "edit", "untouched"):
            assert r[key]["within"] == r[key]["n"] > 0
        for key in ("prefix", "independent_prefix", "edit_prefix"):
            assert r[key] == [32] * 6
        assert r["bytes"] == 120


def test_classical_compatibility_and_prefix_failure():
    rows = f.fixture(f.cpu.SMOKE, 0)[1]
    for d in (6, 10):
        expected, _ = f.scale.poly(rows, d)
        _, slots, *_ = f.fit.acquire(rows, "degree" + str(d))
        for i, (fn, _) in enumerate(slots):
            np.testing.assert_allclose(fn(rows[i, :, :2]), expected(rows[i, :, :2], i))
    states = np.zeros((65, 2, 2))
    states[2, 0] = 1
    assert f.trajectory([(lambda x: x, 0)], np.zeros(64, int), states) == [2, 1, 1, 1, 1, 1]
