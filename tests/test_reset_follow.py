import numpy as np
import pytest

from slrn import reset_local as local
from slrn import reset_metric as metric
from slrn import reset_replay as rr


def test_polynomial_decomposition():
    z = np.array([[0.3, 0.6], [-0.2, 0.9]])
    d = np.array([[0.1, 0.01], [-0.05, 0.08]])

    def f(t):
        x, y = t.T
        return np.column_stack((x**5 + x * y**3, x**2 + y**4))

    target = f(z) + 0.0001
    base, jac, rem = local.components(f, z, d, target, 2.0)
    x, y = z.T
    dx, dy = d.T
    expected = np.column_stack(
        ((5 * x**4 + y**3) * dx + 3 * x * y**2 * dy, 2 * x * dx + 4 * y**3 * dy)
    )
    np.testing.assert_allclose(2 * jac, expected, atol=1.0e-12)
    np.testing.assert_allclose(2 * (base + jac + rem), f(z + d) - target, atol=1.0e-12)
    assert np.max(abs(rem)) > 0.001


def test_cancellation_and_miss_accounting():
    z = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    predicted = np.array([[0.04, 0.0], [0.001, 0.0], [0.01, 0.0]])
    truth = np.array([[0.0, 0.0], [0.0, 0.0], [0.01, 0.0]])
    r = local.inspect(lambda x: x, z, predicted, truth, 1.0, 1.0)
    assert r["rescued"] == r["new_misses"] == 1
    assert r["linear_already_misses"] == 1 and r["remainder_crossings"] == 0
    assert r["gram"][0][1] < 0
    assert np.sum(r["gram"]) == pytest.approx((0.04**2 + 0.001**2) / 3)


def test_quadratic_metric_without_frame():
    a = np.array([[1.0, -2.0], [0.8, 1.3]])
    x = np.array([[1.0, 0.0], [0.3, 0.5], [-0.1, 0.8], [0.9, 0.4], [0.3, 0.2]])
    y = x @ np.array([[0.0, 1.0], [-1.0, 0.0]])
    m, stats = metric.fit(x @ a, y @ a)
    inv = np.linalg.inv(a)
    truth = inv @ inv.T
    np.testing.assert_allclose(m, truth * 2 / np.trace(truth))
    assert stats["max_residual"] < 1.0e-12
    assert not np.allclose(metric.length(x @ a, np.eye(2)), metric.length(y @ a, np.eye(2)))


def test_refuse_degenerate_or_indefinite():
    x = np.array([[1.0, 0.0], [1.0, 2.0], [1.0, -2.0], [0.0, 1.0]])
    with pytest.raises(metric.Unidentified):
        metric.fit(x, x)
    with pytest.raises(metric.Unidentified):
        metric.fit(x, np.roll(x, 1, axis=0))
    with pytest.raises(metric.Unidentified):
        metric.fit(x, x * np.array([1.0, -1.0]))
    # A hyperbolic rotation preserves a unique indefinite form.
    boost = np.array([[1.25, 0.75], [0.75, 1.25]])
    with pytest.raises(metric.Unidentified):
        metric.fit(x, x @ boost)


def test_model_requires_only_observations_and_one_scalar():
    # No renderer, inverse frame, hidden states or action sequences in prepare.
    t = np.linspace(0.1, 2.4, 32)
    x = np.column_stack([np.cos(t), np.sin(t)]) * (1 + t[:, None])
    y = x @ np.array([[0.0, 1.0], [-1.0, 0.0]])
    obs = np.stack([x, y], axis=1) @ np.array([[1.0, 0.2], [0.4, 2.0]])
    api = (lambda o: o.copy(), lambda z: z.copy(), lambda z, u: z * 1.1)
    frozen, stats = metric.prepare(obs, api, api[1])
    enc, dec, step = frozen["native"]["estimated"]
    assert set(stats["controls"]["refused"]) == {"shifted", "identity"}
    plain = obs[:, 0].copy()
    h = enc(plain)
    assert h.shape == (len(x), 3)
    obs[:] = np.nan
    pred = step(h, None)
    np.testing.assert_array_equal(pred[:, :2], 1.1 * plain)
    np.testing.assert_array_equal(pred[:, 2], h[:, 2])
    np.testing.assert_allclose(dec(pred), plain)


def test_hidden_replay_equivalent_to_known_projection():
    from slrn import reset_radius

    view, p, m, _, _ = rr.replay("hiddenD", rr.cpu.SMOKE, None)
    api = rr.opt.api(m["hybrid"])
    models, _ = metric.prepare(p["train"][2], api, api[1])
    expected = reset_radius.radial_api(view, api)
    blind = models["native"]["estimated"]
    _, a, o = p["d64"]
    for fn in (expected, blind):
        z = rr.trajectory(fn[0], fn[2], o, a)
        if fn is expected:
            target = fn[1](z[:, -1])
        else:
            np.testing.assert_allclose(fn[1](z[:, -1]), target, atol=1.0e-12)


@pytest.mark.parametrize("key", ["squareD", "squareC"])
def test_restart_matches_rollout(key):
    from slrn import reset_decode

    view, p, m, unit, c = rr.replay(key, rr.cpu.SMOKE, None)
    api = rr.opt.api(m["hybrid"])
    read, _ = rr.reader(api[0], rr.ladder.train_arrays(p)[0])
    args = view, p, unit, api, read, c["native"]["hybrid"]
    original = reset_decode.analyze(*args)
    result = local.analyze(*args)
    for k, row in original["paired"].items():
        new = result["comparisons"][k]["learned"]
        assert row["restart"]["poly5"] == new["restart"]
        assert row["reencoded"]["poly5"] == new["fresh"]
