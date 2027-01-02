import numpy as np
import pytest

from slrn import reset_cycle as cycle
from slrn import reset_replay as rr
from slrn import reset_square_metric as metric


@pytest.mark.parametrize(("key", "dimension"), [("squareD", 2), ("squareC", 1)])
def test_graded_fit_on_synthetic_training_pairs(key, dimension):
    view, panels = rr.ladder.prepared(key, rr.cpu.SMOKE, False)
    obs = panels["train"][2].copy()
    stats, forms = metric.identify(obs)
    assert stats["independent_half"] and set(stats["refused"]) == {"identity", "shifted"}
    assert stats["observable_dimension"] == dimension and not stats["unique"]
    assert stats["zero_forms"] == 5
    factor = forms["restricted"]
    assert factor.shape == (8, 2)
    # Ground truth and renderer are available only to this external check.
    scale = np.sqrt(np.mean(np.sum(panels["train"][0][:, 0] ** 2, axis=1)))
    obs[:] = np.nan
    states, _, other = panels["d64"]
    expected = np.linalg.norm(states[:, -1], axis=1)
    np.testing.assert_allclose(
        metric.length(other[:, -1], factor) * scale, expected, rtol=0, atol=1e-6
    )
    inverse = np.linalg.inv(view.q).T
    # True unwarping of off-manifold predictions is nonlinear. The restricted
    # form instead applies a linear lift to decoded observations.
    lift = inverse[:, :2].copy()
    lift[:, 1] -= view.alpha * inverse[:, 2]
    np.testing.assert_allclose(scale**2 * factor @ factor.T, lift @ lift.T, rtol=0, atol=1e-4)


@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
def test_relation_gap_preserves_small_independent_direction(scale):
    # The 44-column design has nine zeros and a weak independent direction.
    spectrum = np.r_[np.ones(34), 2e-9, np.zeros(9)]
    design = scale * np.diag(spectrum)
    null = metric.kernel(design, 9, "relations")
    np.testing.assert_allclose(null.T @ null, np.diag(spectrum == 0), atol=1e-13)
    # A resolved tenth zero or a ninth direction without the required gap must fail.
    for keep, drop in [(1e-12, 0.0), (2e-9, 4e-15)]:
        design[34, 34], design[35, 35] = scale * keep, scale * drop
        with pytest.raises(metric.Unidentified, match="retained=.*discarded="):
            metric.kernel(design, 9, "relations")


def test_refuse_missing_support_and_unidentifiable_pairs():
    _, p = rr.ladder.prepared("squareC", rr.cpu.SMOKE, True)
    x, _, y, _ = rr.ladder.train_arrays(p)
    for a, b in [
        (x, x),
        (x, np.roll(y, 1, axis=0)),
        (x[:4], y[:4]),
        (x[:, :2], y[:, :2]),
        (0 * x, 0 * y),
    ]:
        with pytest.raises(metric.Unidentified):
            metric.fit(a, b)
    with pytest.raises(metric.Unidentified):
        metric.fit(x, y + 0.001 * np.eye(len(y), 8))
    with pytest.raises(ValueError):
        metric.project(x, np.ones(len(x)), np.zeros((8, 2)))


def test_one_scalar_starts_at_decoded_observation():
    x = np.array([[1.0, 2.0], [3.0, 1.0]])
    f = np.diag([2.0, 0.5])
    init, out, advance = metric.anchored(lambda x: x, lambda z: z * 2, lambda z, a: z + a, f)
    h = init(x)
    f[:] = np.nan
    np.testing.assert_array_equal(
        h[:, -1], np.linalg.norm(2 * x @ [[2.0, 0.0], [0.0, 0.5]], axis=1)
    )
    u = advance(h, x)
    np.testing.assert_array_equal(u[:, :2], x * 2)
    np.testing.assert_array_equal(u[:, 2], h[:, 2])
    np.testing.assert_allclose(out(u), x * 2)


def test_ray_bound_does_not_allow_sign_flip_or_rotation():
    pred = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    y = np.array([[5.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    b = metric.bound(pred, y, 1.0, 0.005)
    assert b["within"] == 1 and b["worst"] == 1


def test_cycle_feedback_and_guard():
    step = cycle.feedback(lambda y: y + 1, lambda z: 2 * z, lambda z, a: z + a)
    z = np.array([[1.0, 2.0], [1.0e11, 0.0]])
    h = step(z, 1.0)
    np.testing.assert_array_equal(h[0], [5.0, 7.0])
    assert np.isnan(h[1]).all()
    np.testing.assert_array_equal(step(h[:1], 1.0), [[13.0, 17.0]])


@pytest.mark.parametrize("key", ["squareD", "squareC"])
def test_cycle_and_scale_parity(key):
    view, p, m, unit, c = rr.replay(key, rr.cpu.SMOKE, None)
    api = rr.opt.api(m["hybrid"])
    read, _ = rr.reader(api[0], rr.ladder.train_arrays(p)[0])
    args = view, p, unit, api, read, c["native"]["hybrid"]
    a = cycle.analyze(*args)
    b = metric.analyze(*args)["variants"]["poly5"]
    assert a["scores"]["plain"] == b["scores"]["plain"]
    for k, row in b["comparisons"].items():
        assert a["comparisons"][k]["plain"] == row["restart"]["plain"]
        assert row["endpoint"]["plain"] == b["scores"]["plain"]["panels"][k]["endpoint"]
        if k in ("d1", "outside1"):
            assert row["restart"] == row["endpoint"]
