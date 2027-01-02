import numpy as np
from scipy.optimize import check_grad

from slrn import ig_coordinates as coords
from slrn import ig_scaling as sweep


def test_inverse_and_profile_derivative():
    rng = np.random.default_rng(42)
    pairs = rng.normal(size=(2, 32, 4))
    p = rng.normal(size=12) * 0.17
    x = pairs[:, :, :2]
    np.testing.assert_allclose(coords.chart(coords.chart(x, p), p, True), x, atol=1.0e-12)
    assert (
        check_grad(
            lambda v: coords.objective(v, pairs)[0], lambda v: coords.objective(v, pairs)[1], p
        )
        < 1.0e-5
    )


def test_identification_and_affine_refit():
    z = sweep.xy(sweep.grid(32, 0.0, 1.0, 0.51))
    records = np.stack([np.c_[z, z @ [[-0.4, 0.8], [0.8, 0.4]] + 0.02], np.c_[z, 0.91 * z]])
    for pooled in [False, True]:
        fn, _ = sweep.coordinates(records, pooled, True)
        for i, row in enumerate(records):
            np.testing.assert_allclose(fn(z, i), row[:, 2:], atol=1e-10)


def test_clip_and_runaway_counts():
    z = np.ones((4, 2))
    r = np.stack([np.c_[z, z]] * 2)
    result = sweep.evaluate_fit(lambda x, i: 10 * x, r, r, r, [z] * 65)
    assert result["raw"][-1][3] == 4
    assert result["clipped"][-1][3] == 0
    assert result["clipped"][-1][-1] == 256
    assert result["clipped"][-1][1] == 0
