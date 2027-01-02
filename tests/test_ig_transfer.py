import numpy as np
import pytest

from slrn import ig_transfer as s


@pytest.mark.parametrize("strength", [-0.79, 0.36])
def test_radial_inverse(strength):
    x = np.array([[0.0, 0.0], [1.0, -2.0], [-0.3, 0.7]])
    y = s.twist(x, strength)
    np.testing.assert_allclose(s.twist(y, strength, True), x, atol=1.0e-11)
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1))


def test_sensor_pairing_and_privileged_arms():
    seen = set()
    for i in range(8):
        original, alternate, info = s.paired(s.f.cpu.SMOKE, i)
        j = original[4]
        seen.add(j)
        assert info["common"] <= min(info[v]["changed"] for v in ("original", "twisted"))
        assert info["twisted"]["local_condition"][-1] > 1.0
        assert alternate[4] == j
        np.testing.assert_array_equal(original[8], alternate[8])
        for k in (9, 10):
            latent = original[0]
            x = s.t.view(latent, True).inverse(original[k].reshape(-1, 2))
            y = s.twist(alternate[k].reshape(-1, 2), alternate[0], True)
            np.testing.assert_allclose(x, y, atol=1.0e-10)
        for n in (32, 64, 128):
            chart, slots, _, size, _ = s.control(alternate[1][:, :n], "inverse", alternate[0])
            assert size == 8
            np.testing.assert_allclose(
                chart(alternate[9][0]), s.f.scale.xy(s.f.scale.grid(32, 0, 1, 0.75)), atol=1.0e-11
            )
            for k, row in enumerate(alternate[6]):
                assert np.max(np.linalg.norm(slots[k][0](row[:, :2]) - row[:, 2:], axis=1)) < 0.02
        first, _, _, _, _ = s.control(alternate[1][:, :32], "family", None)
        assert np.isfinite(first(alternate[9][0])).all()
    assert seen == {0, 1}


def test_blind_fit_has_no_sensor_access():
    original, alternate, _ = s.paired(s.f.cpu.SMOKE, 0)
    for data in (original, alternate):
        # The evaluator passes only public support to the blind estimator.
        redacted = (None, *data[1:])
        assert (
            s.f.evaluate(redacted, 32, "degree6")["prefix"]
            == s.f.evaluate(data, 32, "degree6")["prefix"]
        )
    with pytest.raises(ValueError):
        s.control(alternate[1][:, :32], "cubic", alternate[0])
