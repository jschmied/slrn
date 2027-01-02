import numpy as np
import pytest

from slrn import reset_joint as j


def test_controls_and_blind_inputs():
    assert j.fold_control()["permanent_under_sign_flips"] == [0, 1]
    view, p, meta = j.fixture(j.cpu.SMOKE, 0, True)
    assert meta["hashes"] == j.fixture(j.cpu.SMOKE, 0, True)[2]["hashes"]
    assert j.oracle(view, p)["score"]["pass"]
    v, u = j.training(p)
    assert v.shape == (12, 5, 2) and u.shape == (12, 4, 3)
    assert not np.shares_memory(v, p["train"][2])
    np.testing.assert_allclose(view.inverse(v[:, 0]), p["train"][0][:, 0], atol=1e-13)
    with pytest.raises(ValueError, match="inverse"):
        j.oracle(j.Chart([0, 0, 0]), p)


def test_density_and_common_operator():
    _, p, _ = j.fixture(j.cpu.SMOKE, 1, True)
    v, u = j.training(p)
    args = np.array([0.1, 0.2, 0.3])
    np.testing.assert_array_equal(
        j.residual(args, v, u, "separate"), j.residual(args, v, u[:, ::-1], "separate")
    )
    assert not np.array_equal(
        j.residual(args, v, u, "joint"), j.residual(args, v, u[:, ::-1], "joint")
    )
    with pytest.raises(ValueError, match="action design"):
        j.operator(v, np.zeros_like(u))
    for k in ("joint", "separate", "structured"):
        (enc, dec, step), info = j.fit_chart(v, u, k)
        z = enc(j.ladder.flat(v)).reshape(v.shape)
        np.testing.assert_allclose(dec(z[:, 0]), v[:, 0], atol=1e-13)
        for i in range(3):
            use = u[:, :, i] == 1
            coef = np.linalg.lstsq(z[:, :-1][use], z[:, 1:][use], rcond=None)[0]
            np.testing.assert_allclose(
                coef, np.array(info["operator"])[2 * i : 2 * i + 2], atol=1e-10
            )
            np.testing.assert_allclose(
                step(z[:, 0], np.eye(3)[[i] * len(v)]), z[:, 0] @ coef, atol=1e-10
            )


def test_paired_decision():
    def row(joint, other):
        return {
            "arms": {
                a: {"score": {"pass": joint if a == "joint" else other}}
                for a in (*j.BASELINES, "joint")
            }
        }

    tie = [row(True, True)] * 15
    with pytest.raises(ValueError, match="incomplete"):
        j.decision(tie)
    assert not j.decision(tie + [row(False, False)])["advance"]
    assert j.decision(tie + [row(True, False)])["gain_pp"] == 6.25
    assert j.decision(tie + [row(True, False)])["advance"]


def test_smoke():
    report = {"mode": "smoke", "seed": j.cpu.SMOKE}
    assert j.work(report, lambda: None)
    assert len(report["worlds"]) == 2 and "decision" not in report
    for w in report["worlds"]:
        assert w["oracle"]["score"]["pass"]
        assert set(w["arms"]) == set(j.BASELINES) | {"joint"}
        assert all("last_restart" in m["score"]["panels"]["d64"] for m in w["arms"].values())
