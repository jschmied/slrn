"""Device gates on handcrafted A-K fixtures only."""

import json

import pytest

from slrn import gain_preflight, single_write
from slrn.single_write_preflight import check_cost, check_device
from slrn.spectral_state import SpectralState

BOTH = ("A0-abs", "D1-relative")


@pytest.mark.parametrize(
    "init,data,candidates",
    [(31, 32, BOTH), (41, 42, BOTH[:1]), (41, 42, BOTH[1:])],
)
def test_device(init, data, candidates):
    result = check_device("cpu", init, data, candidates)
    json.dumps(result, allow_nan=False)
    assert result["v1_parity"] == ["T0", "T1", "A0", "D0", "D1", "M0", "M0-d", "D0-unit"]
    assert tuple(result["candidates"]) == candidates
    for checks in result["candidates"].values():
        assert all(checks.values())
        cost = checks["cost"]
        assert cost["parameters_total"] == cost["training"]["parameters_trainable"] == 2_992_992
        assert cost["cache_bytes_per_sequence"] == 68096
        assert cost["state_bytes_per_block"] == [1024, 1024]
        assert cost["static_buffer_bytes"] == 264
        assert cost["gain_static_bytes"] == 8
        for field in cost:
            with pytest.raises(ValueError, match="cost"):
                check_cost({**cost, field: {} if field == "training" else 0})


def test_gain_device_still_restarts():
    assert gain_preflight.check_device("cpu", 11, 12)["exact_restart"]


@pytest.mark.parametrize("candidates", [(), ("D1",), ("A0-abs", "A0-abs")])
def test_bad_candidates(candidates):
    with pytest.raises(ValueError, match="candidates"):
        check_device("cpu", 31, 32, candidates)


def test_wrong_seed_pair():
    with pytest.raises(ValueError, match="seeds"):
        check_device("cpu", 31, 42, BOTH)


def test_wrong_unit_control(monkeypatch):
    settings = single_write.settings

    def scaled(variant, *, unscaled=False, **seeds):
        return settings(variant, **seeds)

    monkeypatch.setattr(single_write, "settings", scaled)
    with pytest.raises(AssertionError, match="read_gain"):
        check_device("cpu", 31, 32, BOTH)


def test_lag_sensitive_reader_hidden_by_adapter(monkeypatch):
    read = SpectralState.read

    def leak(self, state, q, ell, lag):
        output = read(self, state, q, ell, lag)
        if self.variant == "D1-relative":
            output = output + lag[:, None]
        return output

    monkeypatch.setattr(SpectralState, "read", leak)
    with pytest.raises(ValueError, match="lag-sensitive"):
        check_device("cpu", 41, 42, BOTH[1:])


def test_shared_native_reader_regression(monkeypatch):
    matched = SpectralState._matched

    def accidental_abs(self, state, key, lag):
        return matched(self, state, key.abs() if self.variant == "A0" else key, lag)

    monkeypatch.setattr(SpectralState, "_matched", accidental_abs)
    with pytest.raises(ValueError, match="v1 read mismatch for A0"):
        check_device("cpu", 31, 32, BOTH)


def test_detached_phase_reference(monkeypatch):
    aligned = SpectralState.aligned

    def detached(self, state, lag):
        if self.variant == "D1-relative":
            return aligned(self, state.detach(), lag) + state * 0
        return aligned(self, state, lag)

    monkeypatch.setattr(SpectralState, "aligned", detached)
    with pytest.raises(AssertionError, match="not close"):
        check_device("cpu", 41, 42, BOTH[1:])
