"""Small CPU probes with hand-built events and no trained weights."""

import math

import pytest
import torch

from eval import single_write_probe as probe
from slrn.model import ToyModel


@pytest.mark.parametrize("arm", probe.ARMS)
def test_single_write_grid(arm, monkeypatch):
    monkeypatch.setattr(probe, "KEYS", (1, 542))
    monkeypatch.setattr(probe, "VALUES", (3, 34, 65))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        model = ToyModel(arm, "A-K", "P1").eval()
        rows = probe.measure(model, ages=(128, 192))

    modes = {
        "D0": ("native",),
        "A0": ("native", "sign", "remove_bias", "remove_bias_sign"),
        "D1": ("native", "fixed_192", "oracle_age"),
    }[arm]
    assert len(rows) == 2 * len(modes) * 3
    metrics = ("match_value_cos", "read_embedding_cos", "read_local_rms", "cross_key_cos")
    for row in rows:
        assert row["arm"] == arm
        assert row["n"] == (12 if row["age"] == "all" else 6)
        assert all(math.isfinite(row[name]) for name in metrics)
    for block in (1, 2):
        data = {(r["mode"], r["age"]): r for r in rows if r["block"] == block}
        for mode in modes:
            for name in ("match_value_cos", "read_embedding_cos", "cross_key_cos"):
                mean = (data[mode, 128][name] + data[mode, 192][name]) / 2
                assert data[mode, "all"][name] == pytest.approx(mean)
        if arm == "D1":
            for name in metrics:
                assert data["fixed_192", 192][name] == data["oracle_age", 192][name]
            assert (
                data["fixed_192", 128]["match_value_cos"]
                != data["oracle_age", 128]["match_value_cos"]
            )
        if arm == "A0":
            # Removing the key-only term and compensating the sign leaves d |a| b / 32.
            assert data["remove_bias_sign", "all"]["match_value_cos"] > 0
            assert data["remove_bias", "all"]["cross_key_cos"] == pytest.approx(
                data["native", "all"]["cross_key_cos"], abs=1e-5
            )


def test_bad_digest_rejected_before_loading(tmp_path, monkeypatch):
    path = tmp_path / "wrong.pt"
    path.write_bytes(b"not a checkpoint")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("unverified load"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        probe.load_model("D0", path, "0" * 64)
