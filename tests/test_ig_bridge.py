import pytest
import torch

from slrn import ig_bridge as d


def test_operator():
    for bank in (0, 1):
        assert d.operator(bank).argmax().item() == bank
    with pytest.raises(ValueError):
        d.operator(2)


def test_causal_cache_and_pairs():
    pytest.importorskip("transformers")
    with torch.random.fork_rng(devices=[]):
        r = d.preflight()
    assert r["model"] == "tiny-random" and r["site"] == 1
    rows = {(x["arm"], x["bank"], x["flip"]): x for x in r["rows"]}
    assert len(rows) == 28
    for b in (0, 1):
        for f in (0, 1):
            row = rows["latent", b, f]
            assert row["answer"] == b ^ f
            for other in (rows["swap", 1 - b, f], rows["adapter", b, f]):
                assert other["choice"] == row["choice"] and other["answer"] == row["answer"]
