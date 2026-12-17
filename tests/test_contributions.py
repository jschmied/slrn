import json
from dataclasses import replace

import pytest
import torch

from data.synthetic import generate_at
from eval.contributions import decompose
from slrn.model import ToyModel, configurations


@pytest.mark.parametrize("variant,p", list(configurations("A-T"))[2:])
@pytest.mark.parametrize("n", [2, 4])
def test_actual_query_decomposition(variant, p, n):
    torch.manual_seed(11)
    model = ToyModel(variant, "A-T", p).eval()
    x = generate_at(n, seed=11, split="holdout")
    logits, reports = decompose(model, x)
    json.dumps(reports, allow_nan=False)
    assert len(reports) == 2
    assert logits.shape == (256,)
    for r in reports:
        assert r["lags"][0] == x.queries[0].lag
        assert len(r["write_norms"]) == n
        for stage in ("before", "after"):
            assert len(r[stage]["candidate_ratios"]) == min(n, 3) - 1
            assert (r[stage]["random_ratio"] == 0) == (n == 2)
        if variant.endswith("-L"):
            assert r["rms_weight"] == pytest.approx(1, abs=1e-6)
            assert sum(r["gate"]) == pytest.approx(1, abs=1e-6)


def test_missing_distractor_is_not_silently_excluded():
    model = ToyModel("D1-L", "A-T").eval()
    sample = generate_at(4, seed=11)
    with pytest.raises(ValueError, match="partition"):
        decompose(model, replace(sample, random_lags=()))
