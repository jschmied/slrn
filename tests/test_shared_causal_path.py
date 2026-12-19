"""Synthetic far first queries exercise both matrix layouts and all masks."""

import copy

import pytest
import torch

from data.manifests import Case
from data.synthetic import _events
from eval import shared_causal_path as path
from eval.shared_signal import _batch
from slrn.shared_model import SharedModel


def fixture(arm, n):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(29)
        model = SharedModel(arm).eval()
    cases = []
    for i, b in enumerate((0, 255)):
        w = (n - 1) * i
        writes = {k: (k + 1, b ^ 85) for k in range(n)}
        writes[w] = (w + 1, b)
        s = _events(170, writes, {w + 128: w}, "far")
        cases.append(Case(str(i), s, source="A-K", phase="validation"))
    with torch.inference_mode():
        refs = list(_batch(model, cases, "cpu", lambda: None))
    return model, cases, refs


@pytest.mark.parametrize("arm", ["S32", "M0"])
@pytest.mark.parametrize("n", [1, 4, 16])
def test_masks_and_independent_substitution(arm, n):
    model, cases, refs = fixture(arm, n)
    before = [c.sample.value.clone() for c in cases]
    rows = path.batch(model, cases, refs)
    for r, case, ref, original in zip(rows, cases, refs, before, strict=True):
        assert torch.equal(original, case.sample.value)
        assert r["replacement"] == r["target"] ^ 85
        assert r["direct"]["rank"] == ref["read_only"]["rank"]
        assert tuple(r["paths"]) == path.MASKS
        assert r["paths"]["11"]["old"]["prediction"] == ref["full"]["prediction"]
        z = r["paths"]["00"]
        assert z["old"]["old_minus_new"] == z["new"]["old_minus_new"]
        assert z["old"]["prediction"] == z["new"]["prediction"]
        assert r["paths"]["11"]["old"]["old_minus_new"] != r["paths"]["11"]["new"]["old_minus_new"]
        if arm == "S32":
            assert r["paths"]["10"] != r["paths"]["01"]


@pytest.mark.parametrize("change", ["target", "vector", "rank", "lag", "duplicate"])
def test_corrupt_inputs(change):
    model, cases, refs = fixture("S32", 4)
    bad = copy.deepcopy(refs)
    if change == "target":
        bad[0]["target"] += 1
    elif change == "vector":
        bad[0]["interference"][0]["projected"]["other"][0] += 1
    elif change == "rank":
        bad[0]["read_only"]["rank"] += 1
    elif change == "lag":
        cases[0].sample.lag[0] = 1
    else:
        cases[0].sample.key[1] = cases[0].sample.key[0]
    with pytest.raises(ValueError):
        path.batch(model, cases, bad)
