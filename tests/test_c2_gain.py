"""Only synthetic CPU parity and disposable restart fixtures."""

import pytest
import torch
from test_cg_k_preflight import cpu as cpu_fixture  # noqa: F401

from slrn import c2_gain as gain
from slrn import c2_preflight, c2_run
from slrn.cg_k import CGModel
from slrn.model import QUERY
from slrn.train import digest


@pytest.mark.usefixtures("cpu_fixture")
def test_disposable(tmp_path):
    record = gain.load_record()
    r = c2_preflight.preflight(tmp_path, lambda: None, record)
    assert r["passed"], r.get("error")
    assert set(r["arms"]) == {"C2-0", "Delta"}
    assert r["reserved_positions"] == 40960 and r["max_total_positions"] == 8044544
    assert c2_run._probe(r)
    delta = r["arms"]["Delta"]
    ratios = delta["initial_read_local_rms"]
    assert ratios["Delta"][0] == pytest.approx(ratios["M0"][0] / 2)
    assert delta["eval_forward"]["state_bytes_per_block"] == [1024, 1024]
    assert delta["training"]["key_channels"] == 0
    arm = r["arms"]["C2-0"]
    assert arm["training"]["exact_resume"] and arm["training"]["key_channels"] > 0
    assert arm["parity"]["gradients"] and arm["parity"]["cache"]
    assert arm["eval_forward"]["matched_queries"] == 16


def test_calibration_record():
    record = gain.load_record()
    assert digest(record) == "f553e1d9d648f4ad78966ec3a538e65a4feef1834b87bc8eec342fa066bc3637"
    assert record["fp32_bits"] == ["42acfdb1", "42a4cb9b"]
    assert record["m0"] == gain.gain.load_record()["m0"]
    for i, ratio in enumerate(record["m0"]):
        assert record["c2_replay"][i] == pytest.approx(ratio, rel=2e-5, abs=1e-8)
        assert gain.pilot.fp32_bits(ratio / record["c2_sequential"][i]) == record["fp32_bits"][i]
    with pytest.raises(ValueError, match="bits"):
        gain.GainModel("C2-0", calibration=dict(record, gains=[1.0, 1.0]))


def test_one_gain_per_query_and_unit_parity():
    from data.synthetic import _events

    record = gain.load_record()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        model = gain.GainModel("C2-0", calibration=record)
        torch.default_generator.manual_seed(21)
        base = CGModel("C2-0")
    assert model.read_gain_record_sha256 == digest(record)
    sample = _events(144, {0: (1, 71), 3: (2, 1)}, {130: 0, 135: 3}, "fixture")
    fields = {k: v[None] for k, v in sample.public().items()}
    reference, actual = [], []
    logits = base(**fields, traces=reference)[0]
    model(**fields, traces=actual)
    for i, (before, after) in enumerate(zip(reference, actual, strict=True)):
        assert torch.equal(before.states, after.states)
        assert torch.equal(before.reads * record["gains"][i], after.reads)
        assert not after.reads[fields["kind"] != QUERY].count_nonzero()
        assert not model.blocks[i].read_gain.requires_grad
    assert torch.equal(model(**fields, memory_off=True)[0], base(**fields, memory_off=True)[0])
    model.set_read_gains((1.0, 1.0), "0" * 64)
    assert torch.equal(model(**fields)[0], logits)
    base.blocks[0].read_gain = 256.0
    with pytest.raises(ValueError, match="evaluation"):
        base(**fields)
