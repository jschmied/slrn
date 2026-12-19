"""Hand-built CPU histories only. Compare against isolated sequential impulses."""

import json
from dataclasses import replace

import pytest
import torch

from data.at_h2t_fixtures import edit
from data.synthetic import TIME, _events
from eval.at_h2t_read import measure_reads
from slrn.at_h2t import SEED, H2TModel
from slrn.matrix_state import rmsnorm_fixed


def _model(family, permutation="P1"):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        return H2TModel(family, permutation).eval()


def _batch(candidates, remaining, size):
    samples = []
    for i in range(size):
        t = 235 + i
        ages = (*candidates, *remaining)
        # Repeated values on the target and a competitor are intentional.
        writes = {t - age: (TIME, i if j < 2 else j * 13 + i) for j, age in enumerate(ages)}
        target = candidates[1] if len(candidates) > 1 else candidates[0]
        samples.append(_events(248, writes, {t: t - target}, "toy", candidates, remaining))
    return samples


@torch.no_grad()
def _traces(model, samples, edited=False):
    fields = {k: torch.stack([x.public()[k] for x in samples]) for k in samples[0].public()}
    if edited:
        fields = edit(fields, *((i, s.queries[0].write_position) for i, s in enumerate(samples)))
    traces = []
    model(**fields, traces=traces)
    return traces


def _rms(x):
    return float(x.double().square().mean().sqrt())


@torch.no_grad()
def _reference(memory, tr, i, sample):
    (q,) = sample.queries
    t = q.position
    lags = [q.lag, *(d for d in sample.candidate_lags if d != q.lag), *sample.random_lags]
    writes = tr.writes[i, [t - d for d in lags]]
    # Step each isolated write through the native scan transition up to the query.
    states = memory.initial(len(lags))
    for age in range(max(lags), 0, -1):
        if age in lags:
            j = lags.index(age)
            states[j] = writes[j]
        states = memory.advance(states)
    f = tr.features
    query, ell, lag = (x[i, t : t + 1] for x in (f.queries, f.ell, f.lag))
    expected = {
        "target_write_rms": _rms(writes[0]),
        "local_rms": _rms(tr.local[i, t]),
    }
    if memory.variant != "M0":
        norm = rmsnorm_fixed(query)
        key = memory._key_factor(norm)
        p = memory.W_gate(torch.cat((norm, ell), -1)).softmax(-1)
        expected["gate_entropy"] = torch.distributions.Categorical(probs=p).entropy().item()
    n = len(sample.candidate_lags)
    for prefix, state in (
        ("", tr.states[i, t]),
        ("target_", states[0]),
        ("competing_", states[1:n].sum(0)),
        ("remaining_", states[n:].sum(0)),
    ):
        expected[prefix + "state_rms"] = _rms(state)
        post = memory.unprojected(state[None], query, ell, lag)
        pre = post if memory.variant == "M0" else memory._matched(state[None], key, lag)
        projected = memory.read(state[None], query, ell, lag) if prefix else tr.reads[i, t]
        for stage, x in (("pre_gate", pre), ("post_gate", post), ("projected", projected)):
            expected[prefix + stage + "_rms"] = _rms(x)
            expected[prefix + stage + "_over_local"] = _rms(x) / expected["local_rms"]
    return expected


@pytest.mark.parametrize(
    "family,permutation", [("D0-L", "P1"), ("D1-L", "P1"), ("D1-L", "P2"), ("M0", "P1")]
)
def test_edited_values_against_sequential_impulses(family, permutation, monkeypatch):
    model = _model(family, permutation)
    samples = _batch((192, 224, 128), (1,), 8)
    traces = _traces(model, samples, edited=True)
    monkeypatch.setattr(model, "forward", lambda **kw: pytest.fail("unexpected new forward"))
    reports = measure_reads(model, samples, traces)
    assert json.loads(json.dumps(reports, allow_nan=False)) == reports
    assert len(reports) == 8
    for i, row in enumerate(reports):
        assert len(row) == 2
        for report, block, tr in zip(row, model.blocks, traces, strict=True):
            reference = _reference(block.memory, tr, i, samples[i])
            if family == "M0":
                assert report.pop("gate_entropy") is None
            assert report == pytest.approx(reference, rel=5e-5, abs=1e-8)


@pytest.mark.parametrize("candidates,remaining", [((8,), ()), ((8, 16, 24), (1, 5, 95, 190, 235))])
def test_original_values_against_sequential_impulses(candidates, remaining):
    model = _model("D1-L")
    samples = _batch(candidates, remaining, 1)
    traces = _traces(model, samples)
    reports = measure_reads(model, samples, traces)[0]
    for report, block, tr in zip(reports, model.blocks, traces, strict=True):
        reference = _reference(block.memory, tr, 0, samples[0])
        assert report == pytest.approx(reference, rel=5e-5, abs=1e-8)


def test_empty_groups_and_zero_signal():
    model = _model("D1-L")
    samples = _batch((8, 16), (), 1)
    traces = _traces(model, samples)
    for report in measure_reads(model, samples, traces)[0]:
        assert report["remaining_state_rms"] == report["remaining_projected_rms"] == 0
        assert report["competing_projected_rms"] > 0
    with torch.no_grad():
        for block in model.blocks:
            block.memory.U_v2.weight.zero_()
    traces = _traces(model, samples)
    for report in measure_reads(model, samples, traces)[0]:
        assert report["target_write_rms"] == report["projected_over_local"] == 0


def test_reject_inconsistent_inputs():
    samples = _batch((8, 16), (), 2)
    model = _model("D0-L")
    traces = _traces(model, samples)
    with pytest.raises(ValueError, match="partition"):
        measure_reads(model, [replace(samples[0], candidate_lags=(16,)), samples[1]], traces)
    with pytest.raises(ValueError, match="two matching"):
        measure_reads(model, samples, traces[:1])
    with pytest.raises(ValueError, match="eval-mode"):
        measure_reads(_model("M0-d"), samples, traces)
    with pytest.raises(ValueError, match="eval-mode"):
        measure_reads(model.train(), samples, traces)


@pytest.mark.parametrize("field", ["states", "reads", "local", "lag"])
def test_reject_corrupt_trace(field):
    model = _model("D1-L", "P2")
    samples = _batch((8, 16), (), 2)
    traces = _traces(model, samples)
    t = samples[1].queries[0].position
    if field == "lag":
        traces[1].features.lag[1, t] = 8
    elif field == "local":
        traces[1].local[1, t, 0] = float("nan")
    else:
        getattr(traces[1], field)[1, t].flatten()[0] += 0.01
    with pytest.raises(ValueError, match="row 1"):
        measure_reads(model, samples, traces)
