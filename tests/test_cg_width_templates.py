"""Synthetic one-thread CPU checks against explicit same-key isolated dictionaries."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from data.synthetic import generate_ak
from eval import cg_width_templates as templates
from slrn.cg_k_v2 import CGModel
from slrn.matrix_state import MatrixState

_VECTOR = ("pre", "x", "V32", "A", "BA", "U32", "V64_0", "V64_1", "V64_2", "V64_3")


def _score(plan, query, *args, **kwargs):
    return templates.prepare_query(plan, query)(*args, **kwargs)


def _model(arm):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(97)
        return CGModel(arm).eval()


def _age(m, writes, lag):
    a = m.a_row if isinstance(m, MatrixState) else m.a
    return (writes.reshape(-1, 16, 16) * a.double().pow(lag).float()[:, None]).reshape_as(writes)


def _explicit(m, q, state):
    lag = torch.zeros(len(q), dtype=torch.long)
    x = m.unprojected(state, q, q.new_zeros(len(q), 3), lag)
    if isinstance(m, MatrixState):
        return {"pre": x, "W_out": m.W_out(x)}
    key = m.project_key(q)[1]
    pre = m.match(state, key).flatten(1)
    v = torch.linalg.svd(m.W_read_a.weight.double(), full_matrices=False).Vh.T
    a = m.W_read_a(x)
    out = {
        "pre": pre,
        "x": x,
        "V32": x.double() @ v,
        "A": a,
        "BA": m.W_read_b(a),
        "U32": (pre.double() / 16) @ v,
    }
    rng = np.random.default_rng(63)
    projection = np.eye(256) - (v @ v.T).numpy()
    for i in range(4):
        complement = projection @ rng.standard_normal((256, 32))
        q_extra, _ = np.linalg.qr(complement)
        out[f"V64_{i}"] = torch.cat((out["V32"], x.double() @ torch.from_numpy(q_extra)), 1)
    return out


def _reference(model, memory, query, state):
    # Rebind each byte under each actual query, regardless of the history's lag.
    values = model.value(torch.arange(256)).repeat(len(query), 1)
    keys = query.repeat_interleave(256, dim=0)
    write = memory.write(keys, values, torch.ones(len(keys), dtype=torch.bool))
    dictionary = _explicit(memory, keys, _age(memory, write, 192))
    actual = _explicit(memory, query, state)
    scores = {
        k: torch.cosine_similarity(
            read.double()[:, None], dictionary[k].double().reshape(len(query), 256, -1), dim=-1
        )
        for k, read in actual.items()
    }
    return actual["pre"], scores


@pytest.mark.parametrize("arm", ["C2-0", "Q4-0", "M0"])
@torch.inference_mode()
def test_all_stages_match_native_and_explicit_templates(arm):
    model = _model(arm)
    rng = torch.get_rng_state()
    original = {k: v.clone() for k, v in model.state_dict().items()}
    plans = templates.prepare(model)
    assert len(plans) == 2
    samples = [
        generate_ak(4, seed=47, lag_bin="near", full_load=False),
        generate_ak(4, seed=59, lag_bin="far", full_load=True),
    ]
    public = [s.public() for s in samples]
    traces = []
    model(**{k: torch.stack([x[k] for x in public]) for k in public[0]}, traces=traces)
    queries = [s.queries[0] for s in samples]
    index = torch.arange(len(samples)), torch.tensor([q.position for q in queries])
    stages = ("pre", "W_out") if arm == "M0" else _VECTOR
    for block, tr, plan in zip(model.blocks, traces, plans, strict=True):
        m = block.memory
        query = tr.features.queries[index]
        matched, expected = _reference(model, m, query, tr.states[index])
        scores, projected = _score(plan, query, matched)
        assert tuple(scores) == stages
        assert projected.dtype == torch.float32 and projected.shape == (2, 256)
        torch.testing.assert_close(projected, tr.reads[index], atol=1e-5, rtol=1e-5)
        isolated = torch.stack(
            [_age(m, tr.writes[i, q.write_position], q.lag) for i, q in enumerate(queries)]
        )
        target, isolated_expected = _reference(model, m, query, isolated)
        target_scores, intact = _score(plan, query, matched, target, matched - target)
        assert torch.equal(intact, projected)
        assert not torch.equal(scores["pre"][1], target_scores["pre"][1])
        for stage in stages:
            assert scores[stage].dtype == torch.float64 and scores[stage].shape == (2, 256)
            torch.testing.assert_close(scores[stage], expected[stage], atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(
                target_scores[stage], isolated_expected[stage], atol=1e-6, rtol=1e-5
            )

        checks = plan.checks
        assert json.loads(json.dumps(checks, allow_nan=False)) == checks
        assert checks["keys_checked"] == 64 and checks["lag"] == 192
        assert checks["template_max_error"] < 1e-6
        assert (
            set(checks["permutation_max_errors"])
            == set(checks["additivity_max_errors"])
            == set(stages)
        )
        assert max(checks["permutation_max_errors"].values()) < 1e-12
        if arm != "M0":
            assert checks["extension_ranks"] == [32] * 4
            assert max(checks["gram_max_errors"].values()) <= 1e-8
            for i, basis in enumerate(plan.v64):
                assert torch.equal(basis[:, :32], plan.v32)
                assert checks["ranks"][f"V64_{i}"] == 64
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(original[k], v) for k, v in model.state_dict().items())


def test_permutations_and_zero_other():
    model = _model("Q4-0")
    plan = templates.prepare(model)[1]
    query = model.key(torch.tensor([99, 101]))
    matched = plan.table[[7, 42]]
    scores, _ = _score(plan, query, matched, matched, torch.zeros_like(matched))
    permuted = replace(plan, table=plan.table.roll(1, dims=0))
    shifted, _ = _score(permuted, query, matched)
    for k, value in scores.items():
        assert value.argmax(1).tolist() == [7, 42]
        torch.testing.assert_close(shifted[k], value.roll(1, dims=1), atol=1e-12, rtol=0)
        assert not value.requires_grad


def test_reject_undefined_or_inconsistent_matches():
    model = _model("C2-0")
    plan = templates.prepare(model)[0]
    query = model.key(torch.tensor([3]))
    match = plan.table[:1]
    with pytest.raises(ValueError, match="both"):
        _score(plan, query, match, target=match)
    with pytest.raises(ValueError, match="reconstruction failed at pre"):
        _score(plan, query, match, match, torch.ones_like(match))
    with pytest.raises(ValueError, match="undefined"):
        _score(plan, query, torch.zeros_like(match))
    with pytest.raises(ValueError, match="undefined"):
        _score(plan, query, match, torch.zeros_like(match), match)
    with pytest.raises(ValueError, match="undefined"):
        _score(plan, query, torch.zeros_like(match), match, -match)
    for invalid in (match.double(), match[:, :16], match * torch.nan):
        with pytest.raises(ValueError, match="FP32"):
            _score(plan, query, invalid)


def test_failed_geometry_stops():
    with pytest.raises(ValueError, match="eval-mode"):
        templates.prepare(_model("D0"))
    model = _model("C2-0")
    with pytest.raises(ValueError, match="complement rank failure"):
        templates._bases(model.blocks[0].memory, [torch.zeros(256, 32, dtype=torch.float64)], {})
    with pytest.raises(ValueError, match="Gram error"):
        templates._gram_error(torch.eye(32, dtype=torch.float64) * 1.01)
    with torch.no_grad():
        model.blocks[0].memory.W_read_a.weight[0].zero_()
    with pytest.raises(ValueError, match="rank failure"):
        templates.prepare(model)
    matrix = _model("M0")
    with torch.no_grad():
        matrix.blocks[0].memory.W_key.weight.zero_()
    with pytest.raises(ValueError, match="isolated templates"):
        templates.prepare(matrix)


def test_permutation_check_detects_row_dependent_projection():
    model = _model("M0")
    plan = templates.prepare(model)[0]

    def corrupt(module, args, output):
        if output.size(1) == 256:
            output[:, 0] *= -1

    with (
        plan.memory.W_out.register_forward_hook(corrupt),
        pytest.raises(ValueError, match="row permutation"),
    ):
        _score(plan, model.key(torch.tensor([7])), plan.table[:1])


def test_additivity_checked_after_projection():
    model = _model("Q4-0")
    plan = templates.prepare(model)[0]
    query = model.key(torch.tensor([12]))
    a, b = plan.table[:1], plan.table[1:2]
    with (
        plan.memory.W_read_a.register_forward_hook(lambda m, args, output: output + 0.1),
        pytest.raises(ValueError, match="reconstruction failed at A"),
    ):
        _score(plan, query, a + b, a, b)
