"""Handcrafted first-query replays. No checkpoint or manifest inputs."""

from types import SimpleNamespace

import pytest
import torch

from eval.d0_trace import _excess, _states, inspect_block
from eval.gain_diagnostics import target_only_writes
from slrn.model import QUERY, WRITE, ToyModel


@torch.no_grad()
def _traces(variant="D0", length=12, *, zero_target=False):
    torch.manual_seed(7)
    model = ToyModel(variant).eval()
    if zero_target:
        model.value.weight[1].zero_()
    if variant == "D0":
        model.set_read_gains((170.25, 153.5), "0" * 64)
    kind = torch.zeros(2, length, dtype=torch.long)
    key, value = torch.zeros_like(kind), torch.zeros_like(kind)
    q, w = torch.tensor([length - 4, length - 2]), torch.tensor([2, 0])
    kind[0, [0, 2, 5]] = WRITE
    kind[1, 0] = WRITE
    key[0, [0, 2, 5]] = torch.tensor([8, 3, 7])
    value[0, [0, 2, 5]] = torch.tensor([9, 1, 8])
    key[1, 0], value[1, 0] = 4, 2
    kind[range(2), q] = kind[:, -1] = QUERY
    key[range(2), q] = key[:, -1] = key[range(2), w]
    args = kind, key, value, torch.zeros_like(kind)
    intact, isolated = [], []
    model(*args, traces=intact)
    samples = [SimpleNamespace(queries=[SimpleNamespace(write_position=i)]) for i in w]
    with target_only_writes(model, kind, samples):
        model(*args, traces=isolated)
    return [(b, i, t, kind, q, w) for b, i, t in zip(model.blocks, intact, isolated, strict=True)]


def _rms(x):
    return x.double().square().mean().sqrt()


@pytest.mark.parametrize("variant", ["D0", "M0", "M0-d"])
@torch.no_grad()
def test_first_query_trace(variant):
    for args in _traces(variant, 146):
        block, intact, isolated, kind, q, w = args
        metrics = inspect_block(*args)
        for name, x in metrics.items():
            assert x.shape == (2,) and x.device == kind.device
            assert x.dtype == (torch.bool if name == "cosine_defined" else torch.float64)
        assert metrics["cosine_defined"].tolist() == [True, False]
        assert metrics["other_norm"][1] == metrics["cosine"][1] == 0
        assert metrics["target_write_rms"][0] == _rms(intact.writes[0, w[0]])
        m = block.memory
        for name, trace in (("target", isolated), ("intact", intact)):
            pos = (0, q[0])
            state, local, read = trace.states[pos], trace.local[pos], trace.reads[pos]
            f = trace.features
            factors = [x[pos].unsqueeze(0) for x in (f.queries, f.ell, f.lag)]
            weighted = m.unprojected(state[None], *factors)
            projected = m.read(state[None], *factors)
            if variant == "D0":
                torch.testing.assert_close(metrics[f"{name}_gated_match_rms"][0], _rms(weighted))
                key = m._key_factor(torch.nn.functional.rms_norm(factors[0], (256,), eps=1e-6))
                match = state.flatten() * key
            else:
                assert f"{name}_gated_match_rms" not in metrics
                match = weighted
            for stage, x in (
                ("state", state),
                ("match", match),
                ("pre_gain", projected),
                ("read", read),
                ("local", local),
                ("post_add", local + read),
            ):
                torch.testing.assert_close(metrics[f"{name}_{stage}_rms"][0], _rms(x))

        target = isolated.reads[0, q[0]].double()
        other = intact.reads[0, q[0]].double() - target
        expected = {
            "target_norm": target.norm(),
            "other_norm": other.norm(),
            "cosine": target @ other / (target.norm() * other.norm()),
        }
        for name, x in expected.items():
            torch.testing.assert_close(metrics[name][0], x, atol=2e-6, rtol=2e-5)


def test_zero_target_has_no_cosine():
    metrics = inspect_block(*_traces("M0", zero_target=True)[0])
    assert metrics["other_norm"][0] > 0
    assert metrics["target_norm"][0] == metrics["cosine"][0] == 0
    assert not metrics["cosine_defined"][0]


def test_fp64_per_write_decay_and_sum():
    writes = torch.zeros(1, 200, 16, 16)
    writes[0, 0], writes[0, 2], writes[0, 7] = 0.125, -0.5, 0.25
    a = torch.linspace(0.95, 1, 16)
    others = torch.zeros(1, 200, dtype=torch.bool)
    others[0, [0, 7]] = True
    target, other, _ = _states(
        writes, writes[:, 2], others, torch.tensor([199]), torch.tensor([2]), a
    )
    a = a.double()
    torch.testing.assert_close(target[0, :, 0], -0.5 * a**197, atol=1e-14, rtol=0)
    torch.testing.assert_close(other[0, :, 0], 0.125 * a**199 + 0.25 * a**192, atol=1e-14, rtol=0)


def test_replay_bound_is_coordinate_wise():
    reference = torch.tensor([[0.0, -2.0]]).double().expand(3, -1)
    actual = reference + torch.tensor([[1.99, 5.99], [2.01, 0], [0, 6.01]]) * 1e-5
    assert (_excess(actual, reference) > 0).tolist() == [False, True, True]


def test_later_query_not_scored():
    args = _traces()[1]
    _, intact, _, _, q, _ = args
    before = inspect_block(*args)
    intact.reads[:, -1] += 5
    intact.local[:, -1] += 1
    intact.states[:, -1] += 1
    torch.testing.assert_close(inspect_block(*args), before)
    q[1] += 1
    with pytest.raises(ValueError, match="first query at batch row 1"):
        inspect_block(*args)


@pytest.mark.parametrize(
    "change,stage",
    [
        ("later write", "writes must precede"),
        ("wrong target", "expected target write"),
        ("untied", "tied key"),
        ("lag", "public lag"),
        ("leak", "off-query read"),
        ("extra write", "write mask"),
        ("local", "local input"),
        ("intact", "intact state"),
        ("isolated", "target state"),
        ("value", "tied match"),
        ("gate", "projected target"),
        ("gain", "projected target"),
        ("sum", "projected sum"),
        ("nan", "target state"),
    ],
)
@torch.no_grad()
def test_trace_drift(change, stage):
    args = _traces()[0]
    block, intact, isolated, kind, q, w = args
    if change == "later write":
        kind[0, -2] = WRITE
    elif change == "wrong target":
        w[0] = -1
    elif change == "untied":
        intact.features.queries[0, q[0], 0] += 1
    elif change == "lag":
        isolated.features.ell[0, q[0], 0] = 1
    elif change == "leak":
        intact.reads[0, 1, 0] = 1e-10
    elif change == "extra write":
        isolated.writes[0, 0] = intact.writes[0, 0]
    elif change == "local":
        isolated.local[0, q[0] - 1, 0] += 1
    elif change == "intact":
        intact.writes[0, 5] *= 2
    elif change == "isolated":
        isolated.states[0, q[0]].flatten()[0] += 3e-5
    elif change == "value":
        for trace in (intact, isolated):
            trace.features.values[0, w[0]] = 0
    elif change == "gate":
        block.memory.W_gate.weight.zero_()
    elif change == "gain":
        block.read_gain.fill_(1)
    elif change == "sum":
        intact.reads[0, q[0], 0] += 1
    elif change == "nan":
        isolated.states[0, q[0]] = float("nan")
    with pytest.raises(ValueError, match=f"{stage}.*batch row 0"):
        inspect_block(*args)
