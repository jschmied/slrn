import math

import torch

from data.synthetic import generate_at
from slrn.model import ToyModel, configurations, features, query_loss


@torch.no_grad()
def test_memory_features_and_shared_initialization():
    sample = generate_at(4, seed=111, split="holdout")
    inputs = {k: v[None] for k, v in sample.public().items()}
    assert len(list(configurations("A-K"))) == 7
    baseline = None
    sizes = {}
    seen = []
    for variant, p in configurations("A-T"):
        torch.manual_seed(11)
        m = ToyModel(variant, "A-T", p)
        sizes[variant] = sum(t.numel() for t in m.parameters())
        shared = {n: v for n, v in m.named_parameters() if ".memory." not in n}
        if baseline is None:
            baseline = shared
        for n, param in shared.items():
            assert torch.equal(param, baseline[n])
        traces = []
        handle = m.offset.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
        m(**inputs, traces=traces)
        handle.remove()
        for tr in traces:
            f = tr.features
            write, query = inputs["kind"] == 1, inputs["kind"] == 2
            assert torch.equal(f.keys, m.key(inputs["key"]) * write[..., None])
            assert torch.equal(f.values, m.value(inputs["value"]) * write[..., None])
            assert torch.equal(f.queries, m.key(inputs["key"]) * query[..., None])
            assert not tr.reads[~query].any() and not tr.writes[~write].any()
    assert len(seen) == 10
    assert all(torch.equal(x, seen[0]) for x in seen)
    t = sample.queries[0].position
    d = int(sample.lag[t])
    torch.testing.assert_close(
        seen[0][0, t], torch.tensor([1.0, d / 512, math.log1p(d) / math.log(513)])
    )
    assert seen[0].count_nonzero() == 3
    sizes["D1"] = sum(t.numel() for t in ToyModel("D1", "A-K").parameters())
    for group in (("T0", "T1"), ("A0", "D0", "D1", "D0-L", "D1-L"), ("M0", "M0-d")):
        assert len({sizes[k] for k in group}) == 1


def test_b_features_only_see_context_and_private_lag_is_ignored():
    u = torch.randn(1, 3, 256)
    write, query = torch.eye(3, dtype=torch.bool)[[0, 2]].unsqueeze(1)
    for task in ("B", "A-K"):
        f = features(task, u * 2, u * 3, u, write, query, torch.full((1, 3), 42))
        assert not f.ell.any() and not f.lag.any()
        assert torch.equal(f.keys[write], u[write] * (1 if task == "B" else 2))
        assert torch.equal(f.values[write], u[write] * (1 if task == "B" else 3))
        assert torch.equal(f.queries[query], u[query] * (1 if task == "B" else 2))


def test_per_sequence_query_loss():
    x = torch.randn(2, 8, 256, requires_grad=True)
    y = torch.zeros(2, 8, dtype=torch.long)
    y[0, 1:] = -100
    loss = query_loss(x, y)
    expected = -(x.log_softmax(-1)[0, 0, 0] + x.log_softmax(-1)[1, :, 0].mean()) / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert not x.grad[0, 1:].any()
