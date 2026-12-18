"""Compare cached first-query substitutions to independent whole-model forwards."""

from contextlib import ExitStack

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn.functional import cross_entropy

from eval.d0_diagnostic import _fixture
from eval.d0_replay import _matched, _metric_columns, replay_batch
from slrn import gain
from slrn.model import ToyModel


@pytest.mark.parametrize("arm", ["D0", "M0", "M0-d"])
@torch.no_grad()
def test_substitutions(arm):
    torch.manual_seed(21)
    model = ToyModel(arm).eval()
    gain.install(model, gain.settings(arm, init_seed=21, data_seed=22))
    cases = [_fixture(i) for i in [0, 3]]
    rows, features, labels = replay_batch(model, cases)
    inputs = {
        k: torch.stack([c.sample.public()[k] for c in cases]) for k in cases[0].sample.public()
    }
    positions = [c.sample.queries[0].position for c in cases]
    indices = ([0, 1], positions)

    def isolate(block, args):
        mask = torch.zeros_like(args[2])
        mask[[0, 1], [0, 3]] = True
        return (*args[:2], mask, *args[3:])

    def compare(name, blocks):
        traces = []
        with ExitStack() as stack:
            for i in blocks:
                stack.enter_context(model.blocks[i].register_forward_pre_hook(isolate))
            logits, _ = model(**inputs, traces=traces)
        losses = cross_entropy(logits[indices], labels, reduction="none")
        torch.testing.assert_close(torch.tensor([r[name] for r in rows]), losses, atol=2e-6, rtol=0)
        return torch.cat([t.reads[indices] for t in traces], 1)

    compare("intact", [])
    compare("patch1", [0])
    compare("patch2", [1])
    torch.testing.assert_close(compare("target_only", [0, 1]), features)
    if arm == "D0":
        for block in model.blocks:
            block.memory.a.fill_(1)
        compare("undamped", [0, 1])
        for block in model.blocks:
            block.memory.a.copy_(ToyModel("D0").blocks[0].memory.a)
            block.memory.W_gate.weight.zero_()
        compare("uniform", [0, 1])


def test_norm_and_mask_controls(monkeypatch):
    x = torch.tensor([[3.0, 4.0]])
    y = torch.tensor([[0.0, 1.0]])
    torch.testing.assert_close(_matched(x, y), y * 5)
    for a, b in [(x, y * 0), (x * 1e-10, y), (x, y * torch.nan)]:
        with pytest.raises(ValueError, match="invalid norm"):
            _matched(a, b)
    model = ToyModel("M0").eval()
    case = _fixture(0)
    case.sample.lag[144] = 128
    with pytest.raises(ValueError, match="public lag"):
        replay_batch(model, [case])
    case.sample.lag.zero_()
    monkeypatch.setattr("eval.d0_replay.target_only_writes", lambda *args: ExitStack())
    with pytest.raises(ValueError, match="write mask"):
        replay_batch(model, [case])
    assert not any(b._forward_pre_hooks for b in model.blocks)


def test_cuda_traces_with_cpu_margins():
    # Simulate the GB10 device split even on a CPU-only build.
    with FakeTensorMode():
        traces = {
            "norm": torch.empty(32, device="cuda:0", dtype=torch.float64),
            "defined": torch.empty(32, device="cuda:0", dtype=torch.bool),
        }
        margins = {"margin": torch.empty(32, device="cpu")}
        names, columns = _metric_columns(traces, margins)
        assert names == ("norm", "defined", "margin")
        assert columns.shape == (32, 3)
        assert columns.is_cpu and columns.dtype == torch.float64


def test_metric_order_and_precision():
    traces = {
        "norm": torch.tensor([1 + 2**-40, 0], dtype=torch.float64),
        "defined": torch.tensor([True, False]),
    }
    margins = {"margin": torch.tensor([-1.25, 2.5])}
    names, columns = _metric_columns(traces, margins)
    assert names == ("norm", "defined", "margin")
    assert columns.tolist() == [[1 + 2**-40, 1, -1.25], [0, 0, 2.5]]
