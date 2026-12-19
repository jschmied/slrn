"""Hand-built histories and analytical AdamW moments only."""

import json
import math
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from data.manifests import Case
from data.synthetic import _events
from eval.cg_path_grad import gradients, updates
from slrn.cg_k_v2 import CGModel


@pytest.fixture(autouse=True)
def deterministic():
    before = torch.get_deterministic_debug_mode()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(9)
        torch.use_deterministic_algorithms(True)
        try:
            yield
        finally:
            torch.set_deterministic_debug_mode(before)


def _cases():
    cases = []
    for i in range(8):
        writes = {0: (1, i), 1: (2, i + 8), 5: (3, 42), 6: (4, 43)}
        sample = _events(10, writes, {2 + i % 2: 0, 7: 6}, "near")
        cases.append(Case(str(i), sample))
    return cases


@pytest.mark.parametrize("arm", ["C2-0", "Q4-0", "D0", "M0"])
def test_eval_only_first_query_and_no_mutation(arm):
    model = CGModel(arm).eval()
    cases = _cases()
    fields = [case.sample.public() for case in cases]
    logits, _ = model(**{k: torch.stack([f[k] for f in fields]) for k in fields[0]})
    loss = F.cross_entropy(logits[torch.arange(8), 2 + torch.arange(8) % 2], torch.arange(8))
    factors = {n: p for n, p in model.named_parameters() if ".memory." in n}
    expected = torch.autograd.grad(loss, tuple(factors.values()))
    first = next(iter(factors.values()))
    first.grad = torch.ones_like(first)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    with torch.no_grad():
        result = gradients(model, cases)
    json.dumps(result, allow_nan=False)
    assert result["mean_nll"] == loss.item()
    assert result["factors"].keys() == factors.keys()
    for (name, p), g in zip(factors.items(), expected, strict=True):
        row = result["factors"][name]
        assert row["grad_norm"] == g.norm().item()
        assert row["grad_over_weight"] == g.norm().item() / p.detach().norm().item()
    for name, p in model.named_parameters():
        assert torch.equal(before[name], p)
        assert torch.all(p.grad == 1) if p is first else p.grad is None
    assert not model.training
    for block in result["saturation"]:
        if arm == "M0":
            assert set(block) == {"value"}
            assert block["value"]["coordinates"] == 16 * 16
        else:
            assert block["key"]["coordinates"] == 24 * 256
            assert block["value"]["coordinates"] == 16 * 256
    assert result["max_saturation"] == max(
        s["fraction"] for block in result["saturation"] for s in block.values()
    )


def test_causal_saturation_tied_query_and_zero_weight():
    model = CGModel("C2-0").eval().requires_grad_(False)
    model.key.weight.zero_()
    model.key.weight[1].fill_(1)
    model.value.weight.zero_()
    model.value.weight[42:].fill_(1)
    for block in model.blocks:
        m = block.memory
        for layer in (m.U_k1, m.U_v1):
            layer.weight.zero_()
            layer.weight[0, 0] = 1
        for layer in (m.U_k2, m.U_v2):
            layer.weight.zero_()
            layer.weight[:, 0] = 4
    model.blocks[1].memory.U_k2.weight.zero_()
    result = gradients(model, _cases())
    # Key 1 is both a write and the query. Key 2 has zero embedding.
    a, b = result["saturation"]
    assert a["key"]["fraction"] == result["max_saturation"] == 2 / 3
    assert a["key"]["mean_slope"] == pytest.approx(
        1 - 2 / 3 * math.tanh(4 / math.sqrt(1 + 1e-6)) ** 2, abs=1e-6
    )
    assert b["key"]["fraction"] == a["value"]["fraction"] == 0
    assert a["value"]["mean_slope"] == 1
    row = result["factors"]["blocks.1.memory.U_k2.weight"]
    assert row["zero_denominator"] and row["grad_over_weight"] is None
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())


def test_bad_gradients_inputs():
    model = CGModel("M0").eval()
    cases = _cases()
    with pytest.raises(ValueError, match="eight"):
        gradients(model, cases[:-1])
    other = replace(cases[0], sample=replace(cases[0].sample, split="far"))
    with pytest.raises(ValueError, match="cell"):
        gradients(model, [other, *cases[1:]])
    with pytest.raises(ValueError, match="eval"):
        gradients(model.train(), cases)
    model.eval()
    with torch.no_grad():
        model.blocks[0].memory.W_out.weight.fill_(float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        gradients(model, cases)


_LR = 3e-4


@pytest.fixture
def fabricated():
    model = CGModel("M0").eval().requires_grad_(False)
    state = {}
    for i, p in enumerate(model.parameters()):
        state[i] = {
            "step": torch.tensor(245.0),
            "exp_avg": torch.zeros_like(p),
            "exp_avg_sq": torch.zeros_like(p),
        }
    group = {
        "params": list(state),
        "initial_lr": _LR,
        "lr": _LR,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0.1,
        "decoupled_weight_decay": True,
        "amsgrad": False,
        "maximize": False,
        "capturable": False,
        "differentiable": False,
        "foreach": False,
        "fused": None,
    }
    return model, {"state": state, "param_groups": [group]}


def test_invert_mixed_batch_analytically(fabricated):
    model, raw = fabricated
    expected = {}
    for i, (name, p) in enumerate(model.named_parameters()):
        if ".memory." not in name:
            continue
        # Bias-corrected second moment small enough that epsilon matters.
        m = (1 if i % 2 else -1) * 1e-8
        v = 4e-16
        raw["state"][i]["exp_avg"].fill_(m * (1 - 0.9**245))
        raw["state"][i]["exp_avg_sq"].fill_(v * (1 - 0.999**245))
        previous = 0.25 + i / 100
        delta = -_LR * (m / (math.sqrt(v) + 1e-8) + 0.1 * previous)
        p.fill_(previous + delta)
        expected[name] = (
            abs(delta) * math.sqrt(p.numel()),
            previous * math.sqrt(p.numel()),
            abs(delta / previous),
        )
    before = [p.clone() for p in model.parameters()]
    result = updates(model, raw, _LR)
    assert result.keys() == expected.keys()
    for name, (step_norm, prev_norm, ratio) in expected.items():
        row = result[name]
        assert row["update_norm"] == pytest.approx(step_norm, rel=1e-5)
        assert row["previous_weight_norm"] == pytest.approx(prev_norm, rel=1e-5)
        assert row["update_over_previous_weight"] == pytest.approx(ratio, rel=1e-5)
    assert updates(model, raw, _LR) == result
    for p, original in zip(model.parameters(), before, strict=True):
        assert torch.equal(p, original) and p.grad is None
    json.dumps(result, allow_nan=False)


def test_update_zero_denominator_and_decay_only(fabricated):
    model, raw = fabricated
    model.blocks[0].memory.W_key.weight.zero_()
    result = updates(model, raw, _LR)
    row = result["blocks.0.memory.W_key.weight"]
    assert row["zero_denominator"] and row["update_over_previous_weight"] is None
    ratio = result["blocks.1.memory.W_value.weight"]["update_over_previous_weight"]
    assert ratio == pytest.approx(_LR * 0.1, rel=1e-5)


def test_reject_wrong_optimizer_or_order(fabricated):
    model, raw = fabricated
    group = raw["param_groups"][0]
    for key, wrong in (
        ("decoupled_weight_decay", False),
        ("foreach", True),
        ("eps", 1e-6),
        ("betas", (0.9, 0.99)),
        ("weight_decay", 0.0),
        ("lr", 0.1),
        ("params", group["params"][::-1]),
    ):
        with pytest.raises(ValueError, match="AdamW"):
            updates(model, dict(raw, param_groups=[{**group, key: wrong}]), _LR)
    with pytest.raises(ValueError, match="AdamW"):
        updates(model, raw, 0.001)
    # Even non-memory parameters must have complete, shape-compatible state.
    slot = raw["state"][0]
    for key, wrong in (
        ("step", torch.tensor(244.0)),
        ("exp_avg", torch.zeros(3)),
        ("exp_avg_sq", -torch.ones_like(slot["exp_avg_sq"])),
        ("exp_avg", torch.full_like(slot["exp_avg"], float("inf"))),
    ):
        raw["state"][0] = {**slot, key: wrong}
        with pytest.raises(ValueError, match="AdamW"):
            updates(model, raw, _LR)
