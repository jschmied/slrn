"""Public A-T fields only, on hand-built histories."""

import json
import math
from contextlib import ExitStack

import pytest
import torch

from eval import at_shift_geometry as checks
from slrn import attention
from slrn.at_shift_model import ShiftModel
from slrn.model import QUERY, WRITE, ToyModel


def test_only_shifted_temporal_controls():
    with pytest.raises(ValueError, match="T0 or T1"):
        ShiftModel("D0")
    with pytest.raises(TypeError):
        ShiftModel("T1", task="A-K")
    with pytest.raises(TypeError):
        ToyModel("T1", "A-T", query_shift=True)


@pytest.mark.parametrize("variant", ["T0", "T1"])
def test_shift_reuses_native_initialization_and_rng(variant):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        native = ToyModel(variant, "A-T")
        expected = torch.get_rng_state()
        torch.manual_seed(11)
        shifted = ShiftModel(variant)
        assert torch.equal(torch.get_rng_state(), expected)
        for (a, x), (b, y) in zip(
            native.named_parameters(), shifted.named_parameters(), strict=True
        ):
            assert a == b and torch.equal(x, y)


@pytest.mark.parametrize("variant", ["T0", "T1"])
@torch.no_grad()
def test_only_public_query_lag_reaches_both_blocks(variant):
    native = ToyModel(variant, "A-T")
    shifted = ShiftModel(variant)
    shifted.load_state_dict(native.state_dict(), strict=True)
    kind, key, value, lag = torch.zeros(4, 1, 512, dtype=torch.long)
    kind[0, 353], kind[0, 384], kind[0, 500] = WRITE, QUERY, QUERY
    key[kind != 0] = 4095
    value[0, 353] = 19
    lag.fill_(8)
    lag[0, 384] = 31
    valid = torch.arange(512)[None] < 500
    public = torch.where(valid & (kind == QUERY), lag, 0)

    def inspect(module, args, kwargs):
        seen.append(kwargs.get("query_lag"))

    for net in (native, shifted):
        seen = []
        with ExitStack() as stack:
            for block in net.blocks:
                stack.enter_context(
                    block.attention.register_forward_pre_hook(inspect, with_kwargs=True)
                )
            logits, _ = net(kind, key, value, lag, valid=valid)
        assert len(seen) == 2
        if net is native:
            assert seen == [None, None]
            baseline = logits
        else:
            assert all(torch.equal(x, public) for x in seen)
            assert torch.equal(logits[:, :384], baseline[:, :384])
            assert not torch.equal(logits[:, 384], baseline[:, 384])
        clean, _ = net(kind, key, value, public, valid=valid)
        assert torch.equal(logits, clean)


def test_geometry_all_visible_requests():
    result = checks.geometry()
    json.dumps(result, allow_nan=False)
    assert result["bound"] == pytest.approx(0.615456, abs=1e-6)
    assert set(result["cells"]) == {
        f"{control}/{size}" for control in ("T0/near", "T0/seen", "T1/near") for size in (2, 3)
    }
    for cell in result["cells"].values():
        assert cell["requests"] == cell["correct"] == 72
        assert cell["min_target_probability"] >= result["bound"] - 1e-5
        assert cell["max_probability_error"] <= 1e-5
    misses = result["negative_control_misses"]
    assert misses["reversed"] > 0 and misses["removed"] > 0


def test_isolation_and_gradients_preserve_caller_rng():
    state = torch.get_rng_state()
    result = checks.isolation()
    assert torch.equal(torch.get_rng_state(), state)
    json.dumps(result, allow_nan=False)
    assert result["lag_31_answers"] == [0, 255]
    assert set(result["controls"]) == {"T0", "T1"}
    for record in result["controls"].values():
        assert record["native_identical"] and record["pre_query_identical"]
        assert record["masks_and_positions_exact"]
        assert record["future_and_previous_document_isolated"]
        errors = record["max_abs_errors"]
        assert {"chunked_logits", "chunked_kv", "unpacked_logits"} <= errors.keys()
        norms = record["gradient_norms"]
        assert len(norms) == 8
        assert all(math.isfinite(x) and x > 0 for x in norms.values())
    assert result["controls"]["T1"]["max_abs_errors"]["distant_logits"] <= 1e-5


def test_wrong_rotary_layout_fails_even_if_dot_products_match(monkeypatch):
    rope = attention.rope

    def permute(x, positions):
        return rope(x, positions).roll(1, dims=-1)

    monkeypatch.setattr(attention, "rope", permute)
    with pytest.raises(ValueError, match="split-half"):
        checks.geometry()


def test_mask_change_fails_even_if_logits_match(monkeypatch):
    sdpa = attention.scaled_dot_product_attention

    def unmask_padding(q, k, v, *, attn_mask, **kwargs):
        attn_mask[0, 0, 41, 41] = True
        return sdpa(q, k, v, attn_mask=attn_mask, **kwargs)

    monkeypatch.setattr(attention, "scaled_dot_product_attention", unmask_padding)
    with pytest.raises(ValueError, match="causal mask"):
        checks.isolation()


def test_nonfinite_gradient_fails(monkeypatch):
    init = ToyModel.__init__

    def broken(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.blocks[1].attention.qkv.weight.register_hook(lambda grad: grad * float("nan"))

    monkeypatch.setattr(ToyModel, "__init__", broken)
    with pytest.raises(ValueError, match="invalid gradient"):
        checks.isolation()
