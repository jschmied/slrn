"""One-thread synthetic CPU comparisons against full two-block forwards."""

import json
from contextlib import ExitStack

import pytest
import torch

from data.manifests import Case
from data.synthetic import generate_ak
from eval import cg_decoder_replay as decoder
from eval import cg_path_replay
from slrn.cg_k_v2 import CGModel

_SCALES = [279.0, 511.0]


def _model(arm="C2-0"):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(89)
        return CGModel(arm).eval()


def _cases(n=4, split="far"):
    return [
        Case(str(i), generate_ak(n, seed=i, lag_bin=split, full_load=split == "far"))
        for i in (38, 17)
    ]


@torch.inference_mode()
def _polars(model):
    polars = []
    for block in model.blocks:
        m = block.memory
        ba = m.W_read_b.weight.double() @ m.W_read_a.weight.double()
        u, _, vh = torch.linalg.svd(ba)
        polars.append(u[:, :32] @ vh[:32])
    return polars


@torch.inference_mode()
def _full(model, cases, polars, edited):
    """Observe actual A inputs. Replace B outputs on first queries only."""
    fields = [case.sample.public() for case in cases]
    inputs = {k: torch.stack([x[k] for x in fields]) for k in fields[0]}
    stride = len(cases[0].sample.queries)
    gated = {}

    def capture(h):
        def hook(module, args):
            gated[h] = args[0][::stride]

        return hook

    def substitute(h):
        def hook(module, args, output):
            scaled = output[::stride] * _SCALES[h]
            reads = scaled
            if h == edited:
                columns = []
                for x, s in zip(gated[h], scaled, strict=True):
                    y = polars[h] @ x.double()
                    columns.append((y / y.norm() * s.double().norm()).float())
                reads = torch.stack(columns)
            result = output.clone()
            result[::stride] = reads
            return result

        return hook

    with ExitStack() as stack:
        for i, block in enumerate(model.blocks):
            m = block.memory
            stack.enter_context(m.W_read_a.register_forward_pre_hook(capture(i)))
            stack.enter_context(m.W_read_b.register_forward_hook(substitute(i)))
        logits, _ = model(**inputs)
    return torch.stack([logits[i, c.sample.queries[0].position] for i, c in enumerate(cases)])


@pytest.mark.parametrize(
    ("arm", "n", "split"), [("C2-0", 4, "near"), ("Q4-0", 16, "far"), ("C2-0", 1, "far")]
)
def test_full_intervention_parity_and_preserved_rows(arm, n, split):
    model = _model(arm)
    cases = _cases(n, split)
    polars = _polars(model)
    original = cg_path_replay.run_batch(model, cases, _SCALES)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state()
    outputs = []

    def observe(module, args, output):
        assert torch.is_inference_mode_enabled() and not output.requires_grad
        if output.ndim == 2:
            outputs.append(output)

    with model.head.register_forward_hook(observe):
        rows = decoder.run_batch(model, cases, _SCALES, polars)
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    assert all(not m.training and not m._forward_hooks for m in model.modules())
    for row, prior in zip(rows, original, strict=True):
        assert set(row["scores"]) == {"native", "S", "P0", "P1"}
        assert {**row, "scores": prior["scores"]} == prior
        for key in ("native", "S"):
            assert row["scores"][key] == prior["scores"][key]
    assert len(outputs) == 4  # unity, S, P0, P1
    for h in range(2):
        full = _full(model, cases, polars, h)
        torch.testing.assert_close(outputs[h + 2], full, atol=1e-5, rtol=1e-5)
        for row, logits in zip(rows, full, strict=True):
            target = row["target"]
            pred = int(logits.argmax())
            other = torch.cat((logits[:target], logits[target + 1 :]))
            score = row["scores"][f"P{h}"]
            assert score["prediction"] == pred and score["correct"] == (pred == target)
            assert score["nll"] == pytest.approx(
                float(-logits.double().log_softmax(0)[target]), abs=1e-5
            )
            assert score["margin"] == pytest.approx(
                float(logits[target]) - float(other.max()), abs=1e-5
            )


def test_reject_invalid_controls():
    model = _model()
    cases = _cases()
    eye = torch.eye(256, dtype=torch.float64)
    for bad in (eye.float(), eye[:255], eye * torch.nan):
        with pytest.raises(ValueError, match="polar matrices"):
            decoder.run_batch(model, cases, _SCALES, [eye, bad])
    with pytest.raises(ValueError, match="direction"):
        decoder.run_batch(model, cases, _SCALES, [torch.zeros_like(eye), eye])
    for scales in (None, [1.0], [1.0, 0.0], [float("inf"), 1.0]):
        with pytest.raises(ValueError, match="scales"):
            decoder.run_batch(model, cases, scales, [eye, eye])
    for invalid in (model.train(), _model("D0")):
        with pytest.raises(ValueError, match="primary"):
            decoder.run_batch(invalid, cases, _SCALES, [eye, eye])


@pytest.mark.parametrize("stage", ["identity logits", "BA read"])
def test_reconstruction_failure_stops(stage):
    model = _model()
    layer = model.head if stage == "identity logits" else model.blocks[1].memory.W_read_b

    def perturb(module, args, output):
        if output.shape == (2, 256):  # Only the query-only replay or reconstructed BA.
            return output + 0.01

    with layer.register_forward_hook(perturb), pytest.raises(ValueError, match=stage):
        decoder.run_batch(model, _cases(), _SCALES, _polars(model))
    assert all(not m._forward_hooks for m in model.modules())


def test_norm_rechecked_on_actual_replacement(monkeypatch):
    model = _model()
    match = decoder._match_norm
    monkeypatch.setattr(decoder, "_match_norm", lambda x, norm: match(x, norm) * 1.0001)
    with pytest.raises(ValueError, match="norm mismatch"):
        decoder.run_batch(model, _cases(), _SCALES, _polars(model))
