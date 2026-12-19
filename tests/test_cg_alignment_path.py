"""One-thread synthetic CPU comparisons to complete first-query forwards."""

import json
import math
from contextlib import ExitStack

import pytest
import torch

from data.synthetic import _events
from eval.cg_alignment_path import forward, masks
from eval.cg_path_replay import _native
from slrn.cg_k_v2 import CGModel

_TERMS = ("local0", "read0", "ff0", "attention1", "read1", "ff1")


def _model(arm):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(79)
        model = CGModel(arm).eval()
        model.head[0].weight.copy_(torch.linspace(0.35, 1.65, 256))
        return model


def _inputs():
    samples = [
        _events(512, {0: (11, 42), 4: (3, 5)}, {1: 0, 7: 4}, "near"),
        _events(512, {4: (3, 5), 7: (11, 127)}, {200: 7, 217: 4}, "far"),
    ]
    public = [s.public() for s in samples]
    inputs = {k: torch.stack([x[k] for x in public]) for k in public[0]}
    index = torch.arange(2), torch.tensor([1, 200])
    return inputs, index, torch.tensor([42, 127])


def _full(model, inputs, index, reads):
    # The native projections enumerate the two queries in each history together.
    def replace(read):
        def hook(module, args, output):
            edited = output.clone()
            edited[::2] = read
            return edited

        return hook

    terms = {}

    def capture(name):
        def hook(module, args, output):
            terms[name] = output[index]

        return hook

    with ExitStack() as stack:
        for i, block in enumerate(model.blocks):
            m = block.memory
            layer = m.W_out if model.name == "M0" else m.W_read_b
            stack.enter_context(layer.register_forward_hook(replace(reads[i])))
            stack.enter_context(block.down.register_forward_hook(capture(f"ff{i}")))
        stack.enter_context(
            model.blocks[1].attention.out.register_forward_hook(capture("attention1"))
        )
        traces = []
        logits, _ = model(**inputs, traces=traces)
    terms.update(
        local0=traces[0].local[index], read0=traces[0].reads[index], read1=traces[1].reads[index]
    )
    return logits[index], terms, traces[1].local[index]


def _rank(logits, target):
    return int((logits >= logits[target]).sum())


@pytest.mark.parametrize(
    ("arm", "scales"), [("C2-0", (1, 1)), ("Q4-0", (317, 529)), ("M0", (1, 1))]
)
@torch.inference_mode()
def test_all_masks_against_full_forward(arm, scales):
    model = _model(arm)
    inputs, index, targets = _inputs()
    native, traces, past = _native(model, inputs, index, True)
    local = traces[0].local[index]
    reads = [tr.reads[index] * scale for tr, scale in zip(traces, scales, strict=True)]
    original = {k: v.clone() for k, v in model.state_dict().items()}
    prefix = [v.clone() for v in (past.keys, past.values, past.positions)]
    rows, full, off = masks(model, local, past, reads, targets)
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows
    if scales == (1, 1):
        torch.testing.assert_close(full["logits"], native, atol=1e-5, rtol=1e-5)
    memory_off, _ = model(**inputs, memory_off=True)
    torch.testing.assert_close(off["logits"], memory_off[index], atol=1e-5, rtol=1e-5)
    h = model.head[1].weight.double() @ torch.diag(model.head[0].weight.double())
    for name in ("00", "10", "01", "11"):
        active = [r * int(bit) for r, bit in zip(reads, name, strict=True)]
        result = forward(model, local, past, active)
        expected, terms, local1 = _full(model, inputs, index, active)
        assert tuple(result["terms"]) == _TERMS
        assert torch.equal(result["H"], h)
        assert result["d"].dtype == torch.float64 and result["d"].shape == (2, 1)
        for key in _TERMS:
            assert result["terms"][key].dtype == torch.float32
            torch.testing.assert_close(result["terms"][key], terms[key], atol=1e-5, rtol=1e-5)
        z = sum(terms[k] for k in _TERMS)
        d = (z.double().square().mean(1, keepdim=True) + 1e-6).sqrt()
        torch.testing.assert_close(result["z"], z, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(result["d"], d, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(result["logits"], expected, atol=1e-5, rtol=1e-5)
        projected = sum(terms[k].double() @ h.T / d for k in _TERMS)
        torch.testing.assert_close(projected, expected.double(), atol=1e-5, rtol=1e-5)
        for i, row in enumerate(rows):
            assert tuple(row["paths"]) == ("00", "10", "01", "11")
            path = row["paths"][name]
            target = int(targets[i])
            fixed = row["fixed_rival"]
            logit = expected[i].double()
            assert path["prediction"] == int(logit.argmax())
            assert path["rank"] == _rank(logit, target)
            assert path["nll"] == pytest.approx(float(-logit.log_softmax(0)[target]), abs=1e-5)
            assert path["fixed_margin"] == pytest.approx(
                float(logit[target] - logit[fixed]), abs=1e-5
            )
            assert sum(path["contributions"].values()) == pytest.approx(
                path["fixed_margin"], abs=1e-5
            )
            running = torch.zeros(256)
            for k in _TERMS:
                v = result["terms"][k][i]
                running += v
                assert path["partial_ranks"][k] == _rank(h @ running.double(), target)
                contrast = (h[target] - h[fixed]) @ v.double() / result["d"][i, 0]
                assert path["contributions"][k] == pytest.approx(float(contrast), abs=1e-12)
            for j, residual in enumerate((local, local1)):
                stats = path["blocks"][str(j)]
                r = active[j][i].double()
                l = residual[i].double()
                assert stats["local_rms"] == pytest.approx(float(l.norm() / 16), abs=1e-6)
                assert stats["read_rms"] == pytest.approx(float(r.norm() / 16))
                assert stats["ratio"] == pytest.approx(float(r.norm() / l.norm()), abs=1e-6)
                if name[j] == "1":
                    assert stats["cosine"] == pytest.approx(
                        float(r @ l / r.norm() / l.norm()), abs=1e-6
                    )
                else:
                    assert stats["cosine"] is None
            for key, vector in (
                ("read0", active[0]),
                ("read1", active[1]),
                ("sum", active[0].double() + active[1].double()),
            ):
                assert path["direct"][key]["rank"] == _rank(h @ vector[i].double(), target)
    for i, row in enumerate(rows):
        dz = full["z"][i].double() - off["z"][i].double()
        assert row["delta"]["rank"] == _rank(h @ dz, targets[i])
        assert row["z00_at_d11"] + row["delta_at_d11"] == pytest.approx(
            row["paths"]["11"]["fixed_margin"], abs=1e-5
        )
    assert all(torch.equal(v, original[k]) for k, v in model.state_dict().items())
    assert all(
        torch.equal(v, old)
        for v, old in zip((past.keys, past.values, past.positions), prefix, strict=True)
    )
    assert all(not m._forward_hooks for m in model.modules())


def test_fixed_rival_ties_local_obstacle_and_effects():
    model = _model("C2-0")
    with torch.no_grad():
        for block in model.blocks:
            block.down.weight.zero_()
        model.blocks[1].attention.out.weight.zero_()
        model.head[0].weight.fill_(1)
        w = model.head[1].weight
        w.zero_()
        w[3, 0] = w[4, 1] = w[5, 1] = w[6, 2] = 1
    local = torch.zeros(4, 256)
    local[:2, :3] = torch.tensor([0, 2, 3])
    local[2, :3] = torch.tensor([3, 1, 0])
    r0, r1 = torch.zeros_like(local), torch.zeros_like(local)
    r0[:3, :3] = torch.tensor([[1, 0, -3], [2, 0, -3], [-4, 0, 0]])
    r1[1, 0] = 1
    rows, full, off = masks(model, local, None, [r0, r1], torch.tensor([3, 3, 3, 0]))
    assert not full["logits"].requires_grad and not off["z"].requires_grad
    obstacle, gain, loss, zero = rows
    assert obstacle["fixed_rival"] == 4 and obstacle["paths"]["00"]["rival"] == 6
    assert obstacle["paths"]["00"]["fixed_margin"] > obstacle["paths"]["00"]["margin"]
    assert obstacle["z00_at_d11"] == pytest.approx(-2 / float(full["d"][0, 0]))
    assert obstacle["delta_at_d11"] == pytest.approx(1 / float(full["d"][0, 0]))
    assert [r["local_obstacle"] for r in rows] == [True, False, False, False]
    assert gain["paths"]["11"]["gained"] and loss["paths"]["11"]["lost"]
    assert zero["fixed_rival"] == 1
    assert zero["delta"]["rank"] == 256
    for path in zero["paths"].values():
        assert path["rank"] == 256 and not path["strict_hit"]
        assert path["nll"] == pytest.approx(math.log(256))
        assert path["blocks"]["0"]["ratio"] is None
        assert path["blocks"]["1"]["cosine"] is None
        assert all(r == 256 for r in path["partial_ranks"].values())
    for row in rows:
        for name, field, sign in (("negative_nll", "nll", -1), ("fixed_margin", "fixed_margin", 1)):
            effects = row["effects"][name]
            a, b, c, d = [sign * row["paths"][key][field] for key in ("00", "10", "01", "11")]
            interaction = d - b - c + a
            assert effects["interaction"] == pytest.approx(interaction)
            assert effects["block0"] == pytest.approx(b - a + interaction / 2)
            assert effects["block1"] == pytest.approx(c - a + interaction / 2)
            assert effects["block0"] + effects["block1"] == pytest.approx(d - a)
            assert effects["total"] == pytest.approx(d - a)


def test_invalid_inputs_and_broken_head():
    model = _model("M0")
    local = torch.ones(1, 256)
    with pytest.raises(ValueError, match="target byte"):
        masks(model, local, None, [local, local], torch.tensor([256]))
    with pytest.raises(ValueError, match="FP32"):
        forward(model, local, None, [local.double(), local])
    with pytest.raises(FloatingPointError, match="nonfinite"):
        forward(model, local, None, [local, local * torch.nan])
    with (
        model.head.register_forward_hook(lambda m, args, out: out + 0.1),
        pytest.raises(ValueError, match="effective head"),
    ):
        forward(model, local, None, [local, local])
