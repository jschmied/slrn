from itertools import pairwise

import pytest
import torch

from data.synthetic import generate_ak, generate_at
from slrn.model import ToyModel, configurations
from slrn.scan_chunked import chunk_scan
from slrn.scan_ref import scan
from slrn.spectral_state import make_memory


def close(x, y):
    torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "task,variant,permutation",
    [(task, v, p) for task in ("A-K", "A-T") for v, p in configurations(task)],
)
@torch.no_grad()
def test_prefill_decode_and_cache(task, variant, permutation):
    torch.manual_seed(11)
    model = ToyModel(variant, task, permutation).eval()
    samples = [
        generate_at(4, seed=i) if task == "A-T" else generate_ak(16, seed=i) for i in (11, 23)
    ]
    batch = {k: torch.stack([x.public()[k] for x in samples]) for k in samples[0].public()}
    full, expected = model(**batch)
    parts, cache = [], None
    t = samples[0].queries[0].position
    boundaries = sorted({0, 31, 32, 63, t, t + 1, 512})
    for lo, hi in pairwise(boundaries):
        if hi > lo:
            logits, cache = model(**{k: v[:, lo:hi] for k, v in batch.items()}, cache=cache)
            parts.append(logits)
    close(full, torch.cat(parts, 1))
    for one, seq in zip(cache, expected, strict=True):
        assert one.kv.keys.shape[2] == (512 if variant == "T0" else 32)
        close(one.kv.keys, seq.kv.keys)
        close(one.kv.values, seq.kv.values)
        close(one.kv.positions, seq.kv.positions)
        if one.state is not None:
            close(one.state, seq.state)
            assert one.state.dtype == torch.float32
            assert one.state.untyped_storage().nbytes() == 2 * 1024


@pytest.mark.parametrize("variant", ["T0", "T1", "D1-L", "L16-L", "M0-d"])
@torch.no_grad()
def test_packed_resets_and_padding(variant):
    torch.manual_seed(17)
    m = ToyModel(variant).eval() if variant in ("T0", "T1") else ToyModel(variant, "A-T").eval()
    kind = torch.tensor([[1, 0, 2, 0, 1, 0, 2], [0, 0, 1, 0, 2, 0, 0]])
    valid = torch.tensor([[1, 1, 1, 0, 1, 1, 1], [0, 0, 1, 1, 1, 0, 0]]).bool()
    reset = torch.zeros_like(valid)
    reset[0, 4] = True
    reset[1, 1] = True  # masked out
    fields = kind, torch.ones_like(kind), torch.arange(14).view(2, 7), (kind == 2).long() * 2
    scores, full = m(*fields, valid=valid, reset=reset)
    assert not scores[~valid].any()
    cache = None
    for i in range(7):
        piece, cache = m(
            *(f[:, i : i + 1] for f in fields),
            valid=valid[:, i : i + 1],
            reset=reset[:, i : i + 1],
            cache=cache,
        )
        close(piece, scores[:, i : i + 1])
    for b, lo in enumerate((4, 2)):
        single, saved = m(*(f[b : b + 1, lo : lo + 3] for f in fields))
        close(single[0], scores[b, lo : lo + 3])
        for a, c, e in zip(full, cache, saved, strict=True):
            close(a.kv.keys[b], e.kv.keys[0])
            close(c.kv.values[b], e.kv.values[0])
            if a.state is not None:
                close(c.state[b], e.state[0])
                close(a.state[b], e.state[0])


@pytest.mark.parametrize("variant", ["A0", "D0", "D1", "M0", "M0-d", "L16-L"])
def test_chunked_recurrence(variant):
    torch.manual_seed(11)
    m = make_memory(variant)
    initial = torch.randn_like(m.initial(3))
    writes = torch.randn(3, 35, *initial.shape[1:]) / 16
    valid = torch.rand(3, 35) > 0.2
    resets = torch.rand(3, 35) < 0.1
    resets[0, [0, 7, 8, 9]] = True
    valid[1, 16:] = False
    expected = scan(m.advance, initial, writes, valid, resets)
    for size in (1, 8, 32, 40):
        close(chunk_scan(m.advance, initial, writes, valid, resets, size), expected)


def test_nonfinite_padding_is_cleared_before_projection(monkeypatch):
    from slrn import attention

    sdpa = attention.scaled_dot_product_attention

    def masked_backend(*args, **kwargs):
        out = sdpa(*args, **kwargs)
        return out.masked_fill(~kwargs["attn_mask"].any(-1, keepdim=True), float("nan"))

    monkeypatch.setattr(attention, "scaled_dot_product_attention", masked_backend)
    model = ToyModel("T1")
    kind = torch.zeros(2, 4, dtype=torch.long)
    valid = torch.tensor([[False] * 4, [False, True, True, True]])
    scores, cache = model(kind, kind, kind, kind, valid=valid)
    assert torch.isfinite(scores).all() and not scores[~valid].any()
    assert all(torch.isfinite(c.kv.keys).all() for c in cache)
    scores.square().sum().backward()
    for block in model.blocks:
        assert torch.isfinite(block.attention.out.weight.grad).all()
