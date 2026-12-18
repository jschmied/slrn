"""Read-gain safeguards on hand-built event tensors and in-memory checkpoints."""

from io import BytesIO

import pytest
import torch

from slrn.budget import PEAK_LR, make_scheduler
from slrn.checkpoint import ResumeState, load_checkpoint, save_checkpoint
from slrn.model import QUERY, ToyModel

GAINS = (3.125, 7.3)
DIGEST = "ab" * 32
KEYS = ("blocks.0.read_gain", "blocks.1.read_gain")


@pytest.fixture
def events():
    return {
        "kind": torch.tensor([[1, 0, 2, 1, 2, 2]]),
        "key": torch.tensor([[7, 0, 7, 9, 9, 7]]),
        "value": torch.tensor([[5, 0, 0, 6, 0, 0]]),
        "lag": torch.zeros(1, 6, dtype=torch.long),
        "valid": torch.tensor([[True, True, True, True, True, False]]),
    }


def _cache_bytes(cache):
    return sum(t.nbytes for c in cache for t in (c.kv.keys, c.kv.values, c.kv.positions, c.state))


def test_unit_parity_and_size(events):
    # A-T D0 has the same initialization and no gain buffers. Remove the offset
    # requirement by using its blocks in an A-K forward.
    rng = torch.get_rng_state()
    reference = ToyModel("D0", "A-T")
    reference.task = "A-K"
    after_init = torch.get_rng_state()
    torch.set_rng_state(rng)
    model = ToyModel("D0")
    assert torch.equal(torch.get_rng_state(), after_init)
    assert model.state_dict().keys() - reference.state_dict().keys() == set(KEYS)
    assert sum(t.nbytes for t in model.buffers()) - sum(t.nbytes for t in reference.buffers()) == 8
    for name, param in reference.named_parameters():
        assert torch.equal(model.get_parameter(name), param)

    expected, old_cache = reference(**events)
    actual, cache = model(**events)
    assert torch.equal(actual, expected)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for name, param in reference.named_parameters():
        assert torch.equal(model.get_parameter(name).grad, param.grad)
    model.set_read_gains(GAINS, DIGEST)
    _, scaled_cache = model(**events)
    assert _cache_bytes(old_cache) == _cache_bytes(cache) == _cache_bytes(scaled_cache)


@pytest.mark.parametrize(
    "variant,permutation", [("A0", "P1"), ("D0", "P1"), ("D1", "P1"), ("D1", "P2")]
)
@torch.no_grad()
def test_gain_at_projected_read_only(variant, permutation, events):
    model = ToyModel(variant, permutation=permutation)
    for name in KEYS:
        gain = model.get_buffer(name)
        assert gain.ndim == 0 and gain.dtype == torch.float32 and gain.item() == 1
        assert not gain.requires_grad and name not in dict(model.named_parameters())
    model.set_read_gains(GAINS, DIGEST)
    raw, residuals, traces = [], [], []
    for block in model.blocks:
        block.memory.W_read_b.register_forward_hook(lambda m, args, out: raw.append(out.clone()))
        block.ff_norm.register_forward_pre_hook(lambda m, args: residuals.append(args[0]))
    model(**events, traces=traces)
    query = (events["kind"] == QUERY) & events["valid"]
    assert len(traces) == len(raw) == len(residuals) == 2
    for i, trace in enumerate(traces):
        gain = model.state_dict()[KEYS[i]]
        expected = torch.tensor(GAINS[i], dtype=torch.float32)
        assert torch.equal(gain.view(torch.int32), expected.view(torch.int32))
        assert raw[i].count_nonzero()
        assert torch.equal(trace.reads[query], raw[i] * expected)
        assert not trace.reads[~query].count_nonzero()
        assert torch.equal(residuals[i], trace.local + trace.reads)
    off = []
    model(**events, traces=off, memory_off=True)
    for before, after in zip(traces, off, strict=True):
        assert not after.reads.count_nonzero()
        assert torch.equal(before.states, after.states)
        assert torch.equal(before.writes, after.writes)


@pytest.mark.parametrize(
    "variant,task",
    [
        ("T0", "A-K"),
        ("T1", "A-K"),
        ("M0", "A-K"),
        ("M0-d", "A-K"),
        ("A0", "A-T"),
        ("D0", "A-T"),
    ],
)
def test_controls_have_no_gain(variant, task):
    model = ToyModel(variant, task)
    assert all(not hasattr(block, "read_gain") for block in model.blocks)
    assert set(KEYS).isdisjoint(model.state_dict())
    with pytest.raises(ValueError, match="A-K"):
        model.set_read_gains(GAINS, DIGEST)


def test_validate_pair_and_record_before_setting():
    model = ToyModel("D0")
    model.set_read_gains(GAINS, DIGEST.upper())
    invalid = [list(GAINS), (), (1.0,), (*GAINS, 1.0), (1, 2.0), (True, 1.0)]
    for gains in invalid + [(2.0, g) for g in (0.0, -1.0, float("nan"), float("inf"), 1e-60, 1e50)]:
        with pytest.raises(ValueError):
            model.set_read_gains(gains, "c" * 64)
    for digest in (None, b"a" * 64, "f" * 63, "g" * 64, "a" * 63 + "\n"):
        with pytest.raises(ValueError):
            model.set_read_gains((1.0, 1.0), digest)
    assert model.read_gain_record_sha256 == DIGEST
    assert torch.equal(torch.stack([b.read_gain for b in model.blocks]), torch.tensor(GAINS))


def _objects(digest=DIGEST):
    model = ToyModel("D0")
    if digest is not None:
        model.set_read_gains(GAINS, digest)
    opt = torch.optim.AdamW(model.parameters(), lr=PEAK_LR)
    return model, opt, make_scheduler(opt)


def _step(objects, events):
    model, opt, scheduler = objects
    opt.zero_grad()
    logits, _ = model(**events)
    logits.square().mean().backward()
    opt.step()
    scheduler.step()
    return logits.detach()


def test_exact_restart(events):
    original = _objects()
    _step(original, events)
    state = ResumeState("A-K", 42, 1)
    checkpoint = BytesIO()
    save_checkpoint(checkpoint, *original, state)
    rng = torch.get_rng_state()
    expected = _step(original, events)
    fresh = _objects()
    checkpoint.seek(0)
    assert load_checkpoint(checkpoint, *fresh) == state
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(_step(fresh, events), expected)
    torch.testing.assert_close(fresh[0].state_dict(), original[0].state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(fresh[1].state_dict(), original[1].state_dict(), rtol=0, atol=0)
    assert fresh[2].state_dict() == original[2].state_dict()


def _checkpoint(digest):
    buf = BytesIO()
    save_checkpoint(buf, *_objects(digest), ResumeState("A-K", 42))
    buf.seek(0)
    return torch.load(buf, weights_only=True)


def _serialize(saved):
    buf = BytesIO()
    torch.save(saved, buf)
    buf.seek(0)
    return buf


@pytest.mark.parametrize(
    "damage", ["digest", "unscaled", *KEYS, "missing", "extra", "dtype", "shape"]
)
def test_mismatch_rejected_before_mutation(damage):
    saved = _checkpoint(DIGEST)
    weights = saved["model"]
    if damage in KEYS:
        weights[damage].view(torch.int32).add_(1)
    elif damage == "missing":
        del weights[KEYS[1]]
    elif damage == "extra":
        weights["blocks.2.read_gain"] = weights[KEYS[0]]
    elif damage == "dtype":
        weights[KEYS[0]] = weights[KEYS[0]].double()
    elif damage == "shape":
        weights[KEYS[0]] = weights[KEYS[0]].reshape(1)
    digest = {"digest": "c" * 64, "unscaled": None}.get(damage, DIGEST)
    model, opt, scheduler = _objects(digest)
    before = {name: t.clone() for name, t in model.state_dict().items()}
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="read gain"):
        load_checkpoint(_serialize(saved), model, opt, scheduler)
    torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng)
    assert not opt.state and scheduler.last_epoch == 0


def test_v011_implicit_units_only():
    saved = _checkpoint(None)
    for key in KEYS:
        del saved["model"][key]
    with pytest.raises(ValueError, match="read gain"):
        load_checkpoint(_serialize(saved), *_objects(None))
    del saved["read_gain_record_sha256"]
    fresh = _objects(None)
    load_checkpoint(_serialize(saved), *fresh)
    assert all(b.read_gain.item() == 1 for b in fresh[0].blocks)
    assert torch.equal(fresh[0].key.weight, saved["model"]["key.weight"])
    with pytest.raises(ValueError, match="read gain"):
        load_checkpoint(_serialize(saved), *_objects())
