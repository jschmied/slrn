"""Independent whole-forward controls on handcrafted A-K histories."""

from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn.functional import cross_entropy

from eval import d0_followup_replay as replay
from eval.d0_diagnostic import _fixture
from slrn import gain
from slrn.model import QUERY, ToyModel
from slrn.scan_ref import scan

TESTS = ("A", "B", "C")


@pytest.fixture
def model():
    torch.manual_seed(21)
    model = ToyModel("D0").eval()
    gain.install(model, gain.settings("D0", init_seed=21, data_seed=22))
    return model


@pytest.fixture
def cases():
    return [_fixture(0), _fixture(3)]


def _length(x):
    return x.double().square().sum(-1).sqrt()


def _scale(x, length):
    return (x.double() * (length / _length(x))[:, None]).float()


def _inject(block, first, vector):
    read, gain = block.memory.read, block.read_gain

    def replacement(*args):
        output = read(*args) * gain
        output[first] = vector
        return output

    stack = ExitStack()
    stack.enter_context(patch.object(block.memory, "read", replacement))
    stack.enter_context(patch.object(block, "read_gain", torch.ones_like(gain)))
    return stack


def _forward(model, cases, isolated=False, change=None, vectors=None):
    """Run all tokens and both blocks, changing only the designated operation."""
    samples = [c.sample for c in cases]
    inputs = {k: torch.stack([s.public()[k] for s in samples]) for k in samples[0].public()}
    query = inputs["kind"] == QUERY
    first = (query.cumsum(1) == 1)[query]
    iq = (torch.arange(len(cases)), query.long().argmax(1))

    def restrict(block, args):
        mask = torch.zeros_like(args[2])
        for i, sample in enumerate(samples):
            mask[i, sample.queries[0].write_position] = True
        return (*args[:2], mask, *args[3:])

    traces, attention = [], []
    with ExitStack() as stack:
        stack.enter_context(
            model.blocks[1].attention.register_forward_hook(
                lambda module, args, out: attention.append(out[0][iq])
            )
        )
        for i, block in enumerate(model.blocks):
            if isolated:
                stack.enter_context(block.register_forward_pre_hook(restrict))
            if change == "A":
                stack.enter_context(
                    patch.object(block.memory, "a", torch.ones_like(block.memory.a))
                )
            if change == "B":
                gate = block.memory.W_gate
                stack.enter_context(
                    patch.object(gate, "weight", torch.nn.Parameter(torch.zeros_like(gate.weight)))
                )
            if vectors is not None:
                stack.enter_context(_inject(block, first, vectors[i]))
        logits, _ = model(**inputs, traces=traces)
    return logits[iq], [t.reads[iq] for t in traces], attention[0]


def _capture(monkeypatch):
    downstream = replay._downstream
    calls = []

    def capture(*args):
        calls.append({})
        for name, logits in downstream(*args):
            calls[-1][name] = logits.clone(), args[3][name]
            yield name, logits

    monkeypatch.setattr(replay, "_downstream", capture)
    return calls


@pytest.mark.parametrize("straddle", ["intact", "target_only"])
@torch.no_grad()
def test_full_forward_parity(model, cases, monkeypatch, straddle):
    # Straddle the cap in one actual batch without changing its calibrated gains.
    _, (first, _), _ = _forward(model, cases, straddle == "target_only")
    model.blocks[0].memory.W_read_b.weight.mul_(6 / _length(first).mean())
    calls = _capture(monkeypatch)
    rows = replay.replay_batch(model, cases, TESTS)
    assert [r["case_id"] for r in rows] == [c.case_id for c in cases]
    assert [r["lag"] for r in rows] == [c.sample.queries[0].lag for c in cases]
    labels = torch.stack([c.sample.targets[c.sample.queries[0].position] for c in cases])
    assert len(calls) == 2
    for cached, condition in zip(calls, ("intact", "target_only"), strict=True):
        isolated = condition == "target_only"
        logits, native, attention = _forward(model, cases, isolated)
        _, undamped, _ = _forward(model, cases, isolated, "A")
        _, uniform, _ = _forward(model, cases, isolated, "B")
        a = [_scale(r, _length(u)) for r, u in zip(native, undamped, strict=True)]
        b = [_scale(v, _length(r)) for r, v in zip(native, uniform, strict=True)]
        c = [_scale(native[0], _length(native[0]).clamp_max(6)), native[1]]
        if condition == straddle:
            assert (_length(native[0]) > 6).sum() == 1
        if not isolated:
            assert [r["prediction"] for r in rows] == logits.argmax(1).tolist()
        for name, reads in (("native", native), ("A", a), ("B", b), ("C", c)):
            reference, actual, attended = _forward(model, cases, isolated, vectors=reads)
            if name == "C" and condition == straddle:
                assert not torch.equal(attended, attention)
                assert torch.equal(actual[1], native[1])
            if name in cached:
                got, pair = cached[name]
                torch.testing.assert_close(got, reference, atol=2e-5, rtol=2e-5)
                for x, y in zip(pair, reads, strict=True):
                    torch.testing.assert_close(x, y, atol=2e-5, rtol=2e-5)
            else:
                assert name == "C" and (_length(native[0]) <= 6).all()
            loss = cross_entropy(reference, labels, reduction="none")
            for i, row in enumerate(rows):
                arm = row[name]
                assert arm[condition] == pytest.approx(loss[i].item(), abs=2e-5)
                assert arm[f"{condition}_correct"] == int(reference[i].argmax() == labels[i])
                assert arm[f"{condition}_norms"] == pytest.approx(
                    [_length(x)[i].item() for x in reads], rel=2e-5
                )
                if name == "C" and _length(native[0])[i] <= 6:
                    assert arm[condition] == row["native"][condition]


def test_two_write_unit_scan_and_fp32_order():
    writes = torch.zeros(2, 8, 16, 8, 2)
    writes[0, 0], writes[0, 5] = 0.125, -0.5
    writes[1, 1], writes[1, 4] = -0.25, 0.125
    mask = writes.flatten(2).ne(0).any(2)
    valid = torch.ones_like(mask)
    expected = scan(lambda x: x, torch.zeros_like(writes[:, 0]), writes, valid, ~valid)
    assert torch.equal(replay._sum_writes(writes, mask), expected[:, -1])
    writes[0, 0], writes[0, 3], writes[0, 5] = 1, 2**-26, -1
    assert replay._sum_writes(writes[:1], writes[:1].flatten(2).ne(0).any(2)).count_nonzero() == 0


def test_cap_piecewise():
    x = torch.tensor([[0.0, 0.0], [3.0, 4.0], [0.0, -6.0], [-8.0, 6.0]])
    changed, active = replay._cap(x)
    assert active.tolist() == [False, False, False, True]
    assert torch.equal(changed[:3], x[:3])
    torch.testing.assert_close(changed[3], torch.tensor([-4.8, 3.6]), atol=0, rtol=0)


def test_device_metrics():
    with FakeTensorMode():
        reads = tuple(torch.empty(32, 256, device="cuda:0") for _ in range(2))
        losses = torch.empty(32, 1, device="cpu")
        columns = torch.cat((losses, replay._norms(reads)), 1)
        assert columns.shape == (32, 3) and columns.is_cpu and columns.dtype == torch.float64


@torch.no_grad()
def test_identities_and_inactive_cap(model, cases, monkeypatch):
    for block in model.blocks:
        block.memory.a.fill_(1)
        block.memory.W_gate.weight.zero_()
        block.memory.W_read_b.weight.mul_(0.01)
    calls = _capture(monkeypatch)
    rows = replay.replay_batch(model, cases, TESTS)
    for cached in calls:
        assert set(cached) == {"native", "A", "B"}
        for change in ("A", "B"):
            torch.testing.assert_close(cached[change], cached["native"], atol=2e-5, rtol=2e-5)
    assert all(r["native"] == r["C"] for r in rows)


@torch.no_grad()
def test_private_annotations_never_enter_intact_logits(model, monkeypatch):
    # Two writes have the same key. Change the private choice, lag and label only.
    case = _fixture(0)
    s = case.sample
    s.key[1] = s.key[0]
    q = replace(s.queries[0], write_position=1, intervening_writes=14)
    labels = s.targets.clone()
    labels[q.position] = s.value[1]
    other = replace(case, sample=replace(s, queries=(q, *s.queries[1:]), targets=labels))
    model.blocks[0].memory.W_read_b.weight.mul_(10)
    calls = _capture(monkeypatch)
    for c in (case, other):
        replay.replay_batch(model, [c], TESTS)
    for name in ("native", *TESTS):
        assert torch.equal(calls[0][name][0], calls[2][name][0])
    assert not torch.equal(calls[1]["native"][0], calls[3]["native"][0])


@torch.no_grad()
def test_zero_guard_and_selected_tests(model, cases):
    model.blocks[0].memory.W_read_b.weight.zero_()
    rows = replay.replay_batch(model, cases, ("C",))
    for row in rows:
        assert row["native"] == row["C"]
        assert row["C"]["intact_norms"][0] == 0
        assert "A" not in row and "B" not in row
    for name in ("A", "B"):
        with pytest.raises(ValueError, match="invalid norm"):
            replay.replay_batch(model, cases, (name,))


def test_bad_mask_and_gain(model, cases, monkeypatch):
    monkeypatch.setattr(replay, "target_only_writes", lambda *args: ExitStack())
    with pytest.raises(ValueError, match="write mask"):
        replay.replay_batch(model, cases, TESTS)
    assert not any(b._forward_pre_hooks for b in model.blocks)
    model.blocks[1].read_gain.fill_(1)
    with pytest.raises(ValueError, match="gain buffers"):
        replay.replay_batch(model, cases, TESTS)


def test_native_receipts_checked_before_changes(model, cases, monkeypatch):
    rows = replay.replay_batch(model, cases, ("B",))
    saved = {"earlier": {}}
    for r in rows:
        saved[r["case_id"]] = {
            "query_metadata": [
                {
                    "prediction": r["prediction"],
                    "nll": r["native"]["intact"],
                    "target_only_nll": r["native"]["target_only"],
                }
            ]
        }
    assert replay.replay_batch(model, cases, ("B",), saved) == rows
    monkeypatch.setattr(replay, "inspect_block", lambda *args: pytest.fail("late check"))
    with pytest.raises(ValueError, match="case"):
        replay.replay_batch(model, cases[::-1], TESTS, saved)
    first = saved[cases[0].case_id]["query_metadata"][0]
    for field in ("prediction", "nll", "target_only_nll"):
        with (
            patch.dict(first, {field: first[field] + 1}),
            pytest.raises(ValueError, match=cases[0].case_id),
        ):
            replay.replay_batch(model, cases, TESTS, saved)


def test_identity_reinsertion_is_checked(model, cases, monkeypatch):
    downstream = replay._downstream

    def drift(*args):
        for name, logits in downstream(*args):
            if name == "native":
                logits[0, 0] += 1
            yield name, logits

    monkeypatch.setattr(replay, "_downstream", drift)
    with pytest.raises(ValueError, match="intact reinserted logits"):
        replay.replay_batch(model, cases, ("A",))


@pytest.mark.parametrize("tests", [(), ("B", "A"), ("C", "C"), ("D",), ["A"]])
def test_reject_bad_test_selection(model, cases, tests):
    with pytest.raises(ValueError, match="tuple"):
        replay.replay_batch(model, cases, tests)
