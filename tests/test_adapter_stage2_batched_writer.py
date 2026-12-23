"""Small random CPU fixtures only. No real histories or fitted matrices."""

from dataclasses import replace
from time import monotonic

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from test_adapter_stage2_independent_writer import harness

from slrn.adapter.stage2_batched_writer import (
    Record,
    Writer,
    audit,
    experiment,
    inputs,
    measure,
    runner,
)
from slrn.adapter.stage2_batched_writer.writer import Layout
from slrn.adapter.stage2_independent_writer.inference import write_alone
from slrn.adapter.stage2_single_fact.inference import bits, store


def fixture():
    model, head, probes, _ = harness()
    w = Writer(model, head, probes, Layout((15,), (1, 3), 7, tuple(range(20, 532))))
    rows = [Record((i + 1,) + (8,) * (i % 3), 20 + i) for i in range(16)]
    return w, rows, probes


@torch.no_grad()
def sample(w, records):
    groups = [(records, 560 + i) for i in range(16)]
    width = 12
    layout = measure.reference_layout(w, groups, width)
    k = measure.reference_keys(w, groups).reshape(16, 16, -1)
    v = write_alone(w.model, w.head, w.mean, *layout)
    query = k[:, ::2].float()
    dots = query @ k.float().mT
    chosen = dots.argmax(2)
    a = {
        "index": np.arange(16),
        "keys": bits(k),
        "I/bank": bits(v),
        "query": store(query),
        "dots": store(dots),
        "selected": store(chosen),
        "target": store(chosen),
        "I/signal": store(v[torch.arange(16)[:, None], chosen].float()),
    }
    a.update(
        {"I/" + s: store(t) for s, t in zip(("ids", "positions", "slots"), layout, strict=True)}
    )
    return inputs.Batch(groups, width, a)


def test_ragged_offsets_ownership_and_inputs():
    w, rs, _ = fixture()
    calls = []

    def capture(module, args):
        calls.append(args[0].clone())

    handle = w.model.model.embed_tokens.register_forward_pre_hook(capture)
    groups = [((rs + rs)[:n], 501 + n) for n in (1, 3, 16, 17)]
    banks = w.write_batch(groups)
    handle.remove()
    assert [list(t.shape) for t in calls] == [[37, 5], [37, 6]]
    at = 0
    for bank, (records, start) in zip(banks, groups, strict=True):
        w.check_bank(bank)
        assert bank.start == start and len(bank.keys) == len(records)
        assert bank.values.untyped_storage().nbytes() == len(records) * w.width * 2
        for r in records:
            for t, seq in zip(calls, (w.layout.key(r), w.layout.value(r)), strict=True):
                assert t[at].tolist() == [*seq, *([0] * (t.shape[1] - len(seq)))]
            at += 1
        single = w.write_many(records, start)
        for x, y in [(single.values, bank.values), (single.keys, bank.keys)]:
            assert not audit.errors(bits(x), bits(y))["failed"].any()
    assert len({b.keys.data_ptr() for b in banks}) == len(groups)


def test_edit_changes_only_one_input_row():
    w, rs, _ = fixture()
    seen = []
    handle = w.model.model.embed_tokens.register_forward_pre_hook(
        lambda module, args: seen.append(args[0].clone())
    )
    try:
        w.write_many(rs, 560)
        rs[7] = w.layout.changed(rs[7])
        w.write_many(rs, 560)
    finally:
        handle.remove()
    key, value, new_key, new_value = seen
    assert torch.equal(key, new_key)
    assert (value != new_value).nonzero().tolist() == [[7, len(w.layout.value(rs[7])) - 2]]


def test_replace_validates_before_mutation(monkeypatch):
    w, rs, _ = fixture()
    b = w.write_many(rs, 560)
    before = b.copy()
    for index in (-1, 16, True, 0.5):
        with pytest.raises(ValueError):
            w.replace(b, index, rs[0])
    for r in (Record((), 21), Record((-1,), 21), Record((1,), -1), None):
        with pytest.raises(ValueError):
            w.replace(b, 0, r)
    for invalid in [
        replace(b, keys=b.keys[:1]),
        replace(b, keys=b.values),
        replace(b, values=b.values.float()),
    ]:
        with pytest.raises(ValueError):
            w.replace(invalid, 0, rs[0])
    with pytest.raises(ValueError):
        w.write_many([], 560)
    with pytest.raises(ValueError):
        w.write_batch([])
    with monkeypatch.context() as m:
        m.setattr(w, "write", lambda *a: (b.keys[1], torch.full_like(b.values[1], float("nan"))))
        with pytest.raises(ValueError):
            w.replace(b, 0, rs[1])
    assert torch.equal(b.keys, before.keys) and torch.equal(b.values, before.values)
    ptr = b.values.data_ptr()
    change = w.layout.changed(rs[5])
    assert w.replace(b, 5, change) is b and b.values.data_ptr() == ptr
    assert (b.values != before.values).any(-1).nonzero().tolist() == [[5]]
    assert torch.equal(b.keys, before.keys)
    assert torch.equal(w.write(change, 560)[1], b.values[5])


def test_row_limits_and_bitwise():
    r = torch.ones((2, 128), dtype=torch.bfloat16)
    c = r.clone()
    c[0, 0] = 1.0078125
    info = audit.describe(audit.errors(bits(r), bits(c)))
    assert not info["bitwise"] and info["failures"] == 0 and info["unequal_rows"] == 1
    c[1, 5] = 1.03125
    assert audit.errors(bits(r), bits(c))["failed"].tolist() == [False, True]
    c[1].zero_()
    with pytest.raises(ValueError):
        audit.errors(bits(r), bits(c))


def test_lookups_and_control_drift():
    w, rs, _ = fixture()
    b = sample(w, rs)
    banks, outputs, times = measure.pair(w, b, 1)
    assert times["order"] == ["candidate", "reference"]
    assert times["reference"]["calls"] == [[256, 5]] + [[16, 12]] * 16
    assert times["candidate"]["calls"] == [[256, 5], [256, 6]]
    assert times["replace"]["calls"] == [[1, 5], [1, 6]]
    rows = experiment.capture(w, b, banks, outputs, True)
    _, checks = audit.audit(rows, b.archive)
    assert checks["reference_ok"] and checks["candidate_ok"], checks
    bad = rows["candidate/value"].copy()
    bad[np.arange(16), rows["candidate/selected"][:, 0], 0] ^= 1
    with pytest.raises(ValueError, match="binding"):
        audit.audit({**rows, "candidate/value": bad}, b.archive)
    drift = rows["replace/value"].copy()
    drift[0, 0] ^= 1
    assert not audit.audit({**rows, "replace/value": drift}, b.archive)[1]["candidate_ok"]
    wrong = b.archive["keys"].copy()
    wrong[0, 0, 0] ^= 1
    assert not audit.audit(rows, {**b.archive, "keys": wrong})[1]["reference_ok"]


def test_tie_set_disagreement_even_with_same_first_max():
    rows = {"query": np.array([[[1.0, 0.0]]], dtype=np.float32), "target": np.array([[0]])}
    for name, x in (("reference", 0.0), ("candidate", 1.0)):
        k = torch.tensor([[[1.0, 0.0], [x, 1.0]]], dtype=torch.bfloat16)
        rows[name + "/key"] = rows[name + "/value"] = bits(k)
        rows[name + "/signal"] = bits(k[:, :1])
        rows[name + "/selected"] = np.array([[0]])
        rows[name + "/dots"] = np.array([[[1.0, x]]], dtype=np.float32)
    info = audit.retrieval(rows, "candidate")
    assert info["disagreements"] == 0 and info["tie_set_changes"] == 1


def test_interrupted_after_violation(tmp_path):
    (tmp_path / "iw1-3.json").write_text('{"checks":{"reference_ok":true,"candidate_ok":false}}')
    result = runner.interruption(tmp_path, monotonic() + 500, 1, TimeoutError())
    assert result["failed_batches"] == ["iw1-3.json"] and not result["parity"]
