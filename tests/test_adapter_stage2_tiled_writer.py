"""CPU-only synthetic tests for fixed operation shapes and fail-closed gates."""

from copy import deepcopy
from time import monotonic

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from test_adapter_stage2_batched_writer import fixture, sample

from slrn.adapter.lm_read.inputs import receipt
from slrn.adapter.stage0 import save, sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_batched_writer import inputs, measure
from slrn.adapter.stage2_batched_writer.writer import Layout, Record
from slrn.adapter.stage2_composition.experiment import fingerprint
from slrn.adapter.stage2_independent_writer.inference import write_alone
from slrn.adapter.stage2_joint_readout.seals import atomic
from slrn.adapter.stage2_single_fact.inference import bits, store
from slrn.adapter.stage2_tiled_writer import experiment as ex
from slrn.adapter.stage2_tiled_writer import runner, screen, strict, tiles


@pytest.mark.parametrize("size", [256, 512])
def test_exact_and_partial_shapes(monkeypatch, size):
    torch.manual_seed(9)
    original = torch.nn.functional.linear
    seen = []

    def record(x, weight, bias):
        seen.append(x.clone())
        return original(x, weight, bias)

    monkeypatch.setattr(torch.nn.functional, "linear", record)
    w = torch.randn(11, 7)
    bias = torch.randn(11)
    for count in (1, size - 1, size, size + 1, 2 * size, 2 * size + 17):
        x = torch.randn(7, count).T
        seen.clear()
        ledger = tiles.Ledger()
        y = tiles.tiled(x, w, bias, size, ledger, "test")
        assert all(m.shape == (size, 7) and m.is_contiguous() for m in seen)
        mat = torch.cat(seen)
        assert torch.equal(mat[:count], x) and not mat[count:].count_nonzero()
        assert y.is_contiguous() and y.untyped_storage().nbytes() == y.nbytes
        torch.testing.assert_close(y, original(x, w, bias), atol=2e-6, rtol=1e-5)
        (op,) = ledger.drain()
        assert op["unused"] == (-count) % size and op["tiles"] == len(seen)


def test_reference_isolation_ragged_and_edits(monkeypatch):
    base, rs, probes = fixture()
    old = base.model.model.layers[0].self_attn.q_proj
    w = tiles.TiledWriter(base.model, base.head, probes, base.layout)
    new = w.encoder.model.model.layers[0].self_attn.q_proj
    assert old is base.model.model.layers[0].self_attn.q_proj
    assert new is not old and new.weight is old.weight
    groups = [((rs + rs)[:n], 560 + i) for i, n in enumerate([1, 3, 7, 16, 17])]
    banks = w.write_batch(groups)
    assert [len(b.keys) for b in banks] == [1, 3, 7, 16, 17]
    assert len({b.values.data_ptr() for b in banks}) == 5
    log = w.ledger.drain()
    tiles.accounting(log, 3, {"key": [[44, 5]], "value": [[44, 6]]})
    with pytest.raises(ValueError):
        tiles.accounting(log[:-1], 3)
    for b, (records, start) in zip(banks, groups, strict=True):
        w.check_bank(b)
        single = w.write_many(records, start)
        assert torch.equal(single.keys, b.keys) and torch.equal(single.values, b.values)
    b = banks[3]
    before = b.copy()
    for i in [-1, 16, True]:
        with pytest.raises(ValueError):
            w.replace(b, i, rs[0])
    with pytest.raises(ValueError):
        w.write_many([], 560)
    with pytest.raises(ValueError):
        w.replace(b, 5, Record((), 21))
    with monkeypatch.context() as m:
        m.setattr(w, "write", lambda *a: (b.keys[1], torch.full_like(b.values[1], float("nan"))))
        with pytest.raises(ValueError):
            w.replace(b, 5, rs[1])
    assert torch.equal(b.keys, before.keys) and torch.equal(b.values, before.values)
    w.replace(b, 5, w.layout.changed(rs[5]))
    assert (b.values != before.values).any(-1).nonzero().tolist() == [[5]]
    assert torch.equal(b.keys, before.keys)


def test_timed_calls_and_strict_controls():
    base, rs, pr = fixture()
    w = tiles.TiledWriter(base.model, base.head, pr, base.layout)
    b = sample(base, rs)
    banks, outputs, costs = measure.pair(w, b, 0)
    assert costs["reference"]["calls"] == [[256, 5]] + [[16, 12]] * 16
    assert costs["candidate"]["calls"] == [[256, 5], [256, 6]]
    strict.workload(w.layout, b, True, 3, w.ledger.drain())
    rows = ex.bw.capture(w, b, banks, outputs, True)
    strict.workload(w.layout, b, True, 3, w.ledger.drain(), True)
    assert ex.bw.audit(rows, b.archive)[1]["reference_ok"]
    checks = strict.check_bits(rows, b.groups, w.layout, True, {})
    # The tiny SDPA fixture can drift for 3 vs 5 tokens. Independently count
    # every unequal row and require the strict decision to reject any drift.
    for field in ("key", "value"):
        mismatch = (rows["candidate/" + field] != rows["single/" + field]).any(-1).ravel()
        assert checks["single/" + field] == {
            "rows": 256,
            "mismatches": int(mismatch.sum()),
            "first": int(mismatch.argmax()) if mismatch.any() else None,
        }
    exact = not any(c["mismatches"] for c in checks.values())
    assert ex.decision("pass", exact)["parity"] == exact
    # The 17-row bank also compares padded records with fresh singleton writes.
    # Flip a matching row so the probe can neither mask nor repair existing drift.
    wide = rows["wide/key"]
    baseline = (wide != rows["wide_single/key"]).any(-1)
    assert checks["wide_single/key"] == {
        "rows": 17,
        "mismatches": int(baseline.sum()),
        "first": int(baseline.argmax()) if baseline.any() else None,
    }
    probe = int(np.flatnonzero(~baseline)[0])
    wide[probe, 0] ^= 1
    for name in ("write/key", "ragged/value", "reverse/key", "replace/key"):
        rows[name].reshape(-1, w.width)[8 if name == "replace/key" else 0, 0] ^= 1
    changed = strict.check_bits(rows, b.groups, w.layout, True, {})
    assert changed["wide_single/key"]["mismatches"] == int(baseline.sum()) + 1
    expected = baseline.copy()
    expected[probe] = True
    np.testing.assert_array_equal((wide != rows["wide_single/key"]).any(-1), expected)
    for name in ("write/key", "ragged/value", "reverse/key", "replace_original/key"):
        assert changed[name]["mismatches"] == 1


@torch.no_grad()
def synthetic():
    base, _, pr = fixture()
    base.model.config.max_position_embeddings = 2048
    head = base.head
    head.value = torch.nn.Linear(32, 128).eval().requires_grad_(False)
    pr["address"]["query"] = torch.randn(128, 32)
    pr["COMMON"]["v_mean"] = torch.randn(128)
    layout = Layout((15,) * 12, (1, 3), 7, base.layout.labels)
    w = tiles.TiledWriter(base.model, head, pr, layout)
    rs = [Record((i + 1,) * 22, 20 + i) for i in range(16)]
    groups = [(list(rs), 773 + i) for i in range(16)]
    groups[1][0][0] = Record((1,) * 23, 20)
    width = 38
    padded = measure.reference_layout(w, groups, width)
    k = measure.reference_keys(w, groups).reshape(16, 16, -1)
    v = write_alone(w.model, w.head, w.mean, *padded)
    q = k[:, ::2].float()
    dots = q @ k.float().mT
    chosen = dots.argmax(2)
    a = {
        "index": np.arange(1, 17),
        "keys": bits(k),
        "I/bank": bits(v),
        "query": store(q),
        "dots": store(dots),
        "selected": store(chosen),
        "target": store(chosen),
        "I/signal": store(v[torch.arange(16)[:, None], chosen].float()),
    }
    a.update(
        {"I/" + s: store(t) for s, t in zip(("ids", "positions", "slots"), padded, strict=True)}
    )
    return w, inputs.Batch(groups, width, a), pr


def test_screen_lengths_and_attention():
    w, b, _ = synthetic()
    rows = {}
    logs = {}
    for arm in screen.SIZES:
        rows[arm] = {}
        screen.capture(w, b, arm, rows[arm])
        logs[arm] = w.ledger.drain()
    info = screen.evaluate(rows, logs, b, w.layout, 3)
    assert info["passed"] and info["widths"] == screen.WIDTHS
    assert info["attention"]["bank_vs_write"]["equal_widths"]
    assert not info["attention"]["bulk_vs_write"]["equal_widths"]
    rows["bulk"]["key/L0/attention_in"][0, 0] ^= 1
    rows["write"]["key"][0, 0] ^= 1
    result = screen.evaluate(rows, logs, b, w.layout, 3)
    assert result["passed"] and result["numerical_ok"] and not result["exact_ok"]
    summary = {"rows": {}, "mismatches": {}, "failures": []}
    ex.include_screen(summary, result)
    assert summary["mismatches"]["initial/bank_vs_write/key"] == 1
    assert ex.decision("pass", not summary["failures"])["status"] == "fail"

    assert result["attention"]["bulk_vs_write"]["key"]["prefix_first_attention_input_change"] == 0
    assert (
        result["attention"]["bulk_vs_write"]["key"]["gathered_first_attention_input_change"] is None
    )
    wrong = deepcopy(logs)
    wrong["bank"][0]["tile"] = 1
    with pytest.raises(ValueError):
        screen.evaluate(rows, wrong, b, w.layout, 3)


def test_red_screen_is_sealed_without_measurements(tmp_path, monkeypatch):
    w, b, pr = synthetic()
    save(tmp_path / "plan.json", {"synthetic": True})
    monkeypatch.setattr(ex, "read_batch", lambda *args: b)
    monkeypatch.setattr(ex, "comparison", lambda *args: pytest.fail("ran after failure"))
    original = w.write

    def drift(r, s):
        k, v = original(r, s)
        k.neg_()
        return k, v

    monkeypatch.setattr(w, "write", drift)
    state = fingerprint(w.model, {"head": w.head}, pr)[1]
    deadline = monotonic() + 600
    result = ex.run(w, {"iw1": None}, pr, tmp_path, Progress(tmp_path), deadline, {}, state, 3)
    assert result["status"] == "fail" and not result["parity"] and result["entries"] == 0
    assert result["gate3"] == result["gate4"] == "not_run"
    assert not list(tmp_path.glob("*-time.json"))
    atomic(tmp_path / "result.json", result)
    runner.finish(tmp_path, deadline, 0)
    report, _ = receipt(tmp_path, sha(tmp_path / "report.json"))
    assert not report["screen"]["passed"] and report["bw1_status"] == "fail"


def test_numerical_pass_does_not_waive_exact_failure():
    assert ex.decision("pass", False) == {
        "status": "fail",
        "parity": False,
        "gate3": "pass",
        "gate4": "fail",
    }
    assert ex.decision("fail", True)["status"] == "fail"
    assert ex.decision("inconclusive", True)["status"] == "inconclusive"
    assert ex.decision("pass", True)["parity"]
