"""Synthetic CPU controls for the fixed-load writer comparison."""

from dataclasses import replace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from test_adapter_stage2_single_fact import TOKENS, fixture
from test_adapter_stage2_value_position import harness as base_harness

from slrn.adapter.stage2_h2.bridge import Relative
from slrn.adapter.stage2_writer_position import audit, inputs, metrics
from slrn.adapter.stage2_writer_position import inference as inf


def harness():
    model, head, probes, readers = base_harness()
    readers["H"] = Relative(model, 0.53).eval().requires_grad_(False)
    return model, head, probes, readers


def synthetic():
    group, _ = fixture(16)
    meta = []
    for item in group:
        c = item.case
        short = c.row
        long = [9] * 192
        slots = tuple(4 * j + 3 for j in range(16))
        offset = 0
        for j in range(16):
            begin = 3 * j
            if j == 0:
                long[0] = short.original[0]
                offset = 1
            else:
                offset = 0
            long[12 * j + 9 + offset : 12 * j + 12] = short.original[begin + offset : begin + 3]
        large = replace(short, original=tuple(long), writes=tuple(range(1, 192, 3)))
        pos = inputs.align(short, large, slots, 1)
        meta.append(
            {
                "index": c.index,
                "short": short.original,
                "long": large.original,
                "header": 1,
                "slots": slots,
                "positions": pos,
                "slots16": short.writes,
                "slots64": [large.writes[j] for j in slots],
                "gold": [TOKENS[t] for t in short.targets],
                "suffixes": short.suffixes,
                "16": {"target": c.history.queries},
                "64": {"target": [slots[j] for j in c.history.queries]},
            }
        )
    return group, meta


def test_placement_and_causality():
    group, meta = synthetic()
    a, b, c, d = [inf.layout(meta, k, "cpu") for k in inf.CELLS]
    assert torch.equal(a[0], b[0]) and torch.equal(b[0], c[0])
    assert (b[1] - a[1] == 144).all()
    assert torch.equal(c[1].gather(1, c[2]), d[2])
    assert torch.equal(c[0][0, :48], d[0][0, c[1][0, :48]])
    short = group[0].case.row
    long = replace(short, original=tuple(meta[0]["long"]), writes=tuple(range(1, 192, 3)))
    with pytest.raises(ValueError, match="alignment"):
        inputs.align(short, long, (2, *meta[0]["slots"][1:]), 1)
    model, head, probes, _ = harness()
    args = (model, head, probes["COMMON"]["v_mean"])
    before = inf.write(*args, *d)
    d[0][:, 105:] = 11
    after = inf.write(*args, *d)
    assert torch.equal(before[:, :8], after[:, :8]) and not torch.equal(before[:, 9:], after[:, 9:])


def test_same_store_and_input_checks():
    group, meta = synthetic()
    args = harness()
    row = inf.evaluate(*args, group, torch.tensor(TOKENS), meta)
    audit.validate(row, meta)
    controls = inf.controls(*args, group, row)
    assert controls["L"] == controls["H"] == controls["KV"]
    for key in ("C/positions", "D/bank", "A/H/input", "B/KV/prefix", "selected", "question/ids"):
        wrong = row[key].copy()
        wrong += 1
        with pytest.raises(ValueError):
            audit.validate({**row, key: wrong}, meta)
    r = metrics.recount(row, draws=100)
    assert r["address"]["total"] == 128
    for reader in inf.SITES:
        report = r["results"]["all"][reader]["hit_pp"]
        assert sum("adjusted" in v for v in report.values()) == 7
        assert report["T"]["mean"] == report["P"]["mean"] + report["X"]["mean"]
        assert report["P"]["mean"] == report["U"]["mean"] + report["S"]["mean"]
    assert "L_minus_H" in r["results"]["all"] and "L_minus_KV" in r["results"]["all"]


def test_adjustment_and_decision():
    n = 256
    w = metrics.weights(n, 3001)
    idx = np.random.default_rng(111).integers(0, n, (3001, n), dtype=np.int32)
    assert np.array_equal(w @ np.arange(n), idx.sum(1))
    rows = {k: {"adjusted": [1, 2]} for k in metrics.FAMILY}
    assert metrics.decide(rows, True)["larger"] == "added_context"
    assert metrics.decide(rows, False)["larger"] == "withheld_wrong_slot"
    rows["X-P"]["adjusted"] = [-2, -1]
    assert metrics.decide(rows, True)["larger"] == "position_geometry"
    rows["X-P"]["adjusted"] = [-2, 0]
    assert metrics.decide(rows, True)["larger"] == "unresolved"
    rows["T"]["adjusted"] = [0, 3]
    assert metrics.decide(rows, True)["larger"] == "loss_not_replicated"
