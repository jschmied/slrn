"""Synthetic CPU controls for independent and contextual writes."""

from dataclasses import replace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from test_adapter_stage2_writer_position import TOKENS, harness
from test_adapter_stage2_writer_position import synthetic as parent

from slrn.adapter.stage2_independent_writer import audit, inputs, metrics
from slrn.adapter.stage2_independent_writer import inference as inf


def synthetic():
    group, meta = parent()
    # Add a common header to the tiny three-token records.
    for i, (item, x) in enumerate(zip(group, meta, strict=True)):
        row = item.case.row
        shift = lambda seq: tuple(j + 1 for j in seq)
        short = (15, *row.original)
        long = [9] * 193
        long[0] = 15
        for j in range(16):
            long[12 * j + 10 : 12 * j + 13] = row.original[j * 3 : j * 3 + 3]
        row = replace(row, original=short, edited=(15, *row.edited), writes=shift(row.writes))
        group[i] = replace(
            item,
            case=replace(item.case, row=row),
            writer=replace(item.writer, start=item.writer.start + 1),
        )
        x.update(
            short=short,
            long=long,
            slots16=row.writes,
            slots64=shift(x["slots64"]),
            positions=(0, *(12 * j + 10 + k for j in range(16) for k in range(3))),
            stem_lengths=[1] * 16,
        )
        x["independent"] = [inputs.extract(x, j, 1) for j in range(16)]
    return group, meta


def test_record_boundaries_and_isolation():
    _, meta = synthetic()
    x = meta[0]
    with pytest.raises(ValueError, match="boundary"):
        inputs.extract(x, 0, 2)
    with pytest.raises(ValueError, match="drift"):
        inputs.extract(x, 1, 2)
    model, head, probes, _ = harness()
    args = (model, head, probes["COMMON"]["v_mean"])
    before = inf.isolated_layout(meta, "cpu")
    bank = inf.write_alone(*args, *before)
    assert torch.equal(bank, inf.write_alone(*args, *before, reverse=True))
    j = 5
    short = list(x["short"])
    old = short[x["slots16"][j]]
    short[x["slots16"][j]] = 20 if old != 20 else 21
    x["short"] = short
    with pytest.raises(ValueError, match="drift"):
        inputs.extract(x, j, 1)
    x["long"][x["slots64"][j]] = short[x["slots16"][j]]
    x["independent"] = [inputs.extract(x, k, 1) for k in range(16)]
    after = inf.isolated_layout(meta, "cpu")
    assert (before[0] != after[0]).nonzero().tolist() == [[0, j, 2]]
    changed = inf.write_alone(*args, *after)
    assert (changed != bank).any(-1).nonzero().tolist() == [[0, j]]


def test_bindings_and_wrong_lookup():
    group, meta = synthetic()
    args = harness()
    row = inf.evaluate(*args, group, torch.tensor(TOKENS), meta)
    audit.validate(row, meta)
    checks = inf.controls(*args, group, row)
    assert checks["L"] == checks["H"] == checks["KV"]
    assert np.array_equal(row["A/bank"][:, 0], row["I/bank"][:, 0])
    for key in (
        "I/positions",
        "I/ids",
        "I/bank",
        "I/signal",
        "A/H/input",
        "D/KV/prefix",
        "selected",
        "question/ids",
    ):
        bad = row[key].copy()
        bad.flat[0] += 1
        with pytest.raises(ValueError):
            audit.validate({**row, key: bad}, meta)
    bad = row["selected"].copy()
    bad[0, 0] = (row["target"][0, 0] + 1) % 16
    report = metrics.recount({**row, "selected": bad}, draws=100)
    assert report["address"]["hits"] < 128
    for reader in inf.SITES:
        assert all(
            v["status"] == "withheld_wrong_slot" for v in report["interpretation"][reader].values()
        )


def test_paired_contrasts_and_tradeoff():
    rng = np.random.default_rng(42)
    n = 256
    q = np.tile([0, 2, 1, 0, 3, 2, 1, 3], (n, 1))
    delta = 100.0 * rng.integers(-1, 2, q.shape)
    idx = np.random.default_rng(114).integers(0, n, (3001, n), dtype=np.int32)
    rows = metrics.contrasts(delta, q, metrics.weights(n, 3001))
    early = delta[:, [0, 3]].mean(1)
    late = delta[:, [4, 7]].mean(1)
    for k, v in zip(
        ("overall", "early", "late", "late_minus_early"),
        [delta.mean(1), early, late, late - early],
        strict=True,
    ):
        assert v.mean() == rows[k]["mean"]
        assert np.array_equal(
            np.quantile(v[idx].mean(1), [0.05 / 48, 1 - 0.05 / 48]), rows[k]["adjusted"]
        )
    rows["early"]["adjusted"] = [-4, -1]
    rows["late"]["adjusted"] = [2, 3]
    assert metrics.decide(rows, True)["tradeoff"]
    rows["early"]["adjusted"] = [-1, 0]
    assert not metrics.decide(rows, True)["tradeoff"]
