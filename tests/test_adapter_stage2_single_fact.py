"""Offline train fixtures and tiny random weights, no development scoring."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from test_adapter_stage2 import setup_tiny

from slrn.adapter.bench import Rendered
from slrn.adapter.p3_load.inputs import derange
from slrn.adapter.s1_data import Case, sample
from slrn.adapter.stable_address.inputs import WriteInput
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_h2.bridge import Relative
from slrn.adapter.stage2_single_fact import audit, inference, inputs, metrics, runner, timing
from slrn.adapter.stage2_single_fact import experiment as ex

TOKENS = [x for x in range(20, 533) if x != 220]


def fixture(n):
    group = []
    meta = []
    for i in range(16):
        h = sample("train", i)
        orig = h.keys
        for size in (32, 64):
            if size <= n:
                h = inputs.grow(h, size, i)
        q = h.queries[h.change]
        a = TOKENS[h.labels[q]]
        b = TOKENS[h.new]
        c = next(x for x in range(20, 23) if x not in (a, b))
        answers = (a, b, c, a)
        ids = tuple(x for j, v in enumerate(h.labels) for x in (j + 1, TOKENS[v], 7))
        edited = list(ids)
        edited[q * 3 + 1] = b
        stems = tuple((1, j + 1, 3) + (4,) * (j % 2) for j in range(n))
        row = Rendered(
            ids,
            tuple(edited),
            tuple(range(1, 3 * n, 3)),
            (11,) * 512,
            tuple(stems[j] for j in h.queries),
            tuple(h.labels[j] for j in h.queries),
            h.change,
            h.new,
        )
        item = inputs.Item(
            Case(i, h, row, derange(n, i)),
            WriteInput(len(ids) + 512, stems),
            tuple(h.keys.index(k) for k in orig),
            answers,
        )
        group.append(item)
        meta.append(
            {
                "index": i,
                "target": h.queries,
                "slots": item.original_slots,
                "change": h.change,
                "answers": answers,
                "gold": [TOKENS[v] for v in row.targets],
            }
        )
    return group, meta


@pytest.mark.parametrize("n", [16, 32, 64])
def test_paths(n, tmp_path, monkeypatch):
    model, head, probes, kv = setup_tiny()
    readers = {"L": Relative(model, 0.53).eval().requires_grad_(False), "KV": kv}
    group, meta = fixture(n)
    record, cost, (sites, keys, bank) = inference.evaluate(
        model, head, probes, readers, group, torch.tensor(TOKENS), n
    )
    assert cost["payload"] == 32 * n and len(cost["rewrites"]) == 4
    inference.checks(model, head, probes, readers, group, Progress(tmp_path), sites, n, record)
    audit.validate(record, meta, n)
    assert np.array_equal(
        audit.address(record)["rank"] == 1, record["target"] == record["A/selected"]
    )
    rates, info = metrics.outcome(record, [], n)
    assert info["slots"]["total"] == 128
    assert rates["KV"]["same_prediction"][:, 0].sum() == 16
    if n == 16:

        def clock(fn, *args):
            return fn(*args), {"cuda_ms": 1.0, "wall_ms": 2.0}

        monkeypatch.setattr(timing, "timed", clock)
        result = timing.measure(model, probes["address"], readers, group, keys, bank)
        assert result["samples"][1]["order"] == ["KV", "L"]
        assert result["summary"]["wall_ms"]["L-KV"]["p95"] == 0
    record["restore/L/top"][0, 0] += 1
    with pytest.raises(ValueError, match="rollback"):
        audit.validate(record, meta, n)
    record["B/selected"][1, 0] += 1
    with pytest.raises(ValueError, match="read recount"):
        audit.validate(record, meta, n)


def test_displaced_and_tied():
    dots = np.array([[[1.0, 1.0, 2.0], [1.0, 1.0, 0.0]]])
    a = {
        "A/dots": dots,
        "target": np.array([[0, 1]]),
        "base": np.array([[0, 1]]),
        "A/selected": dots.argmax(2),
    }
    info = audit.address(a)
    assert info["rescued"].tolist() == [[True, False]]
    assert info["top_ties"].tolist() == [[1, 2]]
    assert info["rank"].tolist() == [[2, 2]]


def test_paired():
    rng = np.random.default_rng(42)
    rates = {n: {} for n in inputs.LOADS}
    for arms in rates.values():
        for arm in metrics.ARMS:
            success = rng.random(64) < 0.6
            arms[arm] = {
                "B/strict": metrics.estimate(success),
                "all": metrics.estimate(success),
                "rare": metrics.estimate(success, np.arange(64) == 0),
            }
    result = metrics.compare(rates, 5000)
    assert len(result["bounds"]) == 6
    idx = np.random.default_rng(103).integers(0, 64, (5000, 64), dtype=np.int32)
    for n, r in rates.items():
        diff = r["L"]["all"][:, 0] - r["KV"]["all"][:, 0]
        assert result["bounds"][f"{n}/all"]["lower"] == np.quantile(diff[idx].mean(1), 0.05 / 6)
        assert result["estimates"][str(n)]["rare"]["L-KV"]["ci95"] is None
    json.dumps(result, allow_nan=False)


def test_budget_and_paths(tmp_path):
    assert sha(Path("docs/adapter-stage2-single-fact.md")) == runner.PLAN
    assert runner.LIMIT == 600
    s = {16: [1.0], 32: [2.0], 64: [3.0]}
    assert ex.budget(s, 200)["with_margin_s"] == 1.25 * (15 * 6 + 35)
    assert not ex.budget(s, 150)["admitted"]
    assert ex.budget({n: v + [2.0] for n, v in s.items()}, 200)["batch_s"] == {
        "16": 1.5,
        "32": 2.0,
        "64": 3.0,
    }
    with pytest.raises(ValueError, match="outside inputs"):
        runner.execute(Namespace(out=tmp_path / "test", snapshot=tmp_path))


def test_reverting_wrong_prediction_and_collateral():
    # A and its restore reproduce a miss. The L reader also loses one later hit twice.
    a = {
        "index": np.array([9]),
        "target": np.arange(8)[None],
        "change": np.array([1]),
        "A/dots": np.eye(8, 16, dtype=np.float32)[None],
        "base": np.arange(16)[None],
        "A/selected": np.arange(8)[None],
    }
    for t, label in zip(inputs.STEPS, [1, 20, 30, 1], strict=True):
        y = np.arange(8)[None]
        y[0, 1] = label
        a[t + "/y"] = y
        a[t + "/bank"] = np.full((1, 16, 2), 0x3F80, dtype=np.int16)
        for arm in metrics.ARMS:
            a[f"{t}/{arm}/ce"] = np.zeros((1, 8))
            a[f"{t}/{arm}/top"] = y.copy()
        a[t + "/L/top"][0, 1] = 20
        if t in ("B", "C"):
            a[t + "/L/top"][0, 2] = 42
    flags = []
    rates, details = metrics.outcome(a, flags, 16)
    assert rates["L"]["same_prediction"].tolist() == [[1, 1]]
    assert rates["L"]["restore/target"].tolist() == [[0, 1]]
    assert rates["L"]["later/ever_lost"].tolist() == [[1, 6]]
    assert rates["L"]["B/strict"].tolist() == [[0, 1]]
    assert details["L"]["paths"]["C"]["stale"] == 1
    assert details["L"]["paths"]["restore"]["older"] == 1
    assert flags[0]["pair"] == "A-B" and flags[0]["excess_later_common_loss"]
