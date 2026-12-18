"""Isolated CPU fixtures only. No generator or frozen recipe is used."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data.manifests import Case
from data.synthetic import QUERY, WRITE, Query, Sample
from eval import screen
from eval.gain_diagnostics import GainDiagnostics, paired_gain, target_only_writes
from slrn.model import ToyModel


def _toy(first):
    kind, key, value, lag = torch.zeros(4, 144, dtype=torch.long)
    targets = torch.full_like(kind, -100)
    kind[:16] = WRITE
    key[:16] = torch.arange(16) + 1
    value[:16] = torch.arange(16) + 40 + first
    queries = []
    for t, pos in enumerate(range(first, first + 8), 136):
        kind[t], key[t], targets[t] = QUERY, key[pos], value[pos]
        queries.append(Query(t, pos, 16, 15 - pos))
    return Case(f"toy-{first}", Sample(kind, key, value, lag, targets, tuple(queries), "far"))


@pytest.fixture
def toy_cases(monkeypatch):
    cases = [_toy(0), _toy(5)]
    recipes = [{"name": "toy", "phase": "validation"}, {"name": "A1", "phase": "toy"}]
    monkeypatch.setattr(screen, "recipes", lambda *args: recipes)
    monkeypatch.setattr(screen.manifests, "iter_cases", lambda **kwargs: iter(cases))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        yield cases


def test_pooled_ratio_and_exact_zero():
    gain = GainDiagnostics()
    kind = torch.tensor([[WRITE, QUERY], [WRITE, QUERY]])
    a = SimpleNamespace(split="near", n_writes=1)
    b = SimpleNamespace(split="far", n_writes=2)
    trace = SimpleNamespace(
        reads=torch.tensor([[[0.0], [3.0]], [[0.0], [4.0]]]),
        local=torch.tensor([[[50.0], [1.0]], [[50.0], [2.0]]]),
    )
    gain.observe("toy", [a, b], kind, [trace])
    gain.observe("toy", [a, a], kind, [trace])
    far, near = gain.report()["read_local_rms"]
    assert far["queries"] == 1 and far["ratio"] == 2
    assert near["queries"] == 3 and near["ratio"] == pytest.approx(math.sqrt(34 / 6))
    trace.reads[0, 0] = 1e-20
    with pytest.raises(ValueError, match="off-query"):
        gain.observe("toy", [a, b], kind, [trace])


@pytest.mark.parametrize("variant", ["D0", "M0"])
def test_first_query_replay_and_primary_parity(tmp_path, toy_cases, variant):
    model = ToyModel(variant, "A-K")
    opts = {"seed": 0, "count": 2, "smoke": False}
    plain = screen.evaluate(model, tmp_path / "plain", **opts)
    assert "gain_diagnostics" not in plain
    calls = []

    def inspect(_module, _args, kwargs):
        assert set(kwargs) <= {"kind", "key", "value", "lag", "traces", "memory_off"}
        calls.append(kwargs)

    with model.register_forward_pre_hook(inspect, with_kwargs=True):
        report = screen.evaluate(model, tmp_path, gain_diagnostics=True, **opts)
    assert model.training
    assert report["replay_sequences"] == plain["replay_sequences"] + 2 == 6
    for field in ("cells", "leakage_checks", "memory_off", "capacity_curve"):
        assert report[field] == plain[field]
    _, intact, replay, off, altered = calls
    assert off["memory_off"] and altered["memory_off"]
    for field in toy_cases[0].sample.public():
        assert torch.equal(intact[field], replay[field])
    diag = report["gain_diagnostics"]
    assert diag["nonquery_reads_zero"]
    assert len(diag["read_local_rms"]) == 4
    assert all(row["queries"] == 16 for row in diag["read_local_rms"])

    # Independent reference: keep all event fields and zero non-target
    # payloads after projection, without using the block mask hook.
    public = {k: intact[k] for k in toy_cases[0].sample.public()}
    traces = []
    with torch.inference_mode():
        model.eval()(**public, traces=traces)
        for block, tr in enumerate(traces, 1):
            q = public["kind"] == QUERY
            ratio = tr.reads[q].double().norm() / tr.local[q].double().norm()
            row = next(
                r for r in diag["read_local_rms"] if r["block"] == block and r["name"] == "A1"
            )
            assert row["ratio"] == pytest.approx(float(ratio))
        with pytest.MonkeyPatch.context() as patch:
            for block in model.blocks:

                def filtered(k, v, mask, original=block.memory.write):
                    writes = original(k, v, mask)
                    only = torch.zeros_like(writes)
                    only[[0, 21]] = writes[[0, 21]]
                    return only

                patch.setattr(block.memory, "write", filtered)
            logits, _ = model(**public)
        expected = torch.nn.functional.cross_entropy(
            logits[:, 136], torch.tensor([40, 50]), reduction="none"
        )
    rows = [json.loads(line) for line in (tmp_path / "paired.jsonl").read_text().splitlines()]
    losses = []
    for row, loss in zip(rows[-2:], expected.tolist(), strict=True):
        first, *rest = row["query_metadata"]
        assert first["target_only_nll"] == pytest.approx(loss, abs=1e-6)
        assert all("target_only_nll" not in q for q in rest)
        losses.append(first["nll"] - first["target_only_nll"])
        assert first["intact_minus_target_only_nll"] == losses[-1]
    result = diag["target_only"]
    assert result["sequences"] == 2
    assert result["intact_minus_target_only_nll"] == pytest.approx(sum(losses) / 2)
    paired = tmp_path / "paired.jsonl"
    baseline = tmp_path / "plain/paired.jsonl"
    assert paired_gain(paired, baseline)["ci95_pp"] == [0, 0]
    rows[-1]["query_metadata"][0]["target"] += 1
    with pytest.raises(ValueError, match="unmatched"):
        paired_gain(_write(paired, rows), baseline)


def test_hook_cleanup_on_failure(toy_cases):
    model = ToyModel("D0")
    sample = toy_cases[0].sample
    with (
        pytest.raises(RuntimeError, match="interrupted"),
        target_only_writes(model, sample.kind[None], [sample]),
    ):
        assert all(b._forward_pre_hooks for b in model.blocks)
        raise RuntimeError("interrupted")
    assert all(not b._forward_pre_hooks for b in model.blocks)


def test_no_memory_and_wrong_task(tmp_path, toy_cases):
    opts = {"seed": 0, "count": 2, "smoke": False, "gain_diagnostics": True}
    report = screen.evaluate(ToyModel("T1"), tmp_path, **opts)
    assert report["gain_diagnostics"]["target_only"] is None
    assert report["gain_diagnostics"]["read_local_rms"] == []
    assert report["replay_sequences"] == 2
    with pytest.raises(ValueError, match="A-K"):
        screen.evaluate(ToyModel("T1", "A-T"), tmp_path, **opts)


def _row(i, hits):
    return {
        "case_id": str(i),
        "name": "A1",
        "n": 16,
        "split": "far",
        "correct": hits,
        "queries": 8,
        "lags": list(range(128, 136)),
    }


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_paired_history_percentiles(tmp_path):
    a = [8, 1, 0, 3, 5, 6, 8, 1, 0, 8, 0]
    b = [0, 1, 4, 1, 1, 3, 8, 0, 2, 1, 7]
    scaled = _write(tmp_path / "a", [_row(i, n) for i, n in enumerate(a)] + [dict(_row(0, 0), n=1)])
    unscaled = _write(tmp_path / "b", [_row(i, b[i]) for i in reversed(range(len(b)))])
    result = paired_gain(scaled, unscaled)
    diffs = (np.array(a) - b) * 12.5
    draws = np.random.default_rng(11).choice(diffs, (10000, len(a))).mean(axis=1)
    assert result["difference_pp"] == pytest.approx(diffs.mean())
    assert result["ci95_pp"] == pytest.approx(np.percentile(draws, [2.5, 97.5]))
    assert not result["clear_improvement"]
    _write(scaled, [_row(0, 2), _row(1, 1)])
    _write(unscaled, [_row(0, 1), _row(1, 1)])
    assert paired_gain(scaled, unscaled)["ci95_pp"] == [0, 12.5]
    assert not paired_gain(scaled, unscaled)["clear_improvement"]
    _write(scaled, [_row(0, 2), _row(1, 2)])
    assert paired_gain(scaled, unscaled)["clear_improvement"]


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [_row(1, 0)],
        [_row(0, 0)] * 2,
        [dict(_row(0, 0), lags=[200] * 8)],
        [dict(_row(0, 0), queries=7)],
        [_row(0, 9)],
    ],
)
def test_unpaired_or_malformed(tmp_path, rows):
    with pytest.raises(ValueError):
        paired_gain(_write(tmp_path / "a", [_row(0, 0)]), _write(tmp_path / "b", rows))
