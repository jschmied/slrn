"""Synthetic CPU fixtures. No development scoring."""

import json
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from test_adapter_stage2 import setup_tiny
from test_adapter_stage2_single_fact import TOKENS, fixture

from slrn.adapter.s1_model import blocks, question_inputs, tap
from slrn.adapter.stage0 import save, sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_h2.bridge import Relative
from slrn.adapter.stage2_value_position import audit, inputs, runner
from slrn.adapter.stage2_value_position import experiment as ex
from slrn.adapter.stage2_value_position import inference as inf
from slrn.adapter.stage2_value_position import metrics as mt


def paired():
    small, _ = fixture(16)
    large, _ = fixture(64)
    group = []
    for a, d in zip(small, large, strict=True):
        seq = [(1, 100 + k, 3) for k in range(64)]
        for k, pos in enumerate(d.original_slots):
            seq[pos] = a.writer.sequences[k]
        row = replace(d.case.row, suffixes=a.case.row.suffixes)
        group.append(
            (
                a,
                replace(
                    d, writer=replace(d.writer, sequences=tuple(seq)), case=replace(d.case, row=row)
                ),
            )
        )
    return group


def harness():
    model, head, probes, kv = setup_tiny()
    return model, head, probes, {"L": Relative(model, 0.53).eval().requires_grad_(False), "KV": kv}


def test_cross_and_fail_closed():
    args = harness()
    group = paired()
    meta = [inputs.metadata(pair, TOKENS) for pair in group]
    a = inf.evaluate(*args, group, torch.tensor(TOKENS))
    for n in inputs.LOADS:
        a.update(audit.address(a, n))
    audit.validate(a, meta)
    assert len(inf.controls(*args, group, a)) == 4
    for cell, v, p in (("a", 16, 16), ("b", 64, 16), ("c", 16, 64), ("d", 64, 64)):
        for arm in ("L", "KV"):
            assert np.array_equal(a[f"{cell}/{arm}/input"], inf.digest_arrays(a[f"{v}/signal"]))
            assert np.array_equal(a[f"{cell}/{arm}/prefix"], a[f"{p}/{arm}/prefix"])
    wrong = inf.digest_arrays(a["64/signal"][:, ::-1])
    with pytest.raises(ValueError, match="swapped injection"):
        audit.validate({**a, "b/L/input": wrong}, meta)
    with pytest.raises(ValueError, match="swapped injection"):
        audit.validate({**a, "c/KV/prefix": a["16/KV/prefix"]}, meta)
    with pytest.raises(ValueError, match="unmatched"):
        inputs.metadata((group[0][0], group[1][1]), TOKENS)
    a["16/selected"][1, 1] ^= 1
    with pytest.raises(ValueError, match="lookup drift"):
        audit.validate(a, meta)


@torch.no_grad()
def test_positions_and_causal_masks():
    model, _, probes, _ = harness()
    base = model.model
    items = paired()
    short, long = [
        question_inputs([item.case for item in group], model.device)
        for group in zip(*items, strict=True)
    ]
    assert torch.equal(short[0], long[0]) and torch.equal(short[2], long[2])
    for n, (ids, pos, ends) in zip((16, 64), (short, long), strict=True):
        assert torch.equal(pos, (512 + 3 * n + torch.arange(ids.shape[1])).expand_as(ids))
        q, _ = inf.suffix(model, probes["address"], ids, pos, ends)
        stock = base(ids, position_ids=pos, output_hidden_states=True, use_cache=False)
        assert torch.equal(q.hidden, stock.hidden_states[tap(model)])
        paths = inf.prefixes(model, [q])
        assert torch.equal(paths["L"][0].hidden, stock.hidden_states[-3])
        assert torch.equal(paths["H"][0].hidden, stock.last_hidden_state)
        corrupt = ids.clone()
        corrupt[:, 2:] += 4
        changed = blocks(base, base.layers, base.embed_tokens(corrupt), pos)
        assert torch.equal(base.norm(changed)[:, :2], stock.last_hidden_state[:, :2])


def synthetic():
    b = 16
    y = np.zeros((b, 8), dtype=int)
    a = {"y": y}
    for n in (16, 64):
        key = np.tile(np.arange(8) * int(n / 8), (b, 1))
        a.update(
            {
                f"{n}/target": key,
                f"{n}/selected": key.copy(),
                f"{n}/signal": np.ones((b, 8, 2)),
                f"{n}/margin": y + 0.5,
                f"{n}/rank": y + 1,
                f"{n}/ties": y + 1,
            }
        )
    for arm, bad in (("L", "bd"), ("KV", "cd")):
        for cell in "abcd":
            a[f"{cell}/{arm}/top"] = y + int(cell in bad)
            a[f"{cell}/{arm}/ce"] = y + 0.75
    return a


def test_attribution():
    a = synthetic()
    report = mt.recount(a, 200)
    assert json.dumps(report).count('"adjusted"') == 12
    assert report["interpretation"]["L"]["larger_contribution"] == "retrieved_value"
    assert report["interpretation"]["KV"]["larger_contribution"] == "suffix_position"
    assert report["results"]["all"]["KV"]["switches"]["ac"]["losses"] == 128
    a["64/selected"][0, 0] = 1
    report = mt.recount(a, 200)
    assert report["both_correct"] == 127 and not report["interpretation"]["L"]["writer_attribution"]
    assert report["interpretation"]["L"]["larger_contribution"] == "retrieval_path"
    a["d/L/top"][:] = 0
    verdict = mt.recount(a, 200)["interpretation"]["L"]
    assert verdict["larger_contribution"] == "loss_not_replicated" and verdict["interaction"]
    a["64/selected"] += 1
    report = mt.recount(a, 200)
    assert report["results"]["both_correct_slots"]["total"] == 0
    json.dumps(report, allow_nan=False)


def test_paired_resampling():
    a = synthetic()
    rng = np.random.default_rng(998)
    for k in a:
        if k.endswith("/top"):
            a[k] = rng.integers(0, 2, (16, 8))
    draws = 3000
    idx = np.random.default_rng(106).integers(0, 16, (draws, 16), dtype=np.int32)
    result = mt.recount(a, draws)["results"]["all"]
    count = 0
    for arm in ("L", "KV"):
        x, b, c, d = [100.0 * (a[f"{cell}/{arm}/top"] == 0) for cell in "abcd"]
        drop = x - d
        tests = {
            "D": drop,
            "V": (x + c - b - d) / 2,
            "P": (x + b - c - d) / 2,
            "V-P": c - b,
            "I": x - b - c + d,
            "Q": drop[:, 6:] - drop[:, :2],
        }
        for k, v in tests.items():
            samples = v.mean(1)[idx].mean(1)
            row = result[arm]["hit_pp"][k]
            assert row["mean"] == v.mean()
            assert row["adjusted"] == np.quantile(samples, [0.05 / 24, 1 - 0.05 / 24]).tolist()
            count += 1
    assert count == 12


def test_budget_and_receipts(tmp_path):
    assert runner.PLAN == sha(Path("docs/adapter-stage2-value-position.md"))
    assert runner.LIMIT == 600 and ex.budget([4], 300)["with_margin_s"] == 1.25 * (15 * 4 + 35)
    assert ex.budget([4, 2], 300)["batch_s"] == 4 and not ex.budget([4, 8], 100)["admitted"]
    with pytest.raises(ValueError, match="outside inputs"):
        runner.execute(Namespace(single_fact=tmp_path, out=tmp_path / "nested"))
    save(tmp_path / "report.json", {})
    with pytest.raises(ValueError, match="receipt"):
        runner.admit_single(Namespace(single_fact=tmp_path))


def test_round_trip(tmp_path, monkeypatch):
    group = paired()
    manifest = {"values": TOKENS, "pairs": [inputs.metadata(pair, TOKENS) for pair in group]}
    monkeypatch.setattr(ex, "COUNT", 16)
    monkeypatch.setattr(ex, "recount", lambda a: mt.recount(a, 200))
    save(tmp_path / "manifest.json", manifest)
    save(tmp_path / "plan.json", {})
    r = ex.run(*harness(), group, manifest, tmp_path, Progress(tmp_path), 1.0e12)
    assert r["frozen"] and r["decision"] == "stop_for_review" and r["predictions"] == 1024
    assert all(sha(tmp_path / k) == v for k, v in r["files"].items())
    assert mt.recount(ex.collect(tmp_path, manifest), 200)["results"] == r["results"]
    json.dumps(r, allow_nan=False)
