"""Small, handcrafted CPU histories only. No pilot streams or fitting."""

import json
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from data.manifests import Case
from data.synthetic import _events
from eval import cg_k_signal as signal
from slrn.cg_k import CGModel
from slrn.matrix_state import rmsnorm_fixed


def _check():
    pass


def _cases():
    for split in ("near", "far"):
        for n in (1, 2, 4, 16):
            writes = {i: (10 + i, 20 + i) for i in range(n)}
            w = n // 2
            t = w + (3 if split == "near" else 128)
            if split == "near" and n == 4:
                # The remaining three writes follow this first query.
                writes = {w: writes[w], 7: writes[0], 8: writes[1], 9: writes[3]}
            if split == "near" and n == 16:
                writes[17] = writes.pop(t)
            questions = {t: w}
            if n == 16:
                questions[t + 1] = 0
                if t + 1 in writes:
                    writes[18] = writes.pop(t + 1)
            sample = _events(max(20, t + 2), writes, questions, split)
            yield Case(f"{split}-{n}", sample, source="A-K", phase="validation")


def _model(name):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return CGModel(name)


@pytest.mark.parametrize("name", signal._ARMS)
def test_replays_and_interference(tmp_path, monkeypatch, name):
    monkeypatch.setattr(signal, "_COUNT", 1)
    model = _model(name)
    summary = signal.measure(model, _cases(), tmp_path, _check)
    assert model.training and all(not hasattr(b, "read_gain") for b in model.blocks)
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    path = tmp_path / "signal.jsonl"
    assert not path.stat().st_mode & 0o077
    assert sha256(path.read_bytes()).hexdigest() == summary["rows_sha256"]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["case_id"] for r in rows] == [cell.replace("/", "-") for cell in signal._CELLS]
    for row in rows:
        cell = summary["cells"][f"{row['split']}/{row['n']}"]
        a, b = row["unity"], row["amplified"]
        assert cell["gains"] == int(b["correct"] and not a["correct"])
        assert cell["losses"] == int(a["correct"] and not b["correct"])
        assert cell["nll_change"] == b["nll"] - a["nll"]
        assert cell["margin_change"] == b["margin"] - a["margin"]
        for i in (0, 1):
            block = a["blocks"][i]
            assert block["ratio"] == cell["unity"]["blocks"][i]["median"]
            assert block["ratio"] == block["read_rms"] / block["local_rms"]
            assert b["blocks"][i]["read_rms"] == 256 * block["read_rms"]
    isolated = rows[1]
    assert isolated["n"] == 4 and isolated["wrong_key_write"] is None
    for block in isolated["interference"]:
        assert len(block["writes_target_first"]) == 1
        for stage in ("matched", "projected"):
            assert block[stage]["wrong_key_read"] is None
            assert block[stage]["distractor_norm"] == 0

    # Compare against a sequential, target-only impulse and a fixed-gate key
    # substitution at the original state. Neither reruns the network on edited data.
    row = rows[-1]
    sample = list(_cases())[-1].sample
    q = sample.queries[0]
    t = q.position
    assert row["query"] == t and row["target"] == 28 and row["wrong_key_write"] == 0
    traces = []
    with torch.inference_mode():
        logits, _ = model.eval()(**{k: v[None] for k, v in sample.public().items()}, traces=traces)
        assert row["unity"]["prediction"] == int(logits[0, t].argmax())
        for info, block, tr in zip(row["interference"], model.blocks, traces, strict=True):
            m = block.memory
            writes = info["writes_target_first"]
            assert len(writes) == 16 and writes[0]["lag"] == 128 and writes[1]["lag"] == t
            target = tr.writes[:, q.write_position]
            for _ in range(q.lag):
                target = m.advance(target)
            f = tr.features
            key, wrong = f.queries[:, t], f.keys[:, 0]
            lag, ell = f.lag[:, t], f.ell[:, t]
            if name in ("M0", "M0-d"):
                assert info["gate"] is None and writes[0]["phase_rad"] is None
                assert writes[0]["damping"] == pytest.approx((m.a_row.double() ** q.lag).tolist())
                before = m.unprojected(target, key, ell, lag)
                control = m.read(tr.states[:, t], wrong, ell, lag)
            else:
                assert sum(info["gate"]) == pytest.approx(1)
                assert writes[0]["key_alignment"] == pytest.approx([1.0] * 16)
                assert writes[0]["phase_rad"] == pytest.approx((q.lag * m.theta).tolist())
                before = m._matched(target, m._key_factor(rmsnorm_fixed(key)), lag)
                changed = m._matched(tr.states[:, t], m._key_factor(rmsnorm_fixed(wrong)), lag)
                gated = changed.reshape(16, 16) * torch.tensor(info["gate"])[:, None]
                control = m.W_read_b(m.W_read_a(gated.reshape(1, -1)))
            after = m.read(target, key, ell, lag)
            for stage, expected in (("matched", before), ("projected", after)):
                assert info[stage]["target_norm"] == pytest.approx(float(expected.norm()), abs=1e-5)
                assert info[stage]["max_abs_error"] < 1e-4
            torch.testing.assert_close(
                torch.tensor(info["projected"]["wrong_key_read"]), control[0], atol=1e-5, rtol=1e-4
            )


@torch.inference_mode()
def test_mixed_causal_loads_in_one_batch():
    isolated = list(_cases())[2]
    writes = {0: (1, 255), 3: (2, 1), 6: (3, 10), 15: (4, 17)}
    sample = _events(20, writes, {10: 0, 11: 3}, "near")
    mixed = Case("other", sample, source="A-K", phase="validation")
    model = _model("Q4-theta").eval()
    a, b = signal._batch(model, [isolated, mixed], torch.device("cpu"), _check)
    assert a["wrong_key_write"] is None and b["wrong_key_write"] == 3
    assert b["target"] == 255 and b["query"] == 10
    for first, second in zip(a["interference"], b["interference"], strict=True):
        assert first["matched"]["wrong_key_read"] is None
        assert second["matched"]["wrong_key_norm"] > 0
        assert [x["lag"] for x in second["writes_target_first"]] == [10, 7, 4]
        assert second["projected"]["distractor_norm"] > 0


@pytest.mark.parametrize("stage", ["before gating/projection", "after projection"])
def test_failed_additivity(stage):
    intact = torch.ones(1, 256)
    zero = torch.zeros_like(intact)
    with pytest.raises(ValueError, match=stage):
        signal._stage((intact, intact, intact * 0.00021, zero), stage, [False])


def test_subset_order_and_custody():
    cases = list(_cases())
    # Cell prefixes, even with ignored loads and additional earlier cell rows.
    full = [
        Case(f"{case.case_id}/{i}", case.sample, source="A-K", phase="validation")
        for case in cases
        for i in range(129)
    ]
    groups = signal._select(iter(full), _check)
    assert len(groups) == 6 and all(len(group) == 128 for group in groups.values())
    assert groups["near/4"][-1].case_id == "near-4/127"
    with pytest.raises(ValueError, match="duplicate"):
        signal._select([cases[0], *cases], _check)
    with pytest.raises(ValueError, match="incomplete"):
        signal._select(cases, _check)
    with pytest.raises(ValueError, match="validation"):
        signal._select([Case("test", cases[0].sample, source="A1", phase="screening")], _check)


def test_ratio_floor_percentiles_and_near_costs():
    tr = SimpleNamespace(reads=torch.ones(3, 1, 256), local=torch.ones(3, 1, 256))
    tr.local[0] = 0
    tr.local[1] = 2
    ratios = signal._ratios([tr, tr], (torch.arange(3), 0))
    assert ratios[0][0]["ratio"] == 1e12
    scores = signal._scores(
        torch.tensor([[1.0, 0.0], [0.0, 0.0], [1.0, 2.0]]), torch.zeros(3, dtype=torch.long)
    )
    assert [s["margin"] for s in scores] == [1, 0, -1]
    assert scores[1]["correct"] and scores[1]["nll"] == pytest.approx(0.69314718)
    pairs = [
        (dict(a, blocks=r), dict(scores[2], blocks=r)) for a, r in zip(scores, ratios, strict=True)
    ]
    result = signal._summary(pairs)
    block = result["unity"]["blocks"][0]
    assert block == pytest.approx({"p10": 0.6, "median": 1, "p90": 8e11 + 0.2, "floor_uses": 1})
    assert result["losses"] == 2 and result["net_accuracy_pp"] == -200 / 3


@pytest.mark.parametrize("fault", ["deadline", "nonfinite", "unity", "state", "projection", "gain"])
def test_failed_checks_restore_model(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(signal, "_COUNT", 1)
    model = _model("D0")
    original = model.forward

    def forward(**kwargs):
        gain = getattr(model.blocks[0], "read_gain", None)
        if fault == "deadline" and gain == 256:
            raise TimeoutError("deadline")
        logits, cache = original(**kwargs)
        trace = kwargs["traces"][0]
        if gain == 1:
            if fault == "unity":
                logits[0, 0, 0] += 1
            if fault == "state":
                trace.writes.zero_()
            if fault == "projection":
                trace.reads.add_(1)
        if gain == 256:
            if fault == "nonfinite":
                logits[0, 0, 0] = float("nan")
            if fault == "gain":
                trace.reads.mul_(256)
        return logits, cache

    monkeypatch.setattr(model, "forward", forward)
    error = {"deadline": TimeoutError, "nonfinite": FloatingPointError}.get(fault, ValueError)
    with pytest.raises(error):
        signal.measure(model, _cases(), tmp_path, _check)
    assert model.training and not any(hasattr(b, "read_gain") for b in model.blocks)
    with pytest.raises(FileExistsError):
        signal.measure(model, _cases(), tmp_path, _check)


def test_decision_is_strict_paired_and_only_four_vote():
    def cell(name, key):
        first, second = (0.009, 0.019) if name in signal._PRIMARY and key == "far/1" else (1, 2)
        return {
            "histories": 128,
            "input_sha256": key,
            "unity": {"blocks": [{"median": first}, {"median": second}]},
            "gains": 1,
        }

    summaries = {
        name: {"name": name, "cells": {key: cell(name, key) for key in signal._CELLS}}
        for name in signal._ARMS
    }
    decision = signal.decide(summaries)
    assert decision["stop"] is True and all(decision["isolated_rescue"].values())
    assert decision["median_over_m0"]["C2-0"]["far/1"] == [0.009, 0.0095]
    for name in signal._PRIMARY:
        for i in (0, 1):
            block = summaries[name]["cells"]["far/1"]["unity"]["blocks"][i]
            prior = block["median"]
            block["median"] = (i + 1) * 0.01
            assert signal.decide(summaries)["stop"] is False
            block["median"] = prior
    with pytest.raises(ValueError, match="eight"):
        signal.decide({k: v for k, v in summaries.items() if k != "D0"})
    ref = summaries["M0"]["cells"]["far/1"]
    ref["input_sha256"] = "changed"
    with pytest.raises(ValueError, match="unmatched"):
        signal.decide(summaries)
    ref["input_sha256"] = "far/1"
    for bad in (0, float("nan"), -1):
        ref["unity"]["blocks"][1]["median"] = bad
        with pytest.raises(ValueError, match="median"):
            signal.decide(summaries)
