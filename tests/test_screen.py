"""Small CPU screenings using the real frozen recipes."""

import json
import math
from collections import Counter

import pytest
import torch

from data import manifests
from data.synthetic import LOADS, OFFSETS, QUERY
from eval.contributions import decompose
from eval.frozen import freeze
from eval.screen import _batch, _capacity, evaluate
from slrn.model import ToyModel


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(11)
        yield


class Probe(torch.nn.Module):
    """Fixed A-K prediction, or public-offset A-T oracle while memory is on."""

    def __init__(self, task, variant, leak=False):
        super().__init__()
        self.task = task
        self.variant = variant
        self.leak = leak
        self.bias = torch.nn.Parameter(torch.zeros(256))
        self.calls = Counter()

    def forward(self, kind, key, value, lag, *, memory_off=False):
        assert not self.training and not torch.is_grad_enabled()
        assert not torch.is_autocast_enabled("cpu")
        assert kind.shape[1] == 512
        self.calls[memory_off, kind.shape[0]] += 1
        logits = self.bias.expand(*kind.shape, -1).clone()
        if self.task == "A-K":
            assert not lag.any()
            logits[..., 0] = (key % 7).float()
        elif not memory_off:
            b, t = (kind == QUERY).nonzero(as_tuple=True)
            logits[b, t, value[b, t - lag[b, t]]] = 12.0
        if self.leak:
            logits[..., 255] = value.cumsum(1).float()
        return logits, None

    def sequences(self, off):
        return sum(size * count for (masked, size), count in self.calls.items() if masked == off)


def _records(directory, report):
    json.dumps(report, allow_nan=False, sort_keys=True)
    assert report["paired_file"] == "paired.jsonl"
    return [json.loads(line) for line in (directory / "paired.jsonl").read_text().splitlines()]


def test_frozen_ak_totals_pairing_and_load(tmp_path, monkeypatch):
    expected = freeze("A-K", 11, 3)
    seen = []
    original = manifests.fingerprint

    def fingerprint(case):
        seen.append(case.case_id)
        return original(case)

    monkeypatch.setattr(manifests, "fingerprint", fingerprint)
    model = Probe("A-K", "T1")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        r = evaluate(model, tmp_path, seed=11, count=3, smoke=False, batch_size=7)
    assert model.training
    assert r["manifests"] == expected
    rows = _records(tmp_path, r)
    assert seen == [row["case_id"] for row in rows]
    assert len(set(seen)) == len(rows) == 46 * 3
    assert max(size for _, size in model.calls) == 7
    assert model.sequences(False) == len(rows) + 9
    assert r["replay_sequences"] == 9 and r["leakage_ok"] and not r["memory_off"]
    assert {(c["name"], c["n"]) for c in r["leakage_checks"]} == {
        ("A1", 16),
        ("A2-H2-K", 4),
        ("A2-H2-K", 16),
    }
    assert len(r["cells"]) == 46
    assert r["load_at_query_counts"]["A1/far/16"] == {"16": 24}
    assert len(r["load_at_query_counts"]["A1-sequence/far/16"]) > 1
    assert {c["name"] for c in r["capacity_curve"]} == {"A1", "A-Near", "A1-sequence", "validation"}

    by_id = {row["case_id"]: row for row in rows}
    validation_losses = []
    for case in manifests.iter_cases(**expected["validation"]["recipe"]):
        row = by_id[case.case_id]
        x = case.sample
        assert row["name"] == "validation"
        assert row["lags"] == [q.lag for q in x.queries]
        for q, actual in zip(x.queries, row["query_metadata"], strict=True):
            target = int(x.targets[q.position])
            score = int(x.key[q.position]) % 7
            nll = math.log(math.exp(score) + 255) - score * (target == 0)
            validation_losses.append(nll)
            assert actual == {
                **vars(q),
                "lag": q.lag,
                "prediction": 0,
                "target": target,
                "correct": int(target == 0),
                "nll": pytest.approx(nll, abs=3e-6),
            }
    assert r["validation_query_nll"] == pytest.approx(
        sum(validation_losses) / len(validation_losses)
    )

    for cell in r["cells"] + r["by_offset"]:
        pairs = [
            (row["case_id"], q)
            for row in rows
            if all(row[k] == cell[k] for k in ("name", "split", "n"))
            for q in row["query_metadata"]
            if q["lag"] == cell.get("offset", q["lag"])
        ]
        assert cell["sequences"] == len({case_id for case_id, q in pairs})
        assert cell["queries"] == len(pairs)
        assert cell["correct"] == sum(q["target"] == 0 for _, q in pairs)
        assert cell["accuracy"] == cell["correct"] / len(pairs)
        assert cell["nll"] == pytest.approx(sum(q["nll"] for _, q in pairs) / len(pairs))


def test_temporal_offsets_replay_spacing_and_random_near(tmp_path):
    model = Probe("A-T", "D0-L").eval()
    r = evaluate(model, tmp_path, seed=11, count=4, smoke=False, batch_size=32)
    rows = _records(tmp_path, r)
    assert not model.training
    assert r["manifests"] == freeze("A-T", 11, 4)
    assert len(rows) == model.sequences(False) == 47 * 4
    assert model.sequences(True) == r["replay_sequences"] == 32
    assert r["leakage_ok"] and len(r["memory_off"]) == 4
    assert {(c["name"], c["n"]) for c in r["memory_off"]} == {
        (f"AT2-{s}", n) for s in ("seen", "holdout") for n in (2, 4)
    }
    assert all(c["nll"] == pytest.approx(math.log(256)) for c in r["memory_off"])
    assert all(c["accuracy"] == 1 for c in r["cells"] + r["by_offset"])
    assert all(c["k90"] == c["k50"] == ">=128" for c in r["capacity_curve"])
    assert r["load_at_query_counts"]["AT1-seen/seen/128"] == {"1": 4}
    assert len(r["cells"]) == 45
    assert [c["s"] for c in r["spacing"]] == [8, 16, 32]
    assert [c["sequences"] for c in r["spacing"]] == [4] * 3
    assert len(r["spacing_report"]["strata"]) == 12
    assert sum(c["count"] for c in r["random_near"]) == 16 * 4
    for row in rows:
        (lag,) = row["lags"]
        info = row["temporal"]
        if row["split"] == "spacing":
            assert info["target"]["lag"] == lag
            assert info["s"] == abs(lag - info["competitor"]["lag"])
        else:
            assert lag in OFFSETS[row["split"]]
            assert info["d_min_random"] == min(
                (abs(lag - d) for d in row["random_lags"]), default=None
            )
            assert (info["bin"] == "NA") == (row["n"] < 4)


@pytest.mark.parametrize("variant", ["T1", "D1"])
def test_leakage_detects_changed_far_value(tmp_path, variant):
    model = Probe("A-K", variant, leak=True)
    r = evaluate(model, tmp_path, seed=11, count=1, smoke=False)
    assert not r["leakage_ok"]
    assert all(c["max_abs"] >= 1 for c in r["leakage_checks"])
    assert r["replay_sequences"] == (3 if variant == "T1" else 6)


@pytest.mark.parametrize("task,split", [("A-K", "far"), ("A-T", "seen")])
def test_smoke_is_validation_only(tmp_path, task, split):
    model = Probe(task, "T0")
    r = evaluate(model, tmp_path, seed=17, count=1, smoke=True)
    assert r["manifests"] == freeze(task, 17, 1, smoke=True)
    assert model.sequences(False) == 16 and r["replay_sequences"] == 0
    assert {row["name"] for row in _records(tmp_path, r)} == {"validation"}
    assert {(c["split"], c["n"]) for c in r["cells"]} == {
        (s, n) for s in ("near", split) for n in LOADS
    }


def test_nonfinite_does_not_replace_paired_data(tmp_path):
    model = Probe("A-K", "D0")

    def corrupt(module, args, kwargs, output):
        if kwargs["memory_off"]:
            output[0][0, 0, 0] = float("nan")

    model.register_forward_hook(corrupt, with_kwargs=True)
    paired = tmp_path / "paired.jsonl"
    paired.write_text("unchanged")
    with pytest.raises(FloatingPointError, match="nonfinite"):
        evaluate(model, tmp_path, seed=11, count=1, smoke=False)
    assert model.training and paired.read_text() == "unchanged"
    assert list(tmp_path.iterdir()) == [paired]


def test_capacity_is_contiguous_and_censored():
    points = dict.fromkeys(LOADS, 1.0)
    points.update({2: 0.9, 4: 0.5, 16: 0.49})
    assert _capacity(points, 0.9) == 2
    assert _capacity(points, 0.5) == 8
    points[1] = 0.49
    assert _capacity(points, 0.5) == "<1"
    del points[1]
    assert _capacity(points, 0.5) is None


def test_real_model_replays_from_zero(tmp_path):
    model = ToyModel("D0", "A-K")
    r = evaluate(model, tmp_path, seed=11, count=1, smoke=False)
    assert r["leakage_ok"] and len(r["memory_off"]) == 3
    assert sum(c["queries"] for c in r["memory_off"]) == 20
    assert model.training and all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("variant", ["D1-L", "L16-L", "M0-d"])
@torch.inference_mode()
def test_batched_gain_and_interference_match_independent_recurrence(variant):
    model = ToyModel(variant, "A-T").eval()
    cases = list(manifests.iter_cases("AT1-seen", seed=11, count=1, phase="screening"))
    cases = [cases[0], cases[1], cases[2], cases[-1]]
    for case, *_, diagnostics in _batch(model, cases, torch.device("cpu"), False, {}):
        _, blocks = decompose(model, case.sample)
        for i, block in enumerate(blocks, 1):
            for stage in ("before", "after"):
                for key in (
                    "target_norm",
                    "gain",
                    "combined_ratio",
                    "random_ratio",
                    "candidate_ratio",
                ):
                    reference = "candidates_ratio" if key == "candidate_ratio" else key
                    assert diagnostics[f"block{i}_{stage}_{key}"] == pytest.approx(
                        block[stage][reference], rel=1e-4, abs=1e-5
                    )
