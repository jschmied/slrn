"""Private signal measurements on short synthetic CPU histories."""

import json
from hashlib import sha256

import pytest
import torch

from data.manifests import Case, fingerprint
from data.synthetic import _events
from eval import shared_signal as signal
from eval import shared_signal_decision as gate
from slrn.shared_model import SharedModel


def _model(arm):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(29)
        return SharedModel(arm)


def _cases():
    for split in ("near", "far"):
        for n in (1, 4, 16):
            writes = {i: (10 + i, 20 + i % 3) for i in range(n)}
            if split == "near":
                # All but the requested write are in the causal future.
                writes = {0: writes[0], **{i + 2: writes[i] for i in range(1, n)}}
                t, w = 1, 0
            else:
                w = n // 2
                t = 128 + w
            queries = {t: w}
            if n > 1:
                queries[max(t + 1, n + 2)] = 3 if split == "near" else 0
            yield Case(
                f"{split}/{n}",
                _events(160, writes, queries, split),
                source="A-K",
                phase="validation",
            )


def _noop():
    pass


@pytest.mark.parametrize("arm", ["S32", "M0"])
def test_rows_and_matrix_reconstruction(tmp_path, monkeypatch, arm):
    monkeypatch.setattr(signal.v2, "_COUNT", 1)
    model = _model(arm)
    model.blocks[1].eval()
    modes = [m.training for m in model.modules()]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    cases = list(_cases())
    receipt = signal.measure(model, cases, tmp_path, _noop)
    assert [m.training for m in model.modules()] == modes
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
    assert json.loads(json.dumps(receipt, allow_nan=False)) == receipt
    path = tmp_path / "signal.jsonl"
    assert receipt["rows_file"] == path.name and path.stat().st_mode & 0o077 == 0
    data = path.read_bytes()
    assert sha256(data).hexdigest() == receipt["rows_sha256"]
    rows = [json.loads(line) for line in data.splitlines()]
    assert receipt["rows"] == len(rows) == 6
    with pytest.raises(FileExistsError):
        signal.measure(model, cases, tmp_path, _noop)
    assert path.read_bytes() == data
    for case, row in zip(cases, rows, strict=True):
        assert row["case_id"] == case.case_id
        cell = receipt["cells"][case.case_id]
        assert cell["input_sha256"] == sha256(fingerprint(case)).hexdigest()
        assert cell["mean_rank"] == row["read_only"]["rank"]
        assert cell["strict_hits"] == (row["read_only"]["rank"] == 1)
        assert cell["full_hits"] == row["full"]["correct"]
        assert len(row["interference"]) == (1 if arm == "S32" else 2)
        assert len(row["blocks"]) == 2
        if arm == "S32":
            assert row["blocks"][0]["read_rms"] == row["blocks"][1]["read_rms"]
        if row["split"] == "near" or row["n"] == 1:
            assert row["load"] == 1 and not row["other_writes"]
            for info in row["interference"]:
                assert not info["other_key_squared"]
                assert info["projected"]["wrong_key_read"] is None
                assert info["matched"]["distractor_norm"] == 0
                assert info["matched"]["target_distractor_cosine"] is None
        for h, block in enumerate(row["blocks"]):
            assert cell["blocks"][h]["read_rms_median"] == block["read_rms"]
            assert cell["blocks"][h]["local_rms_median"] == block["local_rms"]
    _reference(model.eval(), cases[-1].sample, rows[-1])


@torch.inference_mode()
def _reference(model, sample, row):
    t, w = row["query"], row["target_write"]
    traces = []
    logits, _ = model(**{k: v[None] for k, v in sample.public().items()}, traces=traces)
    assert row["full"]["prediction"] == int(logits[0, t].argmax())
    reads = traces[0].reads[:, t] + traces[1].reads[:, t]
    direct = model.head(reads)[0]
    target = row["target"]
    assert row["read_only"]["rank"] == int((direct >= direct[target]).sum())
    assert row["read_only"]["prediction"] == int(direct.argmax())
    assert row["read_only"]["nll"] == pytest.approx(float(-direct.double().log_softmax(0)[target]))
    assert row["other_writes"] == [j for j in range(16) if j != w]
    parts = []
    for h, info in enumerate(row["interference"]):
        memory = model.memory if model.name == "S32" else model.blocks[h].memory
        tr = traces[h]
        f = tr.features
        q = f.queries[:, t]
        query_key = memory._key(q)
        keys = memory._key(f.keys[0, row["other_writes"]])
        squares = (keys @ query_key[0]).square()
        assert info["other_key_squared"] == pytest.approx(squares.tolist(), abs=1e-6)
        for label, state in (
            ("target", tr.writes[:, w]),
            ("other", tr.writes[:, row["other_writes"]].sum(1)),
        ):
            args = (state, q, f.ell[:, t], f.lag[:, t])
            pre = memory.unprojected(*args)
            post = memory.read(*args)
            for stage, expected in (("matched", pre), ("projected", post)):
                torch.testing.assert_close(
                    torch.tensor(info[stage][label]), expected[0], atol=1e-5, rtol=1e-5
                )
        parts.append(info["projected"])
    for label in ("target", "other"):
        expected = torch.tensor(parts[0][label]) + torch.tensor(parts[-1][label])
        torch.testing.assert_close(torch.tensor(row["summed"][label]), expected)
    torch.testing.assert_close(
        torch.tensor(row["summed"]["target"]) + torch.tensor(row["summed"]["other"]),
        reads[0],
        atol=1e-5,
        rtol=1e-5,
    )


def test_tied_direct_prediction_is_not_a_strict_hit(tmp_path, monkeypatch):
    monkeypatch.setattr(signal.v2, "_COUNT", 1)
    model = _model("S32")
    with torch.no_grad():
        model.head[-1].weight.zero_()
    result = signal.measure(model, _cases(), tmp_path, _noop)
    for cell in result["cells"].values():
        assert cell["strict_hits"] == 0 and cell["mean_rank"] == 256


@pytest.mark.parametrize("error", ["floor", "state", "nonfinite"])
def test_invalid_measurement_restores_modes(tmp_path, monkeypatch, error):
    monkeypatch.setattr(signal.v2, "_COUNT", 1)
    model = _model("S32")
    if error == "floor":
        with torch.no_grad():
            model.memory.W_key.weight.zero_()

    def break_forward(module, args, output):
        if error == "state":
            output[1][0].state.add_(1)
        if error == "nonfinite":
            output[0][0, 0, 0] = torch.nan

    with (
        model.register_forward_hook(break_forward),
        pytest.raises((ValueError, FloatingPointError), match=error),
    ):
        signal.measure(model, _cases(), tmp_path, _noop)
    assert model.training


def test_invalid_stream_or_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(signal.v2, "_COUNT", 1)
    model = _model("M0")
    with pytest.raises(ValueError, match="incomplete"):
        signal.measure(model, list(_cases())[:-1], tmp_path, _noop)
    model.variant = "cg-k-v2/M0"
    with pytest.raises(ValueError, match="shared-retrieval"):
        signal.measure(model, _cases(), tmp_path, _noop)
    assert not list(tmp_path.iterdir())


def _signals():
    result = {}
    for name in gate.ARMS:
        rank = 7 if name == "S32" else 5
        result[name] = {
            "name": name,
            "rows_file": "signal.jsonl",
            "rows": 768,
            "rows_sha256": "a" * 64,
            "cells": {
                cell: {
                    "histories": 128,
                    "input_sha256": sha256(cell.encode()).hexdigest(),
                    "blocks": [
                        {"read_rms_median": 0.01, "local_rms_median": 0.9} for _ in range(2)
                    ],
                    "strict_hits": 32 if cell == "far/1" else 0,
                    "rank_sum": 128 * rank,
                    "mean_rank": rank,
                    "full_hits": 37 if name == "S32" else 45,
                }
                for cell in gate.CELLS
            },
        }
    return result


def test_inclusive_signal_gate():
    assert signal.decide is gate.decide
    assert not gate.decide(_signals())["stop"]
    for arm, update, flag in (
        ("M0", {"strict_hits": 31}, "M0_direct"),
        ("S32", {"strict_hits": 31}, "S32_direct"),
        ("S32", {"rank_sum": 897, "mean_rank": 897 / 128}, "mean_rank"),
        ("S32", {"full_hits": 36}, "full_hits"),
    ):
        signals = _signals()
        signals[arm]["cells"]["far/1"].update(update)
        decision = gate.decide(signals)
        assert decision["stop"] and [k for k, v in decision["checks"].items() if not v] == [flag]


@pytest.mark.parametrize(
    "fault", ["hash", "pair", "count", "rank", "zero_read", "zero_local", "nan"]
)
def test_invalid_signal_receipts(fault):
    signals = _signals()
    cell = signals["M0"]["cells"]["far/1"]
    if fault == "hash":
        signals["S32"]["rows_sha256"] = ""
    if fault == "pair":
        signals["S32"]["cells"]["near/16"]["input_sha256"] = "f" * 64
    if fault == "count":
        cell["histories"] -= 1
    if fault == "rank":
        cell["rank_sum"] += 1
    if fault.startswith("zero"):
        cell["blocks"][1][fault.split("_")[1] + "_rms_median"] = 0
    if fault == "nan":
        cell["blocks"][0]["read_rms_median"] = float("nan")
    with pytest.raises(ValueError):
        gate.decide(signals)


@torch.inference_mode()
def test_mixed_causal_loads_and_corrupted_read():
    model = _model("S32").eval()
    first = list(_cases())[1]
    sample = _events(160, {0: (1, 4), 2: (2, 4), 3: (3, 2), 8: (9, 9)}, {5: 2, 11: 8}, "near")
    second = Case("other", sample, source="A-K", phase="validation")
    cases = [first, second]
    rows = list(signal._batch(model, cases, torch.device("cpu"), _noop))
    assert [r["other_writes"] for r in rows] == [[], [0, 3]]
    assert [len(r["interference"][0]["other_key_squared"]) for r in rows] == [0, 2]
    assert rows[1]["interference"][0]["projected"]["wrong_key_read"] is not None

    def corrupt(module, args, output):
        output[0][2][:, 5] += 1

    with (
        model.memory.register_forward_hook(corrupt),
        pytest.raises(ValueError, match="native projection"),
    ):
        list(signal._batch(model, cases, torch.device("cpu"), _noop))


def test_changed_private_rows_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(signal.v2, "_COUNT", 1)
    model = _model("M0")
    path = tmp_path / "signal.jsonl"

    def tamper():
        if model.training and path.exists():
            with path.open("ab") as out:
                out.write(b" ")

    with pytest.raises(ValueError, match="signal rows changed"):
        signal.measure(model, _cases(), tmp_path, tamper)
