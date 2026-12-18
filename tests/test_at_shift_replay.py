"""Hand-built histories and checkpoint receipts only. No stream construction."""

import json
import math
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256

import pytest
import torch

from data.manifests import Case
from data.synthetic import TIME, _events
from eval import at_shift_replay as replay
from slrn.model import ToyModel


def _sample(split="near"):
    lags = (8, 16, 31) if split == "near" else (128, 160, 224)
    writes = {384 - d: (TIME, v) for d, v in zip(lags, (0, 77, 255), strict=True)}
    writes[384 - 32] = (TIME, 77)  # collision outside the active grid
    return _events(512, writes, {384: 384 - lags[-1]}, split, lags, (32,))


def test_requests_only_change_public_lag_and_correct_label():
    x = _sample()
    requests = replay._requests(x, "near")
    assert [int(r.lag[384]) for r in requests] == [31, 8, 16]
    assert [int(r.targets[384]) for r in requests] == [255, 0, 77]
    for r in requests:
        for field in ("kind", "key", "value"):
            assert torch.equal(r.public()[field], x.public()[field])
    with pytest.raises(ValueError, match="unexpected validation request"):
        replay._requests(replace(x, split="unknown"), "unknown")
    with pytest.raises(ValueError, match="incorrect targets"):
        replay._requests(replace(x, targets=torch.zeros_like(x.targets)), "near")


def test_head_metrics_use_full_visible_window_and_shift_query_only():
    # A single active rotary pair. Vary K across KV groups, add large
    # out-of-window and future scores, keep the query itself as a rival.
    qkv = torch.zeros(1, 512, 8, 64)
    qkv[0, 384, :4, 0] = 8
    qkv[0, 353, 4:6, 0] = torch.tensor([1, 2])
    qkv[0, 384, 4:6, 0] = 0.5
    qkv[0, [352, 385], 4:6, 0] = 100
    index = torch.tensor([0]), torch.tensor([384])
    target = torch.tensor([353])
    for phase in (384, 353):
        weight, gap = replay._head_metrics(qkv, index, target, torch.tensor([phase]), 32)
        for h, strength in enumerate((1, 1, 2, 2)):
            score = strength * math.cos(phase - 353)
            rival = 0.5 * math.cos(phase - 384)
            expected = math.exp(score) / (30 + math.exp(score) + math.exp(rival))
            assert float(weight[0, h]) == pytest.approx(expected, abs=1e-6)
            assert float(gap[0, h]) == pytest.approx(score - rival, abs=1e-6)


@torch.inference_mode()
def test_forced_routing_only_overrides_query_heads_in_both_native_blocks():
    model = ToyModel("T1", "A-T").eval()
    samples = replay._requests(_sample(), "near")
    inputs, index, _ = replay._inputs(samples)
    rows, times = index
    targets = times - inputs["lag"][index]
    projected, before_out = [], []

    def observe_projection(module, args, output):
        projected.append(output)

    def observe_heads(module, args, output):
        before_out.append(args[0])

    with ExitStack() as stack:
        for block in model.blocks:
            attn = block.attention
            stack.callback(attn.qkv.register_forward_hook(observe_projection).remove)
            stack.callback(attn.out.register_forward_hook(observe_heads).remove)
        native = model(**inputs)[0]
        forced = replay._diagnose(model, samples, "forced")
        restored = model(**inputs)[0]
    assert torch.equal(native, restored)
    assert len(forced) == 3
    for i in range(2):
        v = projected[2 + i][rows, targets, 384:].view(3, 2, 64)
        heads = before_out[2 + i][index].view(3, 4, 64)
        assert torch.equal(heads, v[:, [0, 0, 1, 1]])
        # Later tokens in block two can attend to the edited query.
        assert torch.equal(before_out[i][:, :384], before_out[2 + i][:, :384])
    assert torch.equal(before_out[0][:, 385:], before_out[2][:, 385:])
    assert all("block1_attention_margin" in r["metrics"] for r in forced)
    assert all("block2_output_margin" in r["metrics"] for r in forced)


@torch.inference_mode()
def test_forcing_rejects_invisible_or_shifted_control_and_cleans_up():
    model = ToyModel("T1", "A-T", query_shift=True).eval()
    with pytest.raises(ValueError, match="unexpected validation request"):
        replay._diagnose(model, replay._requests(_sample("seen"), "seen"), "forced")
    samples = replay._requests(_sample(), "near")
    with pytest.raises(ValueError, match="native query phase"):
        replay._diagnose(model, samples, "forced")
    shifted = replay._diagnose(model, samples, "shift")
    for r in shifted:
        for block in (1, 2):
            for head in range(4):
                prefix = f"block{block}_head{head}_"
                assert 0 <= r["metrics"][prefix + "target_weight"] <= 1
                assert math.isfinite(r["metrics"][prefix + "score_gap"])


def test_native_counts_are_required_but_forced_is_descriptive(monkeypatch, tmp_path):
    def result(prediction, target):
        return dict(
            prediction=prediction,
            metrics=dict(
                correct=int(prediction == target), candidate_hit=int(prediction in (0, 77, 255))
            ),
        )

    targets = (255, 0, 77)
    native = [result(y, y) for y in targets]
    forced = [result(13, y) for y in targets]
    row = dict(original_lag=31, native=native, shift=native, forced=forced)
    monkeypatch.setitem(replay._AUDIT, "T1", ("near", 1, 1, 1, 3))
    summary = replay._summarize("T1", [row])
    assert summary["native"]["correct"] == 3
    assert summary["forced"]["accuracy"] == 0
    assert not summary["forced"]["at_least_90_percent"]
    assert summary["forced_minus_native"]["correct"]["interval95"] == [-1, -1]
    json.dumps(summary, allow_nan=False)
    details = replay._write_rows(tmp_path, [row])
    path = tmp_path / details["file"]
    assert json.loads(path.read_bytes()) == row
    assert details["sha256"] == sha256(path.read_bytes()).hexdigest()
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError, match="changed/all-right"):
        replay._summarize("T1", [dict(row, native=forced)])
    with pytest.raises(ValueError, match="distinct triple count"):
        replay._summarize("T1", [])


def test_missing_checkpoint_stops_before_validation(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected generator")

    monkeypatch.setattr(replay.manifests, "iter_cases", forbidden)
    with pytest.raises(FileNotFoundError):
        replay.replay(tmp_path, output_dir=tmp_path / "private")
    assert not (tmp_path / "private").exists()


def test_validation_rejects_wrong_phase_and_incomplete_stream(monkeypatch):
    case = Case("one", _sample(), source="A-T", phase="validation")

    def only_validation(**recipe):
        assert recipe == dict(name="A-T", seed=11, phase="validation", count=1000)
        yield case

    monkeypatch.setattr(replay.manifests, "iter_cases", only_validation)
    with pytest.raises(ValueError, match="validation balance"):
        replay._validation()
    case = replace(case, phase="train")
    with pytest.raises(ValueError, match="invalid validation case"):
        replay._validation()


@pytest.mark.parametrize("error", ["bytes", "identity", "nonfinite", None])
def test_original_receipt_pins_bytes_before_loading(tmp_path, error):
    run = "T0_AT_s11_v011"
    directory = tmp_path / run
    validation = directory / "2442-validation"
    validation.mkdir(parents=True)
    path = directory / "checkpoint-2442.pt"
    tensor = torch.tensor([float("nan") if error == "nonfinite" else 1.0])
    payload = dict(
        identity=("A-T", "T1" if error == "identity" else "T0", "P1"),
        version="v0.11",
        state=dict(task="A-T", seed=11, updates=2442),
        cursor=19536,
        positions=10002432,
        model={"weight": tensor},
    )
    torch.save(payload, path)
    digest = sha256(path.read_bytes()).hexdigest()
    stats = dict(
        updates=2442,
        positions=10002432,
        train_sequences=19536,
        train_data_hash="a" * 64,
        config_hash="b" * 64,
    )
    path.with_suffix(".json").write_text(json.dumps(dict(stats, checkpoint_sha256=digest)))
    manifests = {"validation": replay._VALIDATION}
    report = dict(
        run_id=run,
        status="complete",
        task="A-T",
        seed=11,
        variant="T0",
        permutation="P1",
        precision="fp32",
        evaluation_phase="validation",
        eval_count=1000,
        optimizer_updates=2442,
        dataset_manifest=replay._digest(manifests),
        evaluation=dict(manifests=manifests, cells=[]),
        training=stats,
        train_data_hash=stats["train_data_hash"],
        config_hash=stats["config_hash"],
        checkpoint_sha256=digest,
    )
    (validation / "report.json").write_text(json.dumps(report))
    if error is None:
        weights, _, evidence = replay._checkpoint(tmp_path, "T0")
        assert torch.equal(weights["weight"], tensor)
        assert evidence["checkpoint_sha256"] == digest
        return
    if error == "bytes":
        path.write_bytes(b"corrupt")
    messages = {
        "bytes": "checkpoint SHA-256",
        "identity": "checkpoint identity",
        "nonfinite": "finite CPU FP32",
    }
    with pytest.raises(ValueError, match=messages[error]):
        replay._checkpoint(tmp_path, "T0")


@torch.inference_mode()
def test_global_paired_rows_preserve_native_logits_and_lift():
    native = ToyModel("T0", "A-T").eval()
    shifted = ToyModel("T0", "A-T", query_shift=True).eval()
    shifted.load_state_dict(native.state_dict())
    case = Case("global", _sample("seen"), source="A-T", phase="validation")
    inputs, index, labels = replay._inputs(replay._requests(case.sample, "seen"))
    reference = native(**inputs)[0][index]
    logp = reference.log_softmax(1)
    (row,) = replay._rows(native, shifted, [case])
    assert row["lags"] == [224, 128, 160]
    assert row["targets"] == labels.tolist()
    assert row["case_id"] == case.case_id
    for i, result in enumerate(row["native"]):
        label = int(labels[i])
        alternatives = [j for j in range(3) if j != i]
        lift = logp[i, label] - logp[alternatives, label].mean()
        rival = max(v for j, v in enumerate(reference[i].tolist()) if j != label)
        assert result["prediction"] == int(reference[i].argmax())
        assert result["candidate_logp"] == pytest.approx(logp[i, labels].tolist())
        assert result["metrics"]["margin"] == pytest.approx(float(reference[i, label]) - rival)
        assert result["metrics"]["logp_lift"] == pytest.approx(float(lift), abs=2e-6)
    json.dumps(row, allow_nan=False)
