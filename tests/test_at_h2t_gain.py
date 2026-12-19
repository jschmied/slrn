"""Frozen-gain protocol checks on hand-built histories. No matrix stream or fit."""

import json
import math
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import pytest
import torch

from data.synthetic import TIME, _events
from slrn import at_h2t_gain as parent
from slrn import at_h2t_gain_run as worker
from slrn.at_h2t import SEED, H2TModel
from slrn.train import digest, file_hash


def test_gain_from_frozen_read_scale():
    root = Path(__file__).resolve().parents[1] / "docs/results/at-h2t-frozen-2026-12-19"
    ratios = {}
    for model in parent.MODELS:
        cell = json.loads((root / (model + ".json")).read_bytes())["N1"]
        ratios[model] = [cell[f"block{i}"]["original"]["projected_over_local"][1] for i in range(2)]
    control = median(ratios.pop("M0"))
    spectral = median([x for row in ratios.values() for x in row])
    assert 2 ** round(math.log2(control / spectral)) == parent.GAIN == 256


def _sample():
    return _events(512, {255: (TIME, 17), 287: (TIME, 33)}, {415: 255}, "seen", (128, 160))


def _model(family, perm="P1"):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        return H2TModel(family, perm).eval()


@pytest.mark.parametrize(
    "family,perm", [("D0-L", "P1"), ("D1-L", "P1"), ("D1-L", "P2"), ("M0", "P1")]
)
@torch.inference_mode()
def test_gain_placement_and_cleanup(family, perm):
    model = _model(family, perm)
    sample = _sample()
    values = sample.value.clone()
    values[255], values[287] = sample.value[287], sample.value[255]
    predict = worker.Predictor()
    state = worker._state(model)
    unity, amplified = predict(model, [sample], [values], lambda: None, parity=True)
    assert predict.sequences == {"native": 1, "unity": 1, "amplified": 1}
    assert not torch.equal(unity, amplified)
    assert not any(hasattr(b, "read_gain") for b in model.blocks)
    assert worker._state(model) == state and int(sample.value[255]) == 17
    # Independent reference, multiply each final read projection via a hook.
    public = {k: v[None] for k, v in sample.public().items()}
    public["value"] = values[None]
    assert torch.equal(unity, model(**public)[0][:, 415])
    for block in model.blocks:
        projection = block.memory.W_out if family == "M0" else block.memory.W_read_b
        projection.register_forward_hook(lambda m, x, y: y * 256)
    assert torch.equal(amplified, model(**public)[0][:, 415])


def test_stop_restores_native_blocks(monkeypatch):
    model = _model("M0")

    def fake(model, *_):
        return torch.tensor([float(hasattr(model.blocks[0], "read_gain"))])

    monkeypatch.setattr(worker, "_forward", fake)
    with pytest.raises(ValueError, match="unity"):
        worker.Predictor()(model, [_sample()], None, lambda: None, True)
    assert not any(hasattr(b, "read_gain") for b in model.blocks)
    model.blocks[1].read_gain = 7
    with pytest.raises(ValueError, match="unmodified"):
        worker.Predictor()(model, [_sample()], None, lambda: None, True)
    assert model.blocks[1].read_gain == 7


def test_selection_rejects_reordering(monkeypatch):
    samples = [SimpleNamespace(sample=_sample(), case_id=str(i)) for i in range(2)]
    monkeypatch.setattr(worker.frozen, "select_cases", lambda *_: samples)
    monkeypatch.setattr(worker, "_grid", lambda items: {(2, 160): items})
    monkeypatch.setattr(worker, "SWAPS_SHA256", digest([(2, 160, "0"), (2, 160, "1")]))
    monkeypatch.setattr(worker.at_h2t, "iter_cases", lambda s: iter([]))
    with pytest.raises(ValueError, match="near stream"):
        worker._cases(None, None, None, lambda: None)
    samples.reverse()
    with pytest.raises(ValueError, match="swap subset"):
        worker._cases(None, None, None, lambda: None)


def test_parent_checks_files_and_work(tmp_path, monkeypatch):
    ticket = {"gain": 256}
    (tmp_path / "attempt.json").write_text(json.dumps(ticket))
    report = {
        "attempt": ticket,
        "models": {},
        "matrix_report_sha256": parent.REPORT_SHA256,
        "gain": 256,
        "passed": True,
        "updates": 0,
        "charged_train_positions": 0,
        "cumulative_positions": 76439552,
        "forward_positions": 35979264,
    }
    ids = [(2, 160, "test")]
    monkeypatch.setattr(parent, "SWAPS_SHA256", digest(ids))
    close = [
        (2**k, d, str((k, d, i))) for k in range(8) for d in (8, 16, 24, 31) for i in range(250)
    ]
    for name in parent.MODELS:
        record = report["models"][name] = {"sequences": dict(parent.COUNTS)}
        for stream, rows in [("near", close), ("swaps", ids)]:
            path = tmp_path / f"{name}-{stream}.jsonl"
            path.write_text(
                "".join(json.dumps({"load": n, "lag": d, "case_id": i}) + "\n" for n, d, i in rows)
            )
            record[stream + "_sha256"] = file_hash(path)
            record[stream] = {"count": len(rows)}
    parent.verify(tmp_path, report, ticket)
    for key in ["updates", "charged_train_positions", "gain", "forward_positions"]:
        with pytest.raises(ValueError, match="receipt"):
            parent.verify(tmp_path, {**report, key: 1}, ticket)
    record["sequences"]["native"] -= 1
    with pytest.raises(ValueError, match="parity"):
        parent.verify(tmp_path, report, ticket)
    record["sequences"]["native"] += 1
    path.write_text("")
    with pytest.raises(ValueError, match="checksum"):
        parent.verify(tmp_path, report, ticket)


def test_guard(tmp_path, monkeypatch):
    matrix = tmp_path / "matrix"
    matrix.mkdir()
    args = SimpleNamespace(
        matrix_root=matrix, root=tmp_path / "out", dispatcher_id="test", remaining_seconds=350
    )
    with pytest.raises(TimeoutError):
        parent.dispatch(args)
    assert not args.root.exists()
    args.remaining_seconds = 999
    args.root = matrix / "out"
    with pytest.raises(ValueError, match="outside"):
        parent.dispatch(args)
    args.root = tmp_path / "out"

    class Hung:
        exitcode = None
        alive = True

        def start(self):
            pass

        def join(self, timeout):
            pass

        def is_alive(self):
            return self.alive

        def kill(self):
            self.alive = False

    child = Hung()
    monkeypatch.setattr(
        parent.multiprocessing,
        "get_context",
        lambda mode: SimpleNamespace(Process=lambda **kw: child),
    )
    with pytest.raises(TimeoutError, match="deadline"):
        parent.dispatch(args)
    assert not child.alive
    assert (args.root / "interrupted.json").exists() and not (args.root / "report.json").exists()
    assert json.loads((args.root / "attempt.json").read_text())["limit_s"] == 520
    with pytest.raises(FileExistsError):
        parent.dispatch(args)


def test_both_streams_with_real_predictor(tmp_path, monkeypatch):
    from data.manifests import Case
    from data.synthetic import LOADS, OFFSETS
    from eval import at_h2t_gain_near

    monkeypatch.setattr(at_h2t_gain_near, "_PER_OFFSET", 1)
    monkeypatch.setattr(worker, "SWAP_COUNTS", (8, 8, 0))
    monkeypatch.setattr(worker, "COUNTS", {"native": 48, "unity": 48, "amplified": 48})
    model = _model("M0")
    distant = [Case(str(i), _sample(), source="seen") for i in range(8)]
    close = []
    for n in LOADS:
        for d in OFFSETS["near"]:
            writes = {j: (TIME, j) for j in range(n - 1)}
            writes[400 - d] = (TIME, 255)
            s = _events(512, writes, {400: 400 - d}, "near", (d,))
            close.append(Case(str((d, n)), s, source="near"))
    # Use native scores for the independent matrix baseline.
    with torch.inference_mode():
        fields = {
            k: torch.stack([c.sample.public()[k] for c in close]) for k in close[0].sample.public()
        }
        hits = (model(**fields)[0][:, 400].argmax(-1) == 255).tolist()

    def metrics(values):
        return {"accuracy": {"numerator": sum(values), "denominator": len(values)}}

    cells = []
    for i, n in enumerate(LOADS):
        group = hits[4 * i : 4 * i + 4]
        cells.append(
            {
                "model": "M0",
                "stream": "near",
                "n": n,
                "histories": 4,
                "metrics": metrics(group),
                "by_offset": {
                    str(d): metrics([hit]) for d, hit in zip(OFFSETS["near"], group, strict=True)
                },
            }
        )
    result = worker._measure(model, "M0", distant, close, {"cells": cells}, tmp_path, lambda: None)
    assert result["sequences"] == worker.COUNTS
    assert result["swaps"]["overall"]["effective"] == 8
    assert result["swaps"]["overall"]["amplified"]["joint_correct"] == 0
    assert len(result["near"]["by_load"]) == 8
    assert all(p.grad is None for p in model.parameters())
