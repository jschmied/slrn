"""Small CPU integration fixtures. No original data, optimizer step or CUDA."""

import hashlib
import io
import json
from copy import deepcopy

import pytest
import torch

from data.manifests import Case
from data.synthetic import _events
from eval import cg_read_path as job
from slrn import budget
from slrn.cg_k_v2 import CGModel


def _cases():
    groups = {}
    for split, lag in (("near", 5), ("far", 192)):
        for n in (1, 4, 16):
            writes = {i: (i + 1, 200 - i) for i in range(n)}
            cell = f"{split}/{n}"
            groups[cell] = [Case(cell, _events(512, writes, {n - 1 + lag: n - 1}, split))]
    return groups


def _moments(model):
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=budget.PEAK_LR, weight_decay=0.1, foreach=False)
    budget.make_scheduler(opt)
    saved = opt.state_dict()
    saved["param_groups"][0]["lr"] = budget.lr_for_update(246)
    saved["state"] = {
        i: {
            "step": torch.tensor(245.0),
            "exp_avg": torch.zeros_like(p),
            "exp_avg_sq": torch.ones_like(p),
        }
        for i, p in enumerate(params)
    }
    return saved


def test_synthetic_chain(tmp_path, monkeypatch):
    # Exercise all the live components on six handcrafted histories per arm.
    monkeypatch.setattr(job.decision, "_COUNT", 1)
    groups = _cases()
    monkeypatch.setattr(job.at_shift, "source", lambda: "abc")
    monkeypatch.setattr(job.source, "evidence", lambda root: ({}, {}))
    initial, trained, records, optimizers, reference = {}, {}, {}, {}, {}
    for arm in job.MEMORY:
        torch.manual_seed(61)
        m = CGModel(arm).eval()
        initial[arm] = m
        trained[arm] = deepcopy(m)
        records[arm] = {
            "initial_state_sha256": job._state_hash(m),
            "state_sha256": job._state_hash(m),
            "steps": [{"lr": budget.lr_for_update(245)}],
            "checkpoint_sha256": "fake",
        }
        optimizers[arm] = _moments(m)
        reference[arm] = {}
        for cell, cases in groups.items():
            (row,) = job.replay.run_batch(m, cases, None)
            reference[arm][cell] = {**row["scores"]["native"], "blocks": row["blocks"]}
    monkeypatch.setattr(job.source, "models", lambda *a: (initial, trained, records, optimizers))
    monkeypatch.setattr(job.source, "inputs", lambda *a: (groups, reference))
    native_gradient = job.grad.gradients
    monkeypatch.setattr(
        job.grad, "gradients", lambda model, cases: native_gradient(model, cases * 8)
    )
    root = tmp_path / "v2"
    root.mkdir()
    dest = tmp_path / "out"
    result = job.run(root, dest)
    assert result["training_positions"] == 0 and result["decision"]
    assert json.loads((dest / "report.json").read_bytes()) == result
    for stage in ("initial", "245"):
        for arm, record in result[stage].items():
            assert not record["prediction_disagreements"]
            assert record["rows_sha256"] == job.file_hash(dest / record["rows_file"])
            assert record["summary"]["histories"] == 6
            assert bool(record.get("derivative")) == (stage == "245")
    assert not list(root.iterdir())


def test_load_verified_bytes_only():
    m = CGModel("M0").eval()
    payload = {
        "version": "v0.11",
        "state": {"task": "A-K", "seed": 62, "updates": 245},
        "cursor": 1960,
        "positions": 245 * 4096,
        "identity": ("A-K", "cg-k-v2/M0", "P1"),
        "model": m.state_dict(),
        "optimizer": _moments(m),
        "scheduler": {"last_epoch": 245},
        "cuda_rng": [torch.zeros(8)],
    }
    buf = io.BytesIO()
    torch.save(payload, buf)
    raw = buf.getvalue()
    record = {
        "checkpoint_sha256": hashlib.sha256(raw).hexdigest(),
        "state_sha256": job._state_hash(m),
    }
    other = CGModel("M0").eval()
    before = torch.get_rng_state()
    assert job.source._load(other, raw, record)["state"]
    assert torch.equal(before, torch.get_rng_state())
    assert job._state_hash(other) == job._state_hash(m)
    with pytest.raises(ValueError, match="changed"):
        job.source._load(m, raw + b"!", record)
    with pytest.raises(ValueError, match="identity"):
        job.source._load(CGModel("D0"), raw, record)
    with pytest.raises(ValueError, match="hash"):
        job.source._load(m, raw, {**record, "state_sha256": "bad"})


def test_native_tolerances():
    score = {"prediction": 0, "margin": 0.0001, "nll": 5.0}
    blocks = [{"read_rms": 0.001, "local_rms": 1.0}] * 2
    row = {"scores": {"native": score}, "blocks": blocks}
    original = {**score, "blocks": blocks}
    assert not job._compare(row, original)
    assert job._compare(row, {**original, "prediction": 1})
    for change in (
        {"prediction": 1, "margin": 0.00105},
        {"nll": 5.01},
        {"margin": float("nan")},
        {"blocks": [dict(blocks[0], read_rms=0.0011)] * 2},
    ):
        with pytest.raises(ValueError, match="unmatched"):
            job._compare(row, {**original, **change})


def test_stop_before_measurement(tmp_path, monkeypatch):
    monkeypatch.setattr(job.at_shift, "source", lambda: "abc")
    root = tmp_path / "old"
    (root / "signal").mkdir(parents=True)
    (root / "signal" / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="separate"):
        job.run(root, root / "nested")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="signal report"):
        job.run(root, out)
    assert (out / "stopped.json").is_file() and not (out / "report.json").exists()
    with pytest.raises(FileExistsError):
        job.run(root, out)


@pytest.mark.parametrize("value", [0.0, float("inf"), float("nan")])
def test_bad_calibration(value):
    medians = {arm: [1.0, 1.0] for arm in job.MEMORY}
    medians["C2-0"][0] = value
    with pytest.raises(ValueError, match="calibration"):
        job._scales(medians)


def test_wrong_initialization_stops_before_loading_weights(tmp_path, monkeypatch):
    audit = {"train_sha256": {"245": "train"}, "ordered_ids_sha256": {"train": "ids"}}
    report = {"attempt": {}, "fits": {}}
    for arm in job.MEMORY:
        torch.manual_seed(61)
        rec = {
            "variant": "cg-k-v2/" + arm,
            "binding": {"attempt_sha256": job.source.digest(report["attempt"])},
            "training_hashes": audit["train_sha256"],
            "train_data_hash": "train",
            "ordered_train_ids_sha256": "ids",
            "initial_state_sha256": job._state_hash(CGModel(arm)) if arm != "M0" else "wrong",
        }
        report["fits"][arm] = {}
        (tmp_path / arm).mkdir()
        (tmp_path / arm / "checkpoint-0245.json").write_text(json.dumps(rec))
    monkeypatch.setattr(job.source, "_load", lambda *a: pytest.fail("loaded early"))
    with pytest.raises(ValueError, match="M0 initial tensor"):
        job.source.models(tmp_path, report, audit)


def test_wrong_signal_pairing():
    case = _cases()["far/16"][0]
    q = case.sample.queries[0]
    row = {
        "name": "D0",
        "case_id": case.case_id,
        "split": "far",
        "n": 16,
        "query": q.position,
        "target_write": 15,
        "target": 185,
        "wrong_key_write": 0,
        "unity": {"prediction": 186, "correct": False},
    }
    assert job.source._original(row, "D0", case) == row["unity"]
    for field in ("case_id", "wrong_key_write", "query", "target_write", "target"):
        with pytest.raises(ValueError, match="unmatched"):
            job.source._original({**row, field: None}, "D0", case)
