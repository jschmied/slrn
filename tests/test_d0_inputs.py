"""Offline repository checks and handcrafted evidence only."""

import json
from hashlib import sha256

import pytest
import torch

from eval import d0_inputs as inputs
from slrn import gain
from slrn.config import resolve_config
from slrn.model import ToyModel
from slrn.train import digest, file_hash


def test_receipts(monkeypatch):
    evidence = inputs.verify_receipts()
    assert evidence["summary"]["chapter6"]["decision"] == "screen_pass"
    assert evidence["audit"]["manifests"]["A1"]["histories"] == 8000
    assert "eval/d0_inputs.py" not in evidence["original_code"]
    monkeypatch.setitem(inputs._ORIGINAL, "slrn/model.py", "wrong")
    with pytest.raises(ValueError, match="D0 config_hash"):
        inputs.verify_receipts()


def test_changed_dependency_or_receipt(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(
            inputs, "file_hash", lambda p: "other" if p.name == "model.py" else file_hash(p)
        )
        with pytest.raises(ValueError, match="slrn/model.py"):
            inputs.verify_receipts()
    monkeypatch.setitem(inputs._RECEIPTS, "gain-summary.json", "other")
    with pytest.raises(ValueError, match="gain-summary.json SHA-256"):
        inputs.verify_receipts()


def _case(case_id):
    queries = [
        {
            "position": 128 + i,
            "write_position": i,
            "lag": 128,
            "load_at_query": 16,
            "intervening_writes": 15 - i,
            "prediction": 1,
            "target": i,
            "correct": int(i == 1),
            "nll": 2.0,
        }
        for i in range(8)
    ]
    queries[0].update(target_only_nll=2.5, intact_minus_target_only_nll=-0.5)
    return {
        "name": "A1",
        "split": "far",
        "n": 16,
        "case_id": case_id,
        "queries": 8,
        "lags": [128] * 8,
        "correct": 1,
        "query_metadata": queries,
        "leakage_max_abs": 0.0,
    }


@pytest.mark.parametrize(
    "change",
    [
        {"prediction": 256},
        {"target_only_nll": float("inf")},
        {"nll": float("nan")},
        {"intact_minus_target_only_nll": 0.5},
        {"load_at_query": 15},
        {"position": 127},
        {"write_position": 1},
        {"target": False},
        {"correct": 1},
    ],
)
def test_bad_baseline(change):
    row = _case("bad-case")
    row["query_metadata"][0].update(change)
    with pytest.raises(ValueError, match="bad-case"):
        inputs._validate_case(row)


def test_paired_rows(tmp_path):
    path = tmp_path / "paired.jsonl"
    row = _case("id")
    line = json.dumps(row) + "\n"
    path.write_text(line)
    with pytest.raises(ValueError, match="count"):
        inputs._cases(path, file_hash(path))
    with pytest.raises(ValueError, match="SHA-256"):
        inputs._cases(path, "wrong")
    path.write_text(line * 2)
    with pytest.raises(ValueError, match="duplicate"):
        inputs._cases(path, file_hash(path))
    reference = {"id": row, "next": _case("next")}
    with pytest.raises(ValueError, match="row 0"):
        inputs._match("M0", reference, dict(reversed(reference.items())))
    other = _case("id")
    other["query_metadata"][-1]["target"] = 42
    with pytest.raises(ValueError, match="M0 id query 7 target"):
        inputs._match("M0", reference, dict(reference, id=other))


def _report(arm, row, audit):
    options = dict(gain.settings(arm, init_seed=21, data_seed=22), audit_sha256=digest(audit))
    cfg = resolve_config("A-K", arm, "P1", 21, "screening") | options
    training = {
        "task": "A-K",
        "seed": 22,
        "updates": 977,
        "train_sequences": 7816,
        "positions": 4001792,
        "config_hash": row["config_hash"],
        "train_data_hash": audit["train_sha256"]["977"],
    }
    evaluation = {
        "manifests": audit["manifests"],
        "paired_file": "paired.jsonl",
        "leakage_ok": True,
        "leakage_checks": [{"max_abs": 0.0}],
        "memory_off": [{}],
        "gain_diagnostics": {"nonquery_reads_zero": True, "target_only": {"sequences": 1000}},
    }
    return dict(
        **options,
        **inputs._ENV,
        task="A-K",
        variant=arm,
        permutation="P1",
        seed=21,
        optimizer_updates=977,
        run_id=f"{arm}_ak-read-gain-v1_init21_data22",
        revision=inputs.REVISION,
        git_commit=inputs.REVISION,
        dirty=False,
        status="complete",
        config=cfg,
        config_hash=row["config_hash"],
        eval_count=1000,
        eval_batch_size=7,
        evaluation_phase="screening",
        load_policy="full_load",
        dataset_manifest=digest(audit["manifests"]),
        training=training,
        evaluation=evaluation,
        train_data_hash=training["train_data_hash"],
        checkpoint_sha256=row["checkpoint_sha256"],
        paired_sha256=row["paired_sha256"],
    )


def test_verify_inputs(tmp_path, monkeypatch):
    evidence = inputs.verify_receipts()
    reports = {
        a: f"{a}_ak-read-gain-v1_init21_data22/0977-screening/report.json" for a in evidence["runs"]
    }
    controls = {a: reports[a].replace("screening", "validation") for a in ("T0", "T1")}
    summary = dict(evidence["summary"], reports=reports, validation=[controls])
    root = tmp_path / "gain-summary.json"
    root.write_text(json.dumps(summary))
    (tmp_path / "gain-audit.json").write_text(json.dumps(evidence["audit"]))
    paired = json.dumps(dict(_case("0"), name="A1-sequence")) + "\n"
    paired += "".join(json.dumps(_case(str(i))) + "\n" for i in range(1000))
    for arm in inputs.ARMS:
        path = tmp_path / reports[arm]
        path.parent.mkdir(parents=True)
        path.with_name("paired.jsonl").write_text(paired)
        weights = path.parent.parent / "checkpoint-0977.pt"
        weights.write_text(arm)
        row = evidence["runs"][arm]
        row.update(
            checkpoint_sha256=file_hash(weights), paired_sha256=sha256(paired.encode()).hexdigest()
        )
        report = _report(arm, row, evidence["audit"])
        path.write_text(json.dumps(report))
        row["report_sha256"] = file_hash(path)
        record = dict(report["training"], checkpoint_sha256=file_hash(weights))
        weights.with_suffix(".json").write_text(json.dumps(record))
    monkeypatch.setattr(inputs, "verify_receipts", lambda: evidence)
    arms = inputs.verify_inputs(tmp_path)
    assert tuple(arms) == ("D0", "M0", "M0-d")
    assert list(arms["D0"].cases) == list(map(str, range(1000)))
    assert arms["M0"].cases["99"] == _case("99")
    assert arms["M0-d"].weights == weights
    assert arms["M0-d"].report == report

    report["config"]["seed"] = 11
    with pytest.raises(ValueError, match="config_hash"):
        inputs._verify_report(arm, report, row, evidence["audit"])
    directory = (tmp_path / reports["D0"]).parent
    for target, replacement in (
        (directory / "paired.jsonl", b"{}\n"),
        (directory.parent / "checkpoint-0977.pt", b"corrupt"),
        (directory.parent / "checkpoint-0977.json", b"{}"),
        (directory / "report.json", b"{}"),
        (tmp_path / "gain-audit.json", b'{"a":1,"a":2}'),
        (root, json.dumps(dict(summary, status="stopped")).encode()),
    ):
        data = target.read_bytes()
        target.write_bytes(replacement)
        with pytest.raises(ValueError, match=target.name):
            inputs.verify_inputs(tmp_path)
        target.write_bytes(data)


@pytest.mark.parametrize("arm", inputs.ARMS)
def test_model(tmp_path, monkeypatch, arm):
    evidence = inputs.verify_receipts()
    monkeypatch.setattr(inputs, "verify_receipts", lambda: evidence)
    model = ToyModel(arm)
    options = gain.settings(arm, init_seed=21, data_seed=22)
    gain.install(model, options)
    saved = {
        "version": "v0.11",
        "state": {"task": "A-K", "seed": 22, "updates": 977},
        "identity": ("A-K", arm, "P1"),
        "cursor": 7816,
        "positions": 4001792,
        "model": model.state_dict(),
    }
    if arm == "D0":
        saved["read_gain_record_sha256"] = gain.RECORD_SHA256
    path = tmp_path / "weights.pt"

    def fixture():
        torch.save(saved, path)
        expected = file_hash(path)
        evidence["runs"][arm]["checkpoint_sha256"] = expected
        return inputs.VerifiedArm({"variant": arm, "checkpoint_sha256": expected}, path, {})

    entry = fixture()
    before = torch.get_rng_state()
    loaded = inputs.load_model(arm, entry, "cpu")
    assert torch.equal(before, torch.get_rng_state())
    assert not loaded.training
    assert torch.equal(model.key.weight, loaded.key.weight)
    gain.check(loaded, options)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        inputs.load_model(arm, entry, "cpu")
    if arm == "D0":
        saved["model"]["blocks.1.read_gain"].fill_(1)
        error = "gain mismatch"
    elif arm == "M0":
        saved["model"]["key.weight"][0, 0] = float("nan")
        error = "FP32 weight"
    else:
        saved["identity"] = ("A-K", "M0", "P1")
        error = "identity"
    with pytest.raises(ValueError, match=error):
        inputs.load_model(arm, fixture(), "cpu")
