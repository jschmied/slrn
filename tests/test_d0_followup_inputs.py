"""Only public receipts and handcrafted D0 fixtures."""

import json

import pytest
import torch

from eval import d0_followup_inputs as inputs
from eval.d0_diagnostic import _fixture
from eval.screen import _Summary
from slrn import gain
from slrn.config import resolve_config
from slrn.model import ToyModel
from slrn.train import digest, file_hash


@pytest.mark.parametrize("stage,seed,count", [(1, 21, 36), (2, 31, 43)])
def test_receipts(stage, seed, count):
    evidence = inputs.verify_receipts(stage)
    assert list(evidence["runs"]) == ["D0"]
    assert evidence["first_query"]["arm"] == "D0"
    assert evidence["audit"]["data_seed"] == seed + 1
    assert evidence["summary"]["chapter6"]["decision"] == "screen_pass"
    assert evidence["options"]["init_seed"] == seed
    assert len(evidence["original_code"]) == count
    assert not any("d0_" in path for path in evidence["original_code"])


@pytest.mark.parametrize("stage", [True, 1.0, "2", 0, 3])
def test_bad_stage(stage):
    with pytest.raises(ValueError, match="stage"):
        inputs.verify_receipts(stage)


def test_separate_inventories(monkeypatch, tmp_path):
    with monkeypatch.context() as patch:
        patch.setattr(inputs, "_SINGLE", tmp_path)
        inputs.verify_receipts(1)
    monkeypatch.setattr(inputs.base, "RESULTS", tmp_path)
    inputs.verify_receipts(2)
    with monkeypatch.context() as patch:
        patch.setitem(inputs._ADDED, "slrn/single_write.py", "changed")
        with pytest.raises(ValueError, match="single_write.py"):
            inputs.verify_receipts(2)
    with monkeypatch.context() as patch:
        patch.setitem(inputs.base._ENV, "precision", "fp16")
        with pytest.raises(ValueError, match="config_hash"):
            inputs.verify_receipts(2)
    monkeypatch.setitem(inputs._RECEIPTS, "first-query.csv", "changed")
    with pytest.raises(ValueError, match="first-query.csv"):
        inputs.verify_receipts(2)


def _root(root, stage, evidence):
    summary = evidence["summary"]
    if stage == 1:
        reports = {
            a: f"{a}_ak-read-gain-v1_init21_data22/0977-screening/report.json"
            for a in evidence["screen_arms"]
        }
        controls = {a: reports[a].replace("screening", "validation") for a in ("T0", "T1")}
        summary = dict(summary, reports=reports, validation=[controls])
    name = "gain" if stage == 1 else "single-write"
    (root / f"{name}-audit.json").write_text(json.dumps(evidence["audit"]))
    path = root / f"{name}-summary.json"
    path.write_text(json.dumps(summary))
    return path


def _report(evidence):
    row = evidence["runs"]["D0"]
    options = evidence["options"]
    audit = evidence["audit"]
    seed = options["init_seed"]
    training = {
        "task": "A-K",
        "seed": seed + 1,
        "updates": 977,
        "train_sequences": 7816,
        "positions": 4001792,
        "train_data_hash": audit["train_sha256"]["977"],
        "config_hash": row["config_hash"],
    }
    cells = [
        {"name": name, "split": "far", "n": n, "sequences": 1000}
        for name, n in (("A1", 16), ("A2-H2-K", 4), ("A2-H2-K", 16))
    ]
    evaluation = {
        "manifests": audit["manifests"],
        "paired_file": "paired.jsonl",
        "leakage_ok": True,
        "memory_off": cells,
        "leakage_checks": [dict(c, max_abs=0.0, memory_off=True) for c in cells],
        "gain_diagnostics": {"nonquery_reads_zero": True, "target_only": cells[0]},
    }
    return dict(
        **options,
        **evidence["environment"],
        task="A-K",
        variant="D0",
        permutation="P1",
        seed=seed,
        run_id=evidence["run_id"],
        status="complete",
        dirty=False,
        revision=evidence["revision"],
        git_commit=evidence["revision"],
        optimizer_updates=977,
        eval_count=1000,
        eval_batch_size=32,
        evaluation_phase="screening",
        load_policy="full_load",
        config_hash=row["config_hash"],
        config=resolve_config("A-K", "D0", "P1", seed, "screening") | options,
        dataset_manifest=digest(audit["manifests"]),
        train_data_hash=training["train_data_hash"],
        training=training,
        evaluation=evaluation,
        checkpoint_sha256=row["checkpoint_sha256"],
        paired_sha256=row["paired_sha256"],
    )


@pytest.mark.parametrize("stage", [1, 2])
def test_d0_only(tmp_path, monkeypatch, stage):
    evidence = inputs.verify_receipts(stage)
    root_summary = _root(tmp_path, stage, evidence)
    arm = tmp_path / evidence["run_id"]
    output = arm / "0977-screening"
    output.mkdir(parents=True)
    weights = arm / "checkpoint-0977.pt"
    weights.write_bytes(b"fixture")
    paired = output / "paired.jsonl"
    scores = [(1, i, 2.0) for i in range(8)]
    extra = {"target_only_nll": 1.5, "intact_minus_target_only_nll": 0.5}
    case = _Summary().record("A1", _fixture(0), scores, None, scores, 0.0, extra)
    lines = [json.dumps(dict(case, case_id=str(i))) + "\n" for i in range(1000)]
    paired.write_text("".join(lines))
    row = evidence["runs"]["D0"]
    row.update(checkpoint_sha256=file_hash(weights), paired_sha256=file_hash(paired))
    report = _report(evidence)
    path = output / "report.json"
    path.write_text(json.dumps(report))
    row["report_sha256"] = file_hash(path)
    sidecar = weights.with_suffix(".json")
    sidecar.write_text(json.dumps(dict(report["training"], checkpoint_sha256=file_hash(weights))))
    monkeypatch.setattr(inputs, "verify_receipts", lambda s: evidence)
    verified = inputs.verify_inputs(stage, tmp_path)
    assert verified.weights == weights and verified.report == report
    assert list(verified.cases) == list(map(str, range(1000)))
    assert verified.cases["0"]["query_metadata"] == case["query_metadata"]

    for target, altered in (
        (root_summary, b'{"status":"stopped"}'),
        (sidecar, b"{}"),
        (path, b"{}"),
        (weights, b"changed"),
        (paired, "".join(reversed(lines)).encode()),
    ):
        original = target.read_bytes()
        target.write_bytes(altered)
        with pytest.raises(ValueError, match=target.name):
            inputs.verify_inputs(stage, tmp_path)
        target.write_bytes(original)


def test_single_write_report():
    evidence = inputs.verify_receipts(2)
    report = _report(evidence)
    for field in (
        "run_id",
        "derivation_sha256",
        "calibration_sha256",
        "train_data_hash",
        "unscaled",
    ):
        with pytest.raises(ValueError, match=field):
            inputs._verify_report({**report, field: "other"}, evidence)
    report["evaluation"]["leakage_checks"][0]["max_abs"] = 1.0
    with pytest.raises(ValueError, match="leakage"):
        inputs._verify_report(report, evidence)
    report["config"]["seed"] = 21
    with pytest.raises(ValueError, match="configuration"):
        inputs._verify_report(report, evidence)


def test_wrong_stage_stops_before_read(tmp_path):
    report = _report(inputs.verify_receipts(2))
    entry = inputs.VerifiedArm(report, tmp_path / "must-not-open.pt", {})
    with pytest.raises(ValueError, match="D0 report experiment"):
        inputs.load_model(1, entry, "cpu")


@pytest.mark.parametrize("stage", [1, 2])
def test_restricted_load(stage, tmp_path, monkeypatch):
    evidence = inputs.verify_receipts(stage)
    monkeypatch.setattr(inputs, "verify_receipts", lambda s: evidence)
    options = evidence["options"]
    model = ToyModel("D0")
    gain.install(model, options)
    saved = {
        "version": "v0.11",
        "state": {"task": "A-K", "seed": options["data_seed"], "updates": 977},
        "cursor": 7816,
        "positions": 4001792,
        "identity": ("A-K", "D0", "P1"),
        "read_gain_record_sha256": gain.RECORD_SHA256,
        "model": model.state_dict(),
    }
    if stage == 2:
        saved["derivation_sha256"] = options["derivation_sha256"]
    path = tmp_path / "weights.pt"

    def fixture():
        torch.save(saved, path)
        evidence["runs"]["D0"]["checkpoint_sha256"] = file_hash(path)
        return inputs.VerifiedArm(_report(evidence), path, {})

    load = torch.load

    def restricted(stream, *, map_location, weights_only):
        assert map_location == "cpu" and weights_only is True
        return load(stream, map_location=map_location, weights_only=weights_only)

    monkeypatch.setattr(torch, "load", restricted)
    entry = fixture()
    before = torch.get_rng_state()
    loaded = inputs.load_model(stage, entry, "cpu")
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(loaded.key.weight, model.key.weight)
    gain.check(loaded, options)
    assert getattr(loaded, "derivation_sha256", None) == options.get("derivation_sha256")
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        inputs.load_model(stage, entry, "cpu")
    with monkeypatch.context() as patch:
        patch.setitem(saved, "derivation_sha256", "other")
        with pytest.raises(ValueError, match="single-write|derivation"):
            inputs.load_model(stage, fixture(), "cpu")
    saved["model"]["blocks.0.read_gain"].fill_(1)
    with pytest.raises(ValueError, match="gain mismatch"):
        inputs.load_model(stage, fixture(), "cpu")
