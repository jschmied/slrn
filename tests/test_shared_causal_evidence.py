"""Small CPU replicas of the shared allocation, with no training or private files."""

import json
from dataclasses import asdict
from hashlib import sha256

import pytest
import torch

from data.manifests import Case, fingerprint
from data.synthetic import _events
from eval import shared_causal_evidence as evidence
from eval import shared_signal
from eval import shared_signal_decision as gate
from slrn import at_shift, cg_k_train
from slrn import shared_run as job
from slrn.budget import lr_for_update
from slrn.cg_k_run import checksum, inventory
from slrn.checkpoint import ResumeState
from slrn.shared_model import SharedModel
from slrn.train import digest, write_json
from slrn.training import checkpoint_paths


def _case(split, n, t):
    writes = {i: (10 + i, 20 + i % 2) for i in range(n)}
    sample = _events(132, writes, {t: 0}, split)
    return Case(f"{split}/{n}", sample, source="A-K", phase="validation")


def _arm(folder, name, attempt, audit, cases):
    folder.mkdir()
    torch.manual_seed(61)
    model = SharedModel(name)
    state = ResumeState("A-K", 62, 245)
    hashes = audit["train_sha256"]
    identity = {
        "name": name,
        "variant": model.variant,
        "seed": 61,
        "data_seed": 62,
        "task": "A-K",
        "permutation": "P1",
        "device": "cuda:0",
        "initial_state_sha256": cg_k_train._state_hash(model),
        "parameters_trainable": sum(p.numel() for p in model.parameters()),
        "training_hashes": hashes,
        "ordered_train_ids_sha256": "train",
        "binding": {
            "namespace": job.NAMESPACE,
            "commit": evidence.SOURCE,
            "audit_sha256": job.AUDIT,
            "attempt_sha256": digest(attempt),
            "controls_sha256": attempt["prior_sha256"],
            "train_sha256": hashes,
            "ordered_ids_sha256": audit["ordered_ids_sha256"],
        },
    }
    weights, meta = checkpoint_paths(folder, 245)
    started = meta.with_suffix(".started")
    write_json(started, dict(identity, start=0, target=245, reserved_positions=state.positions))
    with torch.no_grad():
        model.head[-1].weight.add_(0.01)
    torch.save(
        {
            "version": "v0.11",
            "state": asdict(state),
            "cursor": state.cursor,
            "positions": state.positions,
            "identity": ("A-K", model.variant, "P1"),
            "model": model.state_dict(),
            "optimizer": {"param_groups": [{"lr": lr_for_update(246)}]},
            "scheduler": {"last_epoch": 245},
        },
        weights,
    )
    fit = {
        "updates": 245,
        "positions": state.positions,
        "checkpoint_sha256": checksum(weights),
        "state_sha256": cg_k_train._state_hash(model),
        "train_data_hash": hashes["245"],
        "initial_state_sha256": identity["initial_state_sha256"],
        "state_bytes_per_block": [1536, 0] if name == "S32" else [1024, 1024],
        "kv_and_position_bytes_per_block": [33024, 33024],
    }
    record = dict(
        identity,
        **fit,
        cursor=state.cursor,
        started_sha256=checksum(started),
        stream_sha256=hashes["1220"],
    )
    write_json(meta, record)
    meta.with_suffix(".sha256").write_text(checksum(meta))
    return fit, shared_signal.measure(model, cases, folder, lambda: None)


def _controls(folder):
    path = folder / "controls"
    path.mkdir()
    validation = {
        name: {"split": split, "n": 16, "accuracy": 1.0, "passed": True}
        for name, split in zip(job.CONTROLS, ("far", "near"), strict=True)
    }
    write_json(path / "validation.json", validation)
    reports = {}
    for name in job.CONTROLS:
        (path / name).mkdir()
        write_json(path / name / "report.json", {})
        reports[name] = checksum(path / name / "report.json")
    result = {
        "validation": validation,
        "validation_sha256": checksum(path / "validation.json"),
        "report_sha256": reports,
        "controls": {"issues": []},
        "passed": True,
    }
    write_json(path / "decision.json", result)
    return result


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence.cg_k_signal, "_COUNT", 1)
    monkeypatch.setattr(gate, "COUNT", 1)
    monkeypatch.setattr(evidence, "COUNT", 1)
    cases = [_case(split, n, t) for split, t in (("near", 16), ("far", 128)) for n in (1, 4, 16)]
    # Include an unselected tail so the full stream commitment is exercised.
    stream = [*cases, _case("far", 2, 128)]

    def replay(phase, check):
        assert phase == "validation"
        yield from stream

    monkeypatch.setattr(evidence.data, "cases", replay)
    audit = {
        "train_sha256": {k: k for k in ("245", "971", "1220")},
        "manifests": {
            "validation": {"sha256": sha256(b"".join(map(fingerprint, stream))).hexdigest()}
        },
        "ordered_ids_sha256": {
            "train": "train",
            "validation": sha256("".join(c.case_id for c in stream).encode()).hexdigest(),
        },
    }
    monkeypatch.setattr(job, "AUDIT", digest(audit))
    env = at_shift.environment()
    archive = {
        "reports": job._REPORTS,
        "environment": env,
        "train_sha256": audit["train_sha256"],
        "ordered_train_ids_sha256": "train",
    }
    prior = None
    for stage in ("preflight", "controls", "signal"):
        folder = tmp_path / stage
        folder.mkdir()
        attempt = {
            "stage": stage,
            "prior_sha256": prior,
            "reserved_positions": job.LIMITS[stage][2],
        }
        write_json(folder / "attempt.json", attempt)
        report = {
            "attempt": attempt,
            "commit": evidence.SOURCE,
            "archive": archive,
            "environment": env,
            "passed": stage != "signal",
            "namespace": job.NAMESPACE,
            "audit_sha256": job.AUDIT,
            "reserved_total": job.reserved(stage),
        }
        if stage == "preflight":
            write_json(folder / "audit.json", audit)
            report["probe"] = {
                "passed": True,
                "init_seed": 61,
                "data_seed": 62,
                "reserved_positions": 81920,
                "max_total_positions": job.reserved("final"),
                "arms": {
                    name: {
                        "variant": f"{job.NAMESPACE}/{name}",
                        "fixture_positions": 4096,
                        "training": {"exact_resume": True},
                    }
                    for name in job.MEMORY + job.CONTROLS
                },
            }
        elif stage == "controls":
            report["controls"] = dict(_controls(folder), archive=archive)
        else:
            report.update(fits={}, signals={})
            for name in job.MEMORY:
                report["fits"][name], report["signals"][name] = _arm(
                    folder / name, name, attempt, audit, cases
                )
            report["decision"] = gate.decide(report["signals"])
        report["files"] = inventory(folder)
        write_json(folder / "candidate.json", report)
        write_json(folder / "report.json", dict(report, elapsed_s=1))
        prior = checksum(folder / "report.json")
    monkeypatch.setattr(evidence, "REPORT", prior)
    return tmp_path


def test_stopped_chain_and_cpu_restore(study, monkeypatch):
    report, audit = evidence.evidence(study)
    models, groups, refs = evidence.inputs(study, report, audit)
    assert tuple(models) == tuple(refs) == ("S32", "M0")
    assert tuple(groups) == ("far/1", "far/4", "far/16")
    for name, model in models.items():
        fit = report["fits"][name]
        assert cg_k_train._state_hash(model) == fit["state_sha256"] != fit["initial_state_sha256"]
        assert not model.training and all(p.device.type == "cpu" for p in model.parameters())
        assert tuple(refs[name]) == tuple(groups)
        lines = (study / "signal" / name / "signal.jsonl").read_bytes().splitlines()
        for cell, line in zip(groups, lines[3:], strict=True):
            assert refs[name][cell] == [json.loads(line)]
            assert refs[name][cell][0]["case_id"] == groups[cell][0].case_id
    assert evidence.evidence(study) == (report, audit)
    with monkeypatch.context() as patch:
        patch.setattr(at_shift, "environment", lambda: {"platform": "changed"})
        with pytest.raises(ValueError, match="host"):
            evidence.evidence(study)
    with monkeypatch.context() as patch:
        patch.setattr(evidence, "SOURCE", "different")
        with pytest.raises(ValueError, match="source"):
            evidence.evidence(study)
    (study / "controls/controls/validation.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="stage evidence"):
        evidence.evidence(study)


def test_tampering_after_verification(study):
    report, audit = evidence.evidence(study)
    path = study / "signal/M0/signal.jsonl"
    raw = path.read_bytes()
    receipt = report["signals"]["M0"]
    lines = raw.splitlines(keepends=True)
    for changed, reason in (
        (raw + b"\n", "count"),
        (b"".join(lines[1:]), "count"),
        (lines[1] + lines[0] + b"".join(lines[2:]), "history"),
    ):
        path.write_bytes(changed)
        receipt["rows_sha256"] = sha256(changed).hexdigest()
        with pytest.raises(ValueError, match=reason):
            evidence.inputs(study, report, audit)
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="rows changed"):
        evidence.inputs(study, report, audit)
    receipt["rows_sha256"] = sha256(raw).hexdigest()
    receipt["cells"]["near/1"]["full_hits"] += 1
    with pytest.raises(ValueError, match="near/1 signal summary"):
        evidence.inputs(study, report, audit)
    receipt["cells"]["near/1"]["full_hits"] -= 1
    (study / "signal/S32/checkpoint-0245.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint checksum"):
        evidence.inputs(study, report, audit)
    with pytest.raises(ValueError, match="stage evidence"):
        evidence.evidence(study)


def test_report_pin_and_final(study):
    (study / "final").symlink_to(study / "missing")
    with pytest.raises(ValueError, match="stopped"):
        evidence.evidence(study)
    (study / "final").unlink()
    (study / "signal/report.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="signal report"):
        evidence.evidence(study)


def test_far_binding():
    for t in (2, 127):
        with pytest.raises(ValueError, match="history"):
            evidence._history(_case("far", 4, t))
    case = _case("far", 4, 128)
    case.sample.lag[128] = 128
    with pytest.raises(ValueError, match="history"):
        evidence._history(case)
    case.sample.lag.zero_()
    case.sample.key[1] = case.sample.key[0]
    with pytest.raises(ValueError, match="history"):
        evidence._history(case)


def test_checkpoint_binding_and_tensor_hash(study):
    report, audit = evidence.evidence(study)
    _, meta = checkpoint_paths(study / "signal/S32", 245)
    record = json.loads(meta.read_bytes())
    original = record["binding"]["attempt_sha256"]
    record["binding"]["attempt_sha256"] = "other"
    write_json(meta, record)
    meta.with_suffix(".sha256").write_text(checksum(meta))
    with pytest.raises(ValueError, match="binding"):
        evidence.inputs(study, report, audit)

    record["binding"]["attempt_sha256"] = original
    record["state_sha256"] = report["fits"]["S32"]["state_sha256"] = "0" * 64
    write_json(meta, record)
    meta.with_suffix(".sha256").write_text(checksum(meta))
    with pytest.raises(ValueError, match="restored tensor hash"):
        evidence.inputs(study, report, audit)


def test_validation_tail_and_candidate(study, monkeypatch):
    report, audit = evidence.evidence(study)
    stream = list(evidence.data.cases("validation", lambda: None))
    monkeypatch.setattr(evidence.data, "cases", lambda phase, check: iter(stream[:-1]))
    with pytest.raises(ValueError, match="validation audit"):
        evidence.inputs(study, report, audit)
    (study / "preflight/candidate.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="candidate"):
        evidence.evidence(study)


def test_command_and_verified_private_rows(study, monkeypatch):
    from eval import shared_causal as runner

    output = study.parent / (study.name + "-causal")
    monkeypatch.setattr(at_shift, "source", lambda: "clean")
    monkeypatch.setattr(runner.decision, "COUNT", 1)
    runner.main(["--root", str(study), "--output", str(output)])
    result = json.loads((output / "report.json").read_bytes())
    assert result["study_closed"] and result["training_positions"] == 0
    assert result["decision"] == "reference_inconclusive"
    rows = {}
    for name in ("M0", "S32"):
        receipt = result["arms"][name]["receipt"]
        path = output / receipt["file"]
        assert checksum(path) == receipt["sha256"]
        rows[name] = [json.loads(line) for line in path.read_bytes().splitlines()]
        assert len(rows[name]) == receipt["rows"] == 3
    assert runner.decision.decide(rows)["cells"] == result["cells"]


def test_source_changed_at_exit(study, monkeypatch):
    from eval import shared_causal as runner

    output = study.parent / (study.name + "-changed")
    heads = iter(["initial", "changed"])
    monkeypatch.setattr(at_shift, "source", lambda: next(heads))
    monkeypatch.setattr(runner.decision, "COUNT", 1)
    with pytest.raises(ValueError, match="source changed"):
        runner.run(study, output)
    assert (output / "stopped.json").is_file()
    assert not (output / "report.json").exists()
