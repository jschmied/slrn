"""Fixture-only tests for ordered receipts, failure records and CLI output."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from types import SimpleNamespace

import pytest

from data.manifests import fingerprint
from eval import d0_cases as cases
from eval import d0_diagnostic as diagnostic
from eval.d0_diagnostic import _fixture
from slrn import gain
from slrn.model import ToyModel
from slrn.train import file_hash


def _saved(case):
    s = case.sample
    return {
        "query_metadata": [
            dict(
                asdict(q),
                target=int(s.targets[q.position]),
                lag=q.lag,
                prediction=3,
                nll=2.0,
                target_only_nll=1.0,
            )
            for q in s.queries
        ]
    }


def test_order_and_queries():
    batch = [_fixture(i) for i in [0, 1]]
    saved = {c.case_id: _saved(c) for c in batch}
    digest = sha256(b"".join(map(fingerprint, batch))).hexdigest()
    assert cases._select(batch, 2, digest, evaluation=True) == batch
    with pytest.raises(ValueError, match="SHA-256"):
        cases._select(batch[::-1], 2, digest, evaluation=True)
    with pytest.raises(ValueError, match="overlap"):
        cases._inventory(batch, [replace(batch[0], case_id="alias")])
    cases.match_cases(batch, saved)
    with pytest.raises(ValueError, match="case 0"):
        cases.match_cases(batch[::-1], saved)
    saved["fixture-1"]["query_metadata"][-1]["target"] += 1
    with pytest.raises(ValueError, match="fixture-1 query 7 target"):
        cases.match_cases(batch, saved)


def test_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(cases, "RESULTS", tmp_path)
    table = tmp_path / "first-query.csv"
    header = "arm,sequences,intact_nll,target_only_nll\n"
    table.write_text(header + "D0,1,2,1\n")
    row = {"case_id": "id", "prediction": 3, "intact": 2.0, "target_only": 1.00001}
    saved = {"id": _saved(_fixture(0))}
    stats = cases.check_scores("D0", [row], saved)
    assert stats["target_only"]["max_abs_error"] == pytest.approx(1e-5)
    for k, v in [
        ("prediction", 4),
        ("intact", 2.01),
        ("target_only", 1.00005),
        ("intact", float("nan")),
    ]:
        with pytest.raises(ValueError, match=f"id {k}"):
            cases.check_scores("D0", [{**row, k: v}], saved)
    table.write_text(header + "D0,1,2,1.1\n")
    with pytest.raises(ValueError, match="mean target_only"):
        cases.check_scores("D0", [row], saved)


def test_undefined_trace():
    rows = [
        {"lag": lag, "trace": {"b1_cosine": x}} for lag, x in [(128, None), (159, 0.5), (255, -1)]
    ]
    stats = diagnostic._traces(rows)
    assert stats["overall"]["means"]["b1_cosine"] == -0.25
    assert stats["128-159"]["undefined"]["b1_cosine"] == 1
    assert stats["160-191"]["histories"] == 0
    assert stats["224-255"]["means"]["b1_cosine"] == -1


def test_inputs_stop_before_device(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostic, "revision", lambda: ("hash", False))
    with pytest.raises(FileNotFoundError):
        diagnostic.run(tmp_path / "missing", tmp_path / "out")
    status = json.loads((tmp_path / "out/status.json").read_text())
    assert status["status"] == "stopped" and status["stage"] == "evidence"
    assert "gain-summary.json" in status["reason"]
    with pytest.raises(FileExistsError):
        diagnostic.run(tmp_path / "missing", tmp_path / "out")
    with pytest.raises(ValueError, match="outside"):
        diagnostic.run(tmp_path, tmp_path / "other")


def test_runner(tmp_path, monkeypatch):
    # Exercise the live orchestration with tiny CPU arms and synthetic receipts.
    evaluation, fit = [_fixture(0), _fixture(1)], [_fixture(2), _fixture(3)]

    def model(arm, *args):
        m = ToyModel(arm).eval()
        gain.install(m, gain.settings(arm, init_seed=21, data_seed=22))
        return m

    saved = {c.case_id: _saved(c) for c in evaluation}
    source = SimpleNamespace(report={"eval_batch_size": 2}, cases=saved)
    monkeypatch.setattr(diagnostic, "revision", lambda: ("hash", False))
    monkeypatch.setattr(
        diagnostic, "verify_inputs", lambda p: dict.fromkeys(diagnostic.ARMS, source)
    )
    monkeypatch.setattr(
        diagnostic, "regenerate", lambda a: (evaluation, fit, cases._inventory(evaluation, fit))
    )
    monkeypatch.setattr(diagnostic, "prepare", lambda *a: None)
    monkeypatch.setattr(diagnostic.torch.cuda, "get_device_name", lambda: "fixture")
    monkeypatch.setattr(diagnostic.torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(diagnostic, "load_model", model)
    monkeypatch.setattr("eval.d0_replay.score_errors", lambda *a: None)
    monkeypatch.setattr(diagnostic, "check_scores", lambda *a: {"fixture": True})
    stats = diagnostic.d0_statistics
    monkeypatch.setattr(stats, "analyze", lambda rows: stats._analyze(rows, 100))
    out = tmp_path / "out"
    result = diagnostic.run(tmp_path / "runs", out)
    assert result["status"] == "complete"
    assert result["sha256"] == {
        p.name: file_hash(p) for p in out.iterdir() if p.name != "status.json"
    }
    lines = [json.loads(line) for line in (out / "paired.jsonl").read_text().splitlines()]
    assert [r["case_id"] for r in lines] == list(saved)
    assert len(lines[0]["effects"]) == 17
    assert json.loads((out / "M0-d.json").read_text())["probe"]["fit_rows"] == 2
    assert json.loads((out / "statistics.json").read_text())["histories"] == 2
