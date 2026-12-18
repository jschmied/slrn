"""Exercise both stages and the freeze boundary without access to any real runs."""

import json
import sys
from types import SimpleNamespace

import pytest

from data import manifests
from eval import d0_followup as runner
from eval.d0_followup_report import TESTS, transfer
from slrn.train import file_hash, write_json

COMMIT = "e" * 40


def test_check():
    assert runner.check()["status"] == "fixture_pass"


@pytest.mark.parametrize(
    "args",
    [
        ["--check", "--runs", "x"],
        ["--stage", "2", "--runs", "x", "--out", "y", "--stage1-report", "z"],
        ["--stage", "2", "--runs", "x", "--out", "y", "--stage1-sha256", COMMIT],
        ["--stage", "1", "--runs", "x", "--out", "y", "--stage1-sha256", COMMIT],
    ],
)
def test_cli(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["followup", *args])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2


def test_stops_before_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "revision", lambda: (COMMIT, False))
    monkeypatch.setattr(runner, "verify_receipts", lambda *a: pytest.fail("opened inputs"))
    out, runs = tmp_path / "out", tmp_path / "runs"
    with pytest.raises(ValueError, match="requires"):
        runner.run(2, runs, out, tmp_path / "missing")
    with pytest.raises(ValueError, match="outside"):
        runner.run(1, runs, runs / "out")
    assert not out.exists()
    monkeypatch.setattr(runner, "revision", lambda: (COMMIT, True))
    with pytest.raises(ValueError, match="clean"):
        runner.run(1, runs, out)


def _arm(intact, target):
    return {
        "intact": intact,
        "target_only": target,
        "intact_correct": 0,
        "target_only_correct": 1,
        "intact_norms": [5.0, 4.0],
        "target_only_norms": [4.0, 3.0],
    }


@pytest.fixture
def screen(tmp_path, monkeypatch):
    # Constant synthetic losses reproduce the two pinned means and the B control.
    # B passes g, but consumes that benefit in c. Only A transfers.
    state = SimpleNamespace(
        first=tmp_path / "first", runs=tmp_path / "runs", opened=[], improve=True, broken=False
    )
    state.path = state.first / "report.json"

    def inputs(stage, runs):
        state.opened.append(stage)
        receipt = runner.verify_receipts(stage)
        ref = receipt["first_query"]
        state.i, state.t = float(ref["intact_nll"]), float(ref["target_only_nll"])
        seed = receipt["options"]["data_seed"]
        state.cases = [
            SimpleNamespace(case_id=manifests._id(seed, "screening", "A1", 16, "far", i))
            for i in range(1000)
        ]
        first = {"prediction": 0, "nll": state.i, "target_only_nll": state.t}
        saved = {c.case_id: {"query_metadata": [first]} for c in state.cases}
        return SimpleNamespace(cases=saved, report={"eval_batch_size": 32})

    def batch(model, cases, tests, saved):
        delta = 0.2 if state.improve else 0
        arms = {
            "A": _arm(state.i - delta, state.t - delta),
            "B": _arm(state.i, 1.2023968942388892),
            "C": _arm(state.i, state.t),
        }
        if state.broken:
            raise ValueError("planted mask failure")
        return [
            {
                "case_id": c.case_id,
                "lag": 128,
                "prediction": 0,
                "native": _arm(state.i, state.t),
                **{t: arms[t] for t in tests},
            }
            for c in cases
        ]

    monkeypatch.setattr(runner, "revision", lambda: (COMMIT, False))
    monkeypatch.setattr(runner, "verify_inputs", inputs)
    monkeypatch.setattr(runner, "regenerate", lambda audit: state.cases)
    monkeypatch.setattr(runner, "match_cases", lambda *a: None)
    monkeypatch.setattr(
        runner,
        "_device",
        lambda *a: {
            "deterministic": True,
            "cudnn_tf32": False,
            "matmul_tf32": False,
            "autocast": False,
            "dtype": "float32",
        },
    )
    monkeypatch.setattr(runner, "_measurements", lambda *a: {})
    monkeypatch.setattr(runner, "load_model", lambda *a: None)
    monkeypatch.setattr(runner, "replay_batch", batch)
    monkeypatch.setattr(runner.stats, "analyze", lambda r, t: runner.stats._analyze(r, t, 100))
    return state


def test_only_passes_transfer(screen, tmp_path):
    s = screen
    first = runner.run(1, s.runs, s.first)
    assert first["survivors"] == ["A"]
    frozen = first["report_sha256"]
    assert frozen == file_hash(s.path)
    with pytest.raises(ValueError, match="SHA-256"):
        runner.run(2, s.runs, tmp_path / "second", s.path, "0" * 64)
    with pytest.raises(ValueError, match="inventory"):
        transfer(s.path, frozen, "0" * 40)
    assert s.opened == [1]
    out = tmp_path / "second"
    runner.run(2, s.runs, out, s.path, frozen)
    assert s.opened == [1, 2]
    report = json.loads((out / "report.json").read_text())
    assert report["tests"] == ["A"] and set(report["skipped"]) == {"B", "C"}
    assert report["stage1_sha256"] == frozen and file_hash(s.path) == frozen
    assert report["statistics"]["bootstrap"]["family_size"] == 18
    lines = (out / "paired.jsonl").read_text().splitlines()
    assert len(lines) == 1000
    row = json.loads(lines[-1])
    assert "B" not in row and "C" not in row
    assert row["benefits"]["A"]["i"] == pytest.approx(0.2)
    assert row["penalty"]["A"] == pytest.approx(s.i - s.t)


def test_none_pass(screen, tmp_path):
    screen.improve = False
    result = runner.run(1, screen.runs, screen.first)
    with pytest.raises(ValueError, match="no stage 1 survivors"):
        runner.run(2, screen.runs, tmp_path / "second", screen.path, result["report_sha256"])
    assert screen.opened == [1]


@pytest.mark.parametrize(
    "defect", ["status", "stage", "survivors", "checks", "paired", "order", "B"]
)
def test_corrupt_first_screen(screen, defect):
    s = screen
    runner.run(1, s.runs, s.first)
    report = json.loads(s.path.read_text())
    marker = s.first / "status.json"
    status = json.loads(marker.read_text())
    paired = s.first / "paired.jsonl"
    if defect == "status":
        status["status"] = "stopped"
    elif defect == "stage":
        report["stage"] = 2
    elif defect == "survivors":
        report["statistics"]["survivors"] = list(TESTS)
    elif defect == "checks":
        report["checks"]["passed"] = False
    elif defect == "paired":
        paired.write_bytes(paired.read_bytes()[:-1])
    else:
        rows = [json.loads(line) for line in paired.read_text().splitlines()]
        if defect == "order":
            rows.reverse()
        else:
            rows[0]["B"]["target_only"] += 1
            rows[0].update(runner.effects(rows[0], TESTS))
        paired.write_text("".join(json.dumps(r) + "\n" for r in rows))
        report["paired_sha256"] = file_hash(paired)
    write_json(s.path, report)
    status["report_sha256"] = file_hash(s.path)
    write_json(marker, status)
    with pytest.raises(
        ValueError, match={"order": "case 0", "B": "B mean target_only"}.get(defect)
    ):
        transfer(s.path, status["report_sha256"], COMMIT)


def test_interrupted_batch(screen):
    s = screen
    s.broken = True
    with pytest.raises(ValueError, match="planted"):
        runner.run(1, s.runs, s.first)
    marker = json.loads((s.first / "status.json").read_text())
    assert marker["status"] == "stopped" and marker["step"] == "replay"
    assert marker["cases"] == [c.case_id for c in s.cases[:32]]
    assert "mask" in marker["reason"] and not s.path.exists()
    with pytest.raises(FileExistsError):
        runner.run(1, s.runs, s.first)
