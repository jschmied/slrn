"""No stream, archived weight or device access in orchestrator tests."""

import json
from types import SimpleNamespace

import pytest
import torch

from data import at_shift
from eval import at_shift_screen
from slrn import at_shift as runner
from slrn import at_shift_training


def test_allocation_and_timeout(monkeypatch):
    assert runner.allowance(800) == runner.allowance(360) == 350
    assert runner.allowance(180) == 170
    for bad in (10, 1, 0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            runner.allowance(bad)
    monkeypatch.setattr(runner.time, "monotonic", lambda: 20)
    check = runner.Budget(40)
    check(19)
    for remaining in (20, 21, -1, float("nan")):
        with pytest.raises(TimeoutError):
            check(remaining)
    rates = {"T0": 265095, "T1": 261635}
    seconds = {"T0": 14.47, "T1": 14.51}
    assert runner.forecast(977, 0, rates, seconds, {"T0": 44000, "T1": 55000}) == pytest.approx(
        150, abs=1
    )


def test_one_shot_watchdog(monkeypatch, tmp_path):
    class Hung:
        exitcode = None

        def start(self):
            self.live = True

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return self.live

        def kill(self):
            self.live = False
            self.exitcode = -9

    hung = Hung()
    ctx = SimpleNamespace(Process=lambda **kwargs: hung)
    monkeypatch.setattr(runner.multiprocessing, "get_context", lambda _: ctx)
    args = SimpleNamespace(
        root=tmp_path / "run",
        dispatcher_id="test",
        cpu_root=tmp_path,
        remaining_seconds=60,
        cpu_sha256="0" * 64,
    )
    with pytest.raises(TimeoutError):
        runner.dispatch(args, runner.time.monotonic())
    assert not hung.live and (args.root / "interrupted.json").exists()
    assert not (args.root / "report.json").exists()
    with pytest.raises(FileExistsError):
        runner.dispatch(args, runner.time.monotonic())


def test_receipt_binding(tmp_path, monkeypatch):
    detail = tmp_path / "at-shift-replay.jsonl"
    detail.write_text("test rows")
    checks = {}
    for name in runner.CHECKS:
        path = tmp_path / f"{name}.json"
        data = {"digests": {"train": "test"}}
        if name == "replay":
            data = {
                "details": dict(file=detail.name, histories=1976, sha256=runner.file_hash(detail))
            }
        runner.write_json(path, data)
        checks[name] = runner.file_hash(path)
    cpu = tmp_path / "cpu.json"
    runner.write_json(
        cpu,
        dict(source="rev", passed=True, config=runner.CONFIG, schema=runner.SCHEMA, reports=checks),
    )
    assert runner.SCHEMA == runner.CONFIG["namespace"] == "at-shift-v2"
    assert runner.CONFIG["seed"] == 12
    current = json.loads(cpu.read_text())
    for change in ({"schema": "at-shift-v1"}, {"config": dict(runner.CONFIG, seed=11)}):
        runner.write_json(cpu, current | change)
        with pytest.raises(ValueError, match="identity"):
            runner.preflight(tmp_path, runner.file_hash(cpu), "rev")
    runner.write_json(cpu, current)
    sha = runner.file_hash(cpu)
    monkeypatch.setattr(at_shift, "validate_pinned_manifest", lambda record: record)
    assert runner.preflight(tmp_path, sha, "rev") == {"train": "test"}
    with pytest.raises(ValueError, match="identity"):
        runner.preflight(tmp_path, sha, "different")
    with pytest.raises(ValueError, match="digest"):
        runner.preflight(tmp_path, "wrong", "rev")
    detail.write_text("tamper")
    with pytest.raises(ValueError, match="replay evidence"):
        runner.preflight(tmp_path, sha, "rev")
    (tmp_path / "streams.json").write_text("{}")
    with pytest.raises(ValueError, match="streams digest"):
        runner.preflight(tmp_path, sha, "rev")


@pytest.mark.parametrize("marks,lock", [([900], 977), ([899, 900], 2442), ([899, 899], None)])
def test_shared_escalation(tmp_path, monkeypatch, marks, lock):
    calls = []

    def train(model, directory, updates, *_):
        calls.append((directory.name, updates))
        return {"positions_per_s": 270000}

    def validation(models, expected, path, check):
        path.write_text("validation")
        return {"T0": {"seen/4": {"correct": 900}}, "T1": {"near/4": {"correct": marks.pop(0)}}}, {
            "T0": 14,
            "T1": 14,
        }

    def screen(*args, **kwargs):
        assert lock and json.loads((tmp_path / "lock.json").read_text())["locked_updates"] == lock
        return {"passed": True}

    monkeypatch.setattr(runner, "source", lambda: "rev")
    monkeypatch.setattr(runner, "preflight", lambda *a: {"validation": "test"})
    monkeypatch.setattr(runner, "prepare", lambda *a: None)
    monkeypatch.setattr(runner, "parity", lambda n: (torch.nn.Identity(), 0.0))
    monkeypatch.setattr(runner, "validate", validation)
    monkeypatch.setattr(at_shift_training, "train_to", train)
    monkeypatch.setattr(at_shift_screen, "screen", screen)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 1))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 123)
    runner.run_screen(tmp_path, tmp_path, "sha", "ticket", runner.time.monotonic() + 360)
    result = json.loads((tmp_path / "candidate.json").read_text())
    assert result["locked_updates"] == lock
    assert result["passed"] == (lock is not None)
    assert calls == [
        (name, step) for step in ([977] if lock == 977 else [977, 2442]) for name in runner.CONTROLS
    ]
    assert not marks


@pytest.mark.parametrize("flags", [[], ["--protocol", "at-shift-v1"]])
def test_archived_commands_cannot_launch_v2(flags, monkeypatch):
    monkeypatch.setattr(runner, "cpu", lambda *args: pytest.fail("opened CPU stage"))
    with pytest.raises(SystemExit):
        runner.main([*flags, "cpu", "--root", "unused", "--original", "unused"])


def test_refuse_stream_override():
    with pytest.raises(SystemExit):
        runner.main(
            [
                "--protocol",
                "at-shift-v2",
                "cpu",
                "--root",
                "unused",
                "--original",
                "unused",
                "--split",
                "forbidden",
            ]
        )


def test_cpu_receipt_only_after_four_successes(tmp_path, monkeypatch):
    from eval import at_shift_geometry, at_shift_replay

    calls = []

    def replay(original, *, output_dir):
        calls.append("replay")
        assert original == tmp_path
        path = output_dir / "at-shift-replay.jsonl"
        path.write_text("fixture")
        return {"details": {"file": path.name, "histories": 1976, "sha256": runner.file_hash(path)}}

    def check(name):
        calls.append(name)
        return {"passed": True}

    monkeypatch.setattr(runner, "source", lambda: "rev")
    monkeypatch.setattr(runner, "prepare", lambda *a: None)
    monkeypatch.setattr(at_shift_replay, "replay", replay)
    monkeypatch.setattr(at_shift_geometry, "geometry", lambda: check("geometry"))
    monkeypatch.setattr(at_shift_geometry, "isolation", lambda: check("isolation"))
    monkeypatch.setattr(at_shift, "audit_streams", lambda: {"digests": check("streams")})
    monkeypatch.setattr(at_shift, "validate_pinned_manifest", lambda r: r)
    root = tmp_path / "pass"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert (
        runner.main(
            ["--protocol", "at-shift-v2", "cpu", "--root", str(root), "--original", str(tmp_path)]
        )
        == 0
    )
    assert calls == list(runner.CHECKS)
    result = runner.preflight(root, runner.file_hash(root / "cpu.json"), "rev")
    assert result == {"passed": True}

    monkeypatch.setattr(at_shift_geometry, "isolation", lambda: {"passed": False})
    calls.clear()
    with pytest.raises(ValueError, match="isolation"):
        runner.cpu(tmp_path / "fail", tmp_path)
    assert calls == ["replay", "geometry"]
    assert not (tmp_path / "fail/cpu.json").exists()


def test_matched_seed_before_each_model_construction(monkeypatch):
    calls = []

    class BeforeDevice(Exception):
        pass

    def init(name):
        calls.append(name)
        raise BeforeDevice

    monkeypatch.setattr(runner, "prepare", lambda seed, device: calls.append((seed, device)))
    monkeypatch.setattr(runner, "ShiftModel", init)
    for name in ("T0", "T1"):
        with pytest.raises(BeforeDevice):
            runner.parity(name)
    assert calls == [(12, "cuda"), "T0", (12, "cuda"), "T1"]
