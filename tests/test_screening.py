"""Integration boundaries between training, evaluation and the G2a driver."""

import json
import sys

import pytest

from eval import decision
from slrn import screening, train


@pytest.mark.parametrize("task,variant,perm", [("A-K", "M0", "P1"), ("A-T", "D1-L", "P2")])
def test_one_update_report_and_resume(tmp_path, monkeypatch, task, variant, perm):
    def launch():
        return train.run(
            tmp_path, task, variant, perm, updates=1, device="cpu", count=2, batch_size=8
        )

    path = launch()
    report = json.loads(path.read_text())
    assert report["run_id"].endswith("_s11_v011")
    assert report["load_policy"] == "full_load"
    assert report["precision_status"] == "not_reached"
    assert report["cache_bytes_per_sequence"] == 68096
    assert report["state_bytes_per_block"] == [1024, 1024]
    assert report["train_positions"] == 4096
    assert report["positions_per_s"] > 0 and report["final_loss"] > 0
    assert report["evaluation"]["leakage_ok"]
    for field in (
        "git_commit",
        "dirty",
        "train_wall_s",
        "evaluation_wall_s",
        "capacity_curve",
        "load_at_query_counts",
    ):
        assert field in report
    for field in ("config_hash", "dataset_manifest", "train_data_hash", "paired_sha256"):
        assert len(report[field]) == 64
    paired = path.parent / report["evaluation"]["paired_file"]
    assert train.file_hash(paired) == report["paired_sha256"]
    monkeypatch.setattr(train, "train", lambda *a, **k: pytest.fail("unnecessary retraining"))
    assert launch() == path
    weights = path.parent.parent / "checkpoint-0001.pt"
    weights.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        launch()


@pytest.mark.parametrize("passed,selected", [(977, 977), (2442, 2442), (None, None)])
def test_auto_uses_only_control_validation(tmp_path, monkeypatch, passed, selected):
    calls = []

    def launch(root, task, variant, perm, *, updates, validation_only, **kwargs):
        calls.append((variant, updates, validation_only))
        path = root / f"{variant}-{perm}-{updates}-{validation_only}.json"
        cells = [
            {
                "name": "validation",
                "split": split,
                "n": 16,
                "accuracy": 1.0 if updates == passed or split == "near" else 0.1,
            }
            for split in ("near", "far")
        ]
        path.write_text(
            json.dumps(
                {
                    "task": task,
                    "run_id": path.stem,
                    "variant": variant,
                    "permutation": perm,
                    "seed": 11,
                    "eval_count": 1000,
                    "precision": "fp32",
                    "status": "complete",
                    "optimizer_updates": updates,
                    "evaluation_phase": "validation" if validation_only else "screening",
                    "evaluation": {"cells": cells, "manifests": {}, "replay_sequences": 0},
                    "train_wall_s": 1,
                    "positions_per_s": 1,
                    "final_loss": 1,
                    "evaluation_wall_s": 1,
                    "validation_query_nll": 1,
                }
            )
        )
        return path

    monkeypatch.setattr(screening, "run", launch)
    paths = screening.matrix(tmp_path, ["A-K"], "auto", "cpu", 32)
    assert calls[:2] == [("T0", 977, True), ("T1", 977, True)]
    if passed != 977:
        assert calls[2:4] == [("T0", 2442, True), ("T1", 2442, True)]
    assert [u for _, u, val in calls if not val] == ([selected] * 7 if selected else [])
    if not passed:
        assert decision.decide(paths)["tasks"]["A-K"]["decision"] == "stop"
    monkeypatch.setattr(sys, "argv", ["decision", "--summary", str(tmp_path / "A-K-auto.csv")])
    monkeypatch.setattr(
        decision,
        "decide",
        lambda rows: {"same": rows == paths} if rows == paths else pytest.fail("wrong paths"),
    )
    decision.main()


@pytest.mark.parametrize("task,base,extra", [("A-K", 46000, 3000), ("A-T", 47000, 4000)])
def test_screening_workload(task, base, extra):
    for i, variant in enumerate(("T0", "T1", "M0")):
        groups, replay = screening.workload(task, variant)
        assert sum(groups.values()) == base and replay == i * extra
