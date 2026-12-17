"""Standalone CPU fixtures for the one-seed G2a decision. No training or GPU."""

import json
import sys
from collections import Counter
from hashlib import sha256

import pytest

from data.synthetic import LAG_BINS, LOADS, OFFSETS
from eval import decision
from slrn.model import configurations


def _grid(task):
    far = "far" if task == "A-K" else "seen"
    for n in LOADS:
        yield "validation", "near", n
        yield "validation", far, n
        if task == "A-K":
            yield "A-Near", "near", n
            yield "A1", "far", n
            yield "A1-sequence", "far", n
            if n in (4, 16):
                yield "A2-H2-K", "far", n
                yield "A-Boundary", "boundary1", n
                yield "A-Boundary", "boundary2", n
        else:
            yield "AT-Near", "near", n
            for split in ("seen", "holdout"):
                yield f"AT1-{split}", split, n
                if n in (2, 4):
                    yield f"AT2-{split}", split, n
    if task == "A-T":
        yield "AT-Spacing", "spacing", 2


def _reports(root, task="A-K", count=5, updates=977, successes=None):
    """Each specified success is a whole correct history. Other histories score zero."""
    paths = []
    for model, p in configurations(task):
        label = f"{model}-{p}" if model == "D1-L" else model
        directory = root / f"{task}-{label}"
        directory.mkdir()
        cells = []
        histories = Counter()
        with (directory / "cases.jsonl").open("w") as stream:
            for name, split, n in _grid(task):
                size = count * (3 if split == "spacing" else 1)
                q = min(8, n) if task == "A-K" else 1
                default = size if model == "T0" or (model == "T1" and split == "near") else 0
                hits = (successes or {}).get((label, name, split, n), default)
                histories[name] += size
                cell = {"name": name, "split": split, "n": n}
                cells.append(
                    {
                        **cell,
                        "sequences": size,
                        "queries": size * q,
                        "correct": hits * q,
                        "accuracy": hits / size,
                        "nll": 1.5,
                    }
                )
                for i in range(size):
                    if task == "A-K":
                        lag = LAG_BINS[split][0]
                    else:
                        offsets = OFFSETS.get(split, (177, 169, 161, 145))
                        lag = offsets[i % len(offsets)]
                    row = {
                        **cell,
                        "case_id": f"{name}/{split}/{n}/{i}",
                        "lags": [lag] * q,
                        "queries": q,
                        "correct": int(i < hits) * q,
                    }
                    stream.write(json.dumps(row) + "\n")
        manifests = {
            k: {"sha256": sha256(k.encode()).hexdigest(), "histories": v}
            for k, v in histories.items()
        }
        evaluation = {
            "paired_file": "cases.jsonl",
            "cells": cells,
            "manifests": manifests,
            "leakage_ok": True,
            "validation_query_nll": 1.5,
            "capacity_curve": [],
            "load_at_query_counts": {},
        }
        report = {
            "run_id": directory.name,
            "task": task,
            "variant": model,
            "permutation": p,
            "optimizer_updates": updates,
            "precision": "fp32",
            "seed": 11,
            "status": "complete",
            "eval_count": count,
            "evaluation": evaluation,
            "config_hash": label,
            "git_commit": "8a4f4ea",
            "dirty": True,
        }
        path = directory / "report.json"
        path.write_text(json.dumps(report))
        paths.append(path)
    return paths


def _change(path, **fields):
    report = json.loads(path.read_text())
    report.update(fields)
    path.write_text(json.dumps(report))


def _arm(paths, task="A-K"):
    return decision.decide(paths)["tasks"][task]


@pytest.mark.parametrize(("task", "far", "load"), [("A-K", "far", 16), ("A-T", "seen", 4)])
@pytest.mark.parametrize("model", ["T0", "T1"])
def test_validation_only_matched_load(task, far, load, model):
    split = "near" if model == "T1" else far
    cells = [
        {"name": "validation", "split": s, "n": n, "accuracy": 1.0}
        for s in ("near", far)
        for n in LOADS
    ]
    target = next(c for c in cells if c["split"] == split and c["n"] == load)
    target["accuracy"] = 0.899
    assert not decision.validation_passes(task, model, {"cells": cells})
    target["accuracy"] = 0.90
    assert decision.validation_passes(task, model, {"cells": cells})
    with pytest.raises(ValueError, match="validation"):
        decision.validation_passes(task, model, {"cells": cells + [target]})


def test_independent_budgets_and_validation_only_escalation(tmp_path):
    ak = _reports(tmp_path, successes={("T1", "validation", "near", 16): 4})
    at = _reports(tmp_path, "A-T", updates=2442, successes={("T0", "validation", "seen", 4): 0})
    arms = decision.decide(ak + at)["tasks"]
    assert arms["A-K"]["decision"] == "escalate"
    assert arms["A-K"]["escalate"]
    assert arms["A-T"]["decision"] == "stop"
    assert not arms["A-T"]["escalate"]
    for path in at[:2]:
        evaluation = json.loads(path.read_text())["evaluation"]
        cells = [c for c in evaluation["cells"] if c["name"] == "validation"]
        _change(path, optimizer_updates=977, evaluation={"cells": cells})
    assert _arm(at[:2], "A-T")["decision"] == "escalate"


def test_full_screen_and_descriptive_means(tmp_path):
    paths = _reports(
        tmp_path,
        count=1000,
        successes={
            ("D1", "A1", "far", 16): 750,
            ("D1", "A2-H2-K", "far", 4): 100,
            ("D1", "A2-H2-K", "far", 16): 550,
            ("D0", "A2-H2-K", "far", 16): 250,
            ("T1", "A1", "far", 16): 4,
        },
    )
    result = decision.decide(paths)
    assert result["confirmatory"] is False
    arm = result["tasks"]["A-K"]
    assert arm["decision"] == "screen_pass"
    assert arm["descriptive"]["H1"]["mean_pp"] == -25
    h2 = arm["descriptive"]["H2-K"]
    assert h2["mean_pp"] == pytest.approx(20)
    assert h2["cells"][0]["floor"] and not h2["floor"]
    assert not arm["escalate"]
    json.dumps(result, allow_nan=False)


def test_sequence_clustering_can_fail_despite_low_point_estimate():
    # Same 80 correct out of 8000, allocated to 10 or 80 independent histories.
    high = decision._upper95({0: Counter({8: 10, 0: 990})}, 8)
    low = decision._upper95({0: Counter({1: 80, 0: 920})}, 8)
    assert low < 1 / 256 + 0.01 < high
    assert high == decision._upper95({0: Counter({0: 990, 8: 10})}, 8)


def test_time_offsets_permutations_holdout_and_small_sample(tmp_path):
    paths = _reports(
        tmp_path,
        "A-T",
        successes={
            ("D0-L", "AT2-seen", "seen", 2): 1,
            ("D1-L-P1", "AT2-seen", "seen", 2): 2,
            ("T0", "AT1-holdout", "holdout", 4): 0,
            ("T1", "AT2-holdout", "holdout", 4): 1,
            **{(v, "AT2-holdout", "holdout", n): 5 for v in ("D0-L", "D1-L-P1") for n in (2, 4)},
        },
    )
    arm = _arm(paths, "A-T")
    assert arm["decision"] == "review"
    issues = arm["controls"]["issues"]
    assert any("1000" in s for s in issues)
    assert any("AT2-holdout" in s for s in issues)
    assert not arm["escalate"]
    h2 = arm["descriptive"]["H2-T-seen"]
    # Offset sizes 2,1,1,1. P1 gains 1/4 at N2. P2 loses 1/8 at N2.
    assert h2["P1"]["mean_pp"] == pytest.approx(12.5)
    assert h2["P2"]["mean_pp"] == pytest.approx(-6.25)
    assert h2["opposite_signs"] and h2["mean_pp"] == pytest.approx(3.125)
    assert arm["descriptive"]["H2-T-holdout"]["P1"]["ceiling"]
    assert not arm["descriptive"]["H2-T-holdout"]["P2"]["ceiling"]
    assert any("T0" in flag and "holdout" in flag for flag in arm["diagnostics"])
    assert _arm([p for p in paths if "L16-L" not in str(p)], "A-T")["missing"] == ["L16-L"]


def test_failed_screen_controls_and_memory_off_do_not_escalate(tmp_path):
    paths = _reports(
        tmp_path,
        successes={
            ("T0", "A-Near", "near", 16): 0,
            ("T1", "A-Near", "near", 16): 0,
            ("T0", "A1", "far", 16): 4,
        },
    )
    for path in paths[1:3]:
        evaluation = json.loads(path.read_text())["evaluation"]
        _change(path, evaluation={**evaluation, "leakage_ok": False})
    arm = _arm(paths)
    assert arm["decision"] == "review" and not arm["escalate"]
    assert arm["controls"]["leakage_failures"] == ["A0", "T1"]
    assert {"T0_far", "T0_near", "T1_near"} <= set(arm["controls"]["issues"])
    assert arm["descriptive"]["H2-K"]["floor"]


@pytest.mark.parametrize(
    "changes",
    [
        {"status": "failed"},
        {"optimizer_updates": 2442},
        {"optimizer_updates": 245},
        {"precision": "bf16"},
        {"seed": 23},
        {"permutation": "P2"},
        {"eval_count": 1000},
        {"paired_sha256": "wrong"},
    ],
)
def test_bad_run_metadata(tmp_path, changes):
    paths = _reports(tmp_path)
    _change(paths[-1], **changes)
    assert _arm(paths)["decision"] == "invalid"


@pytest.mark.parametrize(
    "error", ["manifest", "missing", "duplicate", "nan", "wrong_counts", "wrong_load"]
)
def test_bad_summary(tmp_path, error):
    paths = _reports(tmp_path)
    evaluation = json.loads(paths[-1].read_text())["evaluation"]
    cells = evaluation["cells"]
    if error == "manifest":
        evaluation["manifests"]["A1"]["sha256"] = "0" * 64
    elif error == "missing":
        cells.pop()
    elif error == "duplicate":
        cells.append(cells[0])
    elif error == "wrong_load":
        evaluation["load_at_query_counts"]["A1/far/16"] = {"8": 40}
    elif error == "nan":
        cells[0]["nll"] = float("nan")
    else:
        cells[0]["sequences"] = 1000
    _change(paths[-1], evaluation=evaluation)
    assert _arm(paths)["decision"] == "invalid"


@pytest.mark.parametrize("error", ["id", "duplicate", "lags", "hits", "truncated", "missing"])
def test_paired_integrity(tmp_path, error):
    paths = _reports(tmp_path)
    pair = paths[-1].with_name("cases.jsonl")
    rows = [json.loads(line) for line in pair.read_text().splitlines()]
    if error == "id":
        rows[0]["case_id"] = "unmatched"
    elif error == "duplicate":
        rows[0] = rows[1]
    elif error == "lags":
        rows[0]["lags"][0] += 1
    elif error == "hits":
        rows[0]["correct"] = 1
    elif error == "truncated":
        rows.pop()
    pair.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if error == "missing":
        pair.unlink()
    assert _arm(paths)["decision"] == "invalid"


def test_tiny_cli_and_missing_duplicate_runs(tmp_path, capsys, monkeypatch):
    paths = _reports(tmp_path)
    assert _arm(paths[:-1])["decision"] == "incomplete"
    assert _arm(paths + paths[:1])["decision"] == "invalid"
    monkeypatch.setattr(sys, "argv", ["eval.decision", *map(str, paths)])
    decision.main()
    arm = json.loads(capsys.readouterr().out)["tasks"]["A-K"]
    assert arm["decision"] == "review"
    assert any("1000" in s for s in arm["controls"]["issues"])
    assert all(c["upper95"] > 0 for c in arm["controls"]["T1_far"])


def test_bad_arm_cannot_block_other_escalation(tmp_path):
    ak = _reports(tmp_path, successes={("T0", "validation", "far", 16): 4})
    at = _reports(tmp_path, "A-T")
    _change(at[-1], seed=47)
    tasks = decision.decide(at + ak)["tasks"]
    assert tasks["A-T"]["decision"] == "invalid"
    assert tasks["A-K"]["decision"] == "escalate"
    assert tasks["A-K"]["validation"]["T0"]["n"] == 16


def test_reordered_records_and_valid_checksum(tmp_path):
    paths = _reports(tmp_path)
    paired = paths[-1].with_name("cases.jsonl")
    paired.write_bytes(b"".join(reversed(paired.read_bytes().splitlines(keepends=True))))
    _change(paths[-1], paired_sha256=sha256(paired.read_bytes()).hexdigest())
    assert _arm(paths)["decision"] == "review"
