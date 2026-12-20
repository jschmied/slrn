"""Small hand-built histories, deterministic CPU arms and a reversible replay fixture."""

import json
import subprocess
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from test_wide_screen import _Fixture

from data import manifests, synthetic
from eval import frozen_natural as natural
from slrn.wide_run import PAIRS, SPECS


def _cases():
    for i in range(natural._COUNT):
        writes = {j: (j + 1, 10 * i + j) for j in range(32)}
        # The first query targets the newest write. The oldest group contributes
        # one or two observations, always in slot 2 and sometimes in slot 8.
        selected = [31, 0, 9, 16, 25, 11, 23, 1 if i % 2 else 19]
        x = synthetic._events(512, writes, {160 + j: k for j, k in enumerate(selected)}, "far")
        case = manifests._id(natural._DATA, "screening", "A1", 32, "far", i)
        yield manifests.Case(case, x, source="A1", phase="screening")


def _check():
    pass


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(natural, "_COUNT", 8)
    monkeypatch.setattr(natural, "_PREFIX", 4)
    monkeypatch.setattr(natural, "_DRAWS", 211)
    monkeypatch.setattr(natural, "_DATA", 9999)
    monkeypatch.setattr(natural, "_cases", _cases)
    arms = {s.name: _Fixture(s) for s in SPECS}

    @contextmanager
    def half_prediction(models):
        assert models is arms
        for test, _ in PAIRS.values():
            models[test].perfect = not models[test].perfect
        try:
            yield
        finally:
            for test, _ in PAIRS.values():
                models[test].perfect = not models[test].perfect

    def probe(arm, model, inputs, rows, targets, logits, check):
        return [[0.0, 0.0] for _ in rows]

    monkeypatch.setattr(natural, "_probe", probe)
    monkeypatch.setitem(
        sys.modules, "slrn.frozen_stage", SimpleNamespace(half_prediction=half_prediction)
    )
    (tmp_path / "attempt.json").write_text("{}")
    (tmp_path / "other.jsonl").write_bytes(b"untouched")
    return tmp_path, arms


def test_protocol():
    assert (natural._DATA, natural._COUNT, natural._PREFIX) == (193, 4096, 512)
    assert (natural._SLOT_SEED, natural._BOOT_SEED, natural._DRAWS) == (3664, 3663, 10_000)


def test_shared_edits_prefix_and_parent_rebuild(setup):
    folder, arms = setup
    report = natural.evaluate(arms, folder, _check)
    assert report["valid"] is True and report["decision"] == "keep_b10"
    assert (folder / "other.jsonl").read_bytes() == b"untouched"
    assert set(report["files_sha256"]) == {"natural.jsonl"}
    rows = [json.loads(line) for line in (folder / "natural.jsonl").read_bytes().splitlines()]
    slots = np.random.Generator(np.random.PCG64(3664)).permutation(np.arange(8))
    assert [r["slot"] for r in rows] == (slots + 1).tolist()
    for i, row in enumerate(rows):
        assert set(row["scores"]) == set(arms)
        assert ("half" in row) == (i < 4)
        if i < 4:
            assert set(row["half"]) == {a for a, _ in PAIRS.values()}
    half = report["half"]
    assert half["histories"] == 4 and half["deprioritize"] is False
    for label, (a, b) in PAIRS.items():
        assert len(arms[b].calls) == 4 and len(arms[a].calls) == 8
        for j in range(4):
            assert arms[a].calls[j][1][:4].equal(arms[a].calls[j + 4][1])
        correct = int(arms[a].perfect)
        summary = report["models"][a]
        assert summary["oldest_accuracy"]["correct"] == 12 * correct
        assert summary["q2_accuracy"]["count"] == 16
        assert summary["q3_accuracy"]["count"] == 20
        assert summary["q4_accuracy"]["count"] == 16
        assert summary["edit"]["baseline_hits"] == summary["edit"]["after_hits"] == 8 * correct
        assert [x["count"] for x in summary["edit_by_slot"]] == [1] * 8
        assert report["contrasts"][label]["joint_switch"]["difference_pp"] == 200 * correct - 100
        assert half["reference_models"][a]["oldest_accuracy"]["correct"] == 6 * correct
        assert half["models"][a]["oldest_accuracy"]["correct"] == 6 * (1 - correct)
        assert half["contrasts"][a]["accuracy"]["difference_pp"] == 100 - 200 * correct
    average = report["average"]
    assert average["oldest_accuracy"]["count"] == 12
    assert average["oldest_accuracy"]["histories"] == 8
    assert average["oldest_accuracy"]["ci95_pp"] == pytest.approx([100 / 3] * 2)
    assert average["oldest_nll"]["difference_nats"] == pytest.approx(-4 / 3)
    assert average["slot_8_nll"]["difference_nats"] == pytest.approx(-4 / 3)
    assert half["average"]["oldest_nll"]["difference_nats"] == pytest.approx(4 / 3)
    assert half["average"]["oldest_accuracy"]["count"] == 6
    script = """
import json, sys
assert 'torch' not in sys.modules
sys.modules['torch'] = None
from eval import frozen_natural as n
n._COUNT, n._PREFIX, n._DRAWS, n._DATA = 8, 4, 211, 9999
report = json.load(sys.stdin)
assert n.validate(sys.argv[1], report, lambda: None) == report
assert sys.modules['torch'] is None
"""
    subprocess.run(
        [sys.executable, "-c", script, str(folder)], input=json.dumps(report), text=True, check=True
    )
    with pytest.raises(ValueError, match="unused"):
        natural.evaluate(arms, folder, _check)


def test_ties_and_diagnostic_do_not_decide_full_comparison(setup):
    folder, arms = setup
    for a, _ in PAIRS.values():
        arms[a].perfect = True
    arms[next(iter(PAIRS.values()))[0]].tie = True
    report = natural.evaluate(arms, folder, _check)
    assert report["half"]["deprioritize"] is True
    assert report["decision"] == "keep_b10"
    edit = report["models"][next(iter(PAIRS.values()))[0]]["edit"]
    assert edit["baseline_hits"] == 8 and edit["strict_baseline_hits"] == 0
    assert edit["joint_switches"] == 0


@pytest.mark.parametrize(
    "accuracy,nll,decision",
    [
        ([-0.4, -0.1], [0.001, 0.019], "keep_b10"),
        ([-0.5, -0.1], [0.001, 0.019], "deficit_confirmed"),
        ([-0.4, -0.1], [0.001, 0.02], "deficit_confirmed"),
        ([-1, 0], [0.01, 0.05], "hold"),
        ([-1, -0.1], [0, 0.05], "hold"),
    ],
)
def test_practical_priority_and_strict_bounds(accuracy, nll, decision):
    average = {"oldest_accuracy": {"ci95_pp": accuracy}, "oldest_nll": {"ci95_nats": nll}}
    assert natural._decision(average) == decision


def test_bootstrap_ratios_and_equal_pair_mean(monkeypatch):
    monkeypatch.setattr(natural, "_DRAWS", 211)
    n = 12
    rng = np.random.default_rng(42)
    groups = np.tile(np.arange(8) % 4, (n, 1))
    groups[:, 4] = np.arange(n) % 3
    groups[0] = 1
    masks = natural._masks(groups)
    draws = np.random.Generator(np.random.PCG64(3663)).integers(n, size=(211, n))
    comparisons, estimates = {}, []
    for label in PAIRS:

        def model():
            hits = rng.integers(2, size=(n, 8))
            losses = rng.random((n, 8))
            return {
                k: (losses if k.endswith("nll") else hits[:, : mask.shape[1]]) * mask
                for k, mask in masks.items()
            }

        a, b = model(), model()
        comparisons[label] = a, b
        delta = a["oldest_accuracy"] - b["oldest_accuracy"]
        estimates.append(100 * delta[draws].sum((1, 2)) / (groups[draws] == 0).sum((1, 2)))
    results, average = natural._effects(comparisons, masks, _check)
    for label, expected in zip(PAIRS, estimates, strict=True):
        assert results[label]["oldest_accuracy"]["ci95_pp"] == pytest.approx(
            np.percentile(expected, [2.5, 97.5])
        )
        a, b = comparisons[label]
        delta = a["oldest_nll"] - b["oldest_nll"]
        nll = delta[draws].sum((1, 2)) / (groups[draws] == 0).sum((1, 2))
        assert results[label]["oldest_nll"]["ci95_nats"] == pytest.approx(
            np.percentile(nll, [2.5, 97.5])
        )
    assert average["oldest_accuracy"]["histories"] == n - 1
    assert average["oldest_accuracy"]["ci95_pp"] == pytest.approx(
        np.percentile(np.mean(estimates, axis=0), [2.5, 97.5])
    )


def test_reject_modified_evidence_and_report(setup):
    folder, arms = setup
    result = natural.evaluate(arms, folder, _check)
    path = folder / "natural.jsonl"
    original = path.read_bytes()
    first, rest = original.split(b"\n", 1)
    name = next(iter(PAIRS.values()))[0]
    for change in ("seed", "edit", "fingerprint", "missing", "extra", "half_score", "full_score"):
        row = json.loads(first)
        if change == "seed":
            row["case_id"] = manifests._id(192, "screening", "A1", 32, "far", 0)
        elif change == "edit":
            row["replacement"] ^= 1
        elif change == "fingerprint":
            row["fingerprint"] = "0" * 64
        elif change == "missing":
            row.pop("half")
        elif change == "extra":
            row["half"]["other"] = row["half"][name]
        elif change == "half_score":
            row["half"][name]["leakage"] = 1
        else:
            row["scores"][name]["new"]["rank"] = 0
        path.write_bytes(natural.wide._json(row) + b"\n" + rest)
        with pytest.raises(ValueError):
            natural.validate(folder, result, _check)
    lines = original.splitlines(keepends=True)
    last = json.loads(lines[-1])
    last["half"] = json.loads(first)["half"]
    path.write_bytes(b"".join(lines[:-1]) + natural.wide._json(last) + b"\n")
    with pytest.raises(ValueError):
        natural.validate(folder, result, _check)
    for data in (rest, original + first + b"\n", original[:-1]):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            natural.validate(folder, result, _check)
    path.write_bytes(original)
    with pytest.raises(ValueError, match="unmatched"):
        natural.validate(folder, dict(result, valid=1), _check)
    result["half"]["average"]["oldest_nll"]["ci95_nats"][0] += 1
    with pytest.raises(ValueError, match="unmatched"):
        natural.validate(folder, result, _check)


def test_deadline_and_leakage(setup):
    folder, arms = setup

    def stop():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        natural.evaluate(arms, folder, stop)
    assert not (folder / "natural.jsonl").exists()
    arms[next(iter(PAIRS.values()))[0]].leak = True
    with pytest.raises(ValueError, match="leakage"):
        natural.evaluate(arms, folder, _check)
