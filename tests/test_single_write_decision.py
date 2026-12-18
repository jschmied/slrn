"""Handwritten A-K report fixtures only. No stream generation or training."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from data.synthetic import LAG_BINS, Query
from eval import decision, screen, single_write

PASS = {"decision": "screen_pass"}
HITS = {
    "T0": {("A1", 16): [8] * 4},
    "T1": {},
    "A0": {("A1", 16): [8, 2, 6, 4]},
    "D0": {("A1", 4): [3] * 4, ("A1", 16): [4] * 4, ("A2-H2-K", 16): [2] * 4},
    "D1": {("A1", 16): [1] * 4},
    "M0": {},
    "M0-d": {},
    "D0-unit": {},
    "A0-abs": {("A1", 1): [1, 0, 1, 1], ("A1", 4): [1] * 4, ("A1", 16): [2, 3, 0, 3]},
    "D1-relative": {("A1", 1): [1, 1, 0, 0], ("A1", 16): [2] * 4, ("A2-H2-K", 16): [6] * 4},
}


def _read(paths):
    reports = {label: json.loads(path.read_text()) for label, path in paths.items()}
    return single_write._read(paths, reports, 4)[:2]


def _write(path, report, rows):
    content = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.with_name("paired.jsonl").write_bytes(content)
    report["paired_sha256"] = sha256(content).hexdigest()
    path.write_text(json.dumps(report))


@pytest.fixture
def paths(tmp_path):
    paths = {}
    for label, scores in HITS.items():
        directory = tmp_path / label
        directory.mkdir()
        paths[label] = directory / "report.json"
        # Pass only hand-set query metadata and scores through the real row writer.
        summary = screen._Summary()
        rows = []
        sizes = Counter()
        for name, split, n in sorted(decision._grid("A-K")):
            lag = LAG_BINS[split][1]
            size = min(n, 8)
            queries = [Query(300 + j, 300 + j - lag, n, size - j - 1) for j in range(size)]
            sample = SimpleNamespace(queries=queries, split=split, n_writes=n, candidate_lags=())
            sizes[name] += 4
            replay = label != "T0" and (name == "A2-H2-K" or (name == "A1" and n == 16))
            for i, correct in enumerate(scores.get((name, n), [0] * 4)):
                coords = json.dumps([123, "screening", name, n, split, i], separators=(",", ":"))
                case = SimpleNamespace(sample=sample, case_id=sha256(coords.encode()).hexdigest())
                answers = [(i + j if j < correct else 99, i + j, 1.5) for j in range(size)]
                off = answers if replay and label != "T1" else None
                diagnostic = {"target_only_nll": 1.0} if off and name == "A1" else None
                rows.append(
                    summary.record(
                        name, case, answers, None, off, 0.0 if replay else None, diagnostic
                    )
                )
        evaluation = summary.report("A-K")
        evaluation["paired_file"] = "paired.jsonl"
        evaluation["manifests"] = {
            k: {"histories": v, "sha256": k, "recipe": {"seed": 123}} for k, v in sizes.items()
        }
        # Even the reference can have different file order from the manifest.
        if label == "T0":
            rows.reverse()
        elif label == "A0-abs":
            rows = rows[1:] + rows[:1]
        _write(paths[label], {"evaluation": evaluation, "eval_count": 4}, rows)
    return paths


def test_single_pass_in_manifest_order(paths, monkeypatch):
    opened = Counter()
    original = Path.open

    def track(path, *args, **kwargs):
        if path.name == "paired.jsonl":
            opened[path] += 1
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track)
    _, scores = _read(paths)
    assert opened == Counter(path.with_name("paired.jsonl") for path in paths.values())
    for label, rows in HITS.items():
        for n in (1, 16):
            assert scores[label][n].tolist() == rows.get(("A1", n), [0] * 4)


def test_frozen_intervals_and_descriptive_contrasts(paths):
    result = single_write._compare(*_read(paths), PASS)
    json.dumps(result, allow_nan=False)
    assert result["passed"] == ["A0-abs"]
    a = result["candidates"]["A0-abs"]
    d = result["candidates"]["D1-relative"]
    assert a["N1"]["accuracy"] == 0.75
    assert a["N16"]["difference_pp"] == -37.5
    assert d["N1"]["interval_pp"][0] == 0
    assert d["N16"]["difference_pp"] == 12.5
    indices = np.random.default_rng(11).integers(4, size=(10_000, 4))
    for stats, delta in (
        (a["N1"], [100, 0, 100, 100]),
        (d["N1"], [100, 100, 0, 0]),
        (a["N16"], [-75, 12.5, -75, -12.5]),
    ):
        draws = np.array(delta)[indices].mean(axis=1)
        assert stats["interval_pp"] == pytest.approx(np.percentile(draws, [1.25, 98.75]))
    desc = result["descriptive"]
    assert [c["mean_pp"] for c in desc["H1"]] == [-87.5, -75]
    assert desc["H1"][1]["ci95_pp"] == [-75, -75]
    native, relative = desc["H2-K"]
    assert native["mean_pp"] == -12.5
    assert relative["mean_pp"] == 25
    assert relative["cells"][0]["floor"] and not relative["floor"]
    assert [c["delta_pp"] for c in desc["H-Bind"][1]["cells"]] == [50, 25]
    assert result["paired_d0"]["difference_pp"] == 50


@pytest.mark.parametrize("candidate", ["A0-abs", "D1-relative"])
def test_repeat_and_control_gate(paths, candidate):
    del paths[candidate]
    result = single_write._compare(*_read(paths), {"decision": "review"})
    assert not result["passed"]
    (remaining,) = result["candidates"].values()
    assert remaining["N1"]["percentiles"] == [1.25, 98.75]
    assert single_write._compare(*_read(paths), PASS)["passed"] == (
        ["A0-abs"] if candidate == "D1-relative" else []
    )


@pytest.mark.parametrize(
    ("wins", "gain", "passed"), [(100, 40, False), (101, 29, False), (101, 30, True)]
)
def test_exact_thresholds(monkeypatch, wins, gain, passed):
    # Hand-set per-history hits exercise the inclusive 3 pp and strict 10% boundaries.
    scores = {
        label: {1: np.zeros(1000, dtype=int), 16: np.zeros(1000, dtype=int)} for label in HITS
    }
    scores["A0-abs"][1][:wins] = 1
    scores["A0"][1][: wins - gain] = 1
    monkeypatch.setattr(single_write, "_descriptive", lambda *_: {})
    assert single_write._compare({}, scores, PASS)["passed"] == (["A0-abs"] if passed else [])


@pytest.mark.parametrize(
    ("label", "error", "message"),
    [
        ("D0-unit", "manifest", "manifest hash"),
        ("D0-unit", "order", "unmatched queries"),
        ("D0-unit", "metadata", "query metadata"),
        ("D0-unit", "count", "eval_count"),
        ("D1-relative", "case", "unmatched paired"),
        ("D1-relative", "missing", "paired"),
        ("A0-abs", "checksum", "checksum"),
        ("A0-abs", "target", "unmatched queries"),
        ("A0-abs", "hits", "paired totals"),
        ("A0-abs", "lags", "lag"),
    ],
)
def test_invalid_extra_reports(paths, label, error, message):
    path = paths[label]
    report = json.loads(path.read_text())
    rows = [json.loads(line) for line in path.with_name("paired.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["name"] == "A1" and r["n"] == 16)
    if error == "count":
        report["eval_count"] = 3
    elif error == "manifest":
        report["evaluation"]["manifests"]["A1"]["sha256"] = "other"
    elif error == "metadata":
        del rows[-1]["query_metadata"]
    elif error == "order":
        row["query_metadata"].reverse()  # All eight lags are identical.
    elif error == "case":
        row["case_id"] = "other"
    elif error == "missing":
        rows.pop()
    elif error == "target":
        row["query_metadata"][0]["target"] += 1
    elif error == "hits":
        row["query_metadata"][row["correct"]]["correct"] = 1
        row["correct"] += 1
    elif error == "lags":
        row["lags"][0] = 127
    _write(path, report, rows)
    if error == "checksum":
        path.write_text(json.dumps(dict(report, paired_sha256="wrong")))
    with pytest.raises(ValueError, match=message):
        single_write._compare(*_read(paths), PASS)
