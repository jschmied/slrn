"""Synthetic decoder receipts and ordered read-path references only."""

import pytest

from eval import cg_decoder as decoder
from eval import cg_width_evidence as evidence


def _pin(folder, report, monkeypatch):
    path = folder / "report.json"
    decoder.write_json(path, report)
    monkeypatch.setattr(evidence, "REPORT", decoder.file_hash(path))


def _probe(folder, arm, stage, block, lag, *, broad=True):
    accuracy = {
        "x": 1,
        "V": 0.75,
        "A": 0.75,
        "BA": 0.6875 if broad else 1,
        "P": 0.75,
        "random32": 0.75,
        "random64": 0.875,
    }
    pairs = [{"keys": pair, "accuracy": accuracy} for pair in decoder.geometry.key_pairs()]
    path = folder / f"{arm}-{stage}-b{block}-lag{lag}.jsonl"
    return {
        "receipt": decoder._save(path, pairs),
        "summary": decoder.decision.classify([accuracy] * 32),
    }


def _outcome(report):
    return decoder.decision.decide(
        {a: report["geometry"]["245"][a][0]["lags"]["192"]["summary"] for a in decoder.PRIMARY},
        {a: report["functional"][a]["summary"] for a in decoder.PRIMARY},
    )


@pytest.fixture
def saved(tmp_path, monkeypatch):
    report = {
        "environment": decoder.at_shift.environment(),
        "numpy": decoder.np.__version__,
        "training_positions": 0,
        "read_path_sha256": decoder.REPORT,
        "signal_sha256": decoder.previous.source.REPORT,
        "geometry": {"initial": {}, "245": {}},
        "functional": {},
    }
    refs = {}
    for arm in decoder.PRIMARY:
        for stage, arms in report["geometry"].items():
            arms[arm] = []
            for block in (0, 1):
                lags = {
                    str(lag): _probe(tmp_path, arm, stage, block, lag)
                    for lag in decoder.geometry.LAGS
                }
                arms[arm].append({"lags": lags})
        rows = []
        for split, lag in (("near", 5), ("far", 192)):
            for n in (1, 4, 16):
                for i in range(128):
                    score = {"correct": True, "prediction": 7, "nll": 1.0, "margin": 2.0}
                    rows.append(
                        {
                            "case_id": f"{split}/{n}/{i}",
                            "cell": f"{split}/{n}",
                            "lag": lag,
                            "query": lag,
                            "target_write": 0,
                            "target": 7,
                            "blocks": [{}, {}],
                            "scores": {k: dict(score) for k in ("native", "S", "P0", "P1")},
                        }
                    )
        report["functional"][arm] = {
            "receipt": decoder._save(tmp_path / f"{arm}-245.jsonl", rows),
            "summary": decoder.decision.summarize(rows),
        }
        refs[arm] = rows
    report["decision"] = _outcome(report)
    _pin(tmp_path, report, monkeypatch)
    return report, refs


def test_pinned_digest():
    assert evidence.REPORT == "f1c8f95a69ad9e391e2558bd77d8fa1ea4136d71b6df2bac9c310c30db4745df"


def test_replay_and_report_hash(saved, tmp_path):
    report, refs = saved
    assert evidence.verify(tmp_path, refs) == report
    with (tmp_path / "report.json").open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="changed evidence"):
        evidence.verify(tmp_path, refs)


@pytest.mark.parametrize(
    "field", ["environment", "numpy", "read_path_sha256", "signal_sha256", "training_positions"]
)
def test_wrong_prior(saved, tmp_path, monkeypatch, field):
    report, refs = saved
    report[field] = "changed"
    _pin(tmp_path, report, monkeypatch)
    with pytest.raises(ValueError, match="host or prior"):
        evidence.verify(tmp_path, refs)


@pytest.mark.parametrize(
    "name", ["Q4-0-initial-b1-lag255.jsonl", "C2-0-245-b0-lag192.jsonl", "Q4-0-245.jsonl"]
)
def test_file_hash(saved, tmp_path, name):
    with (tmp_path / name).open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="changed evidence"):
        evidence.verify(tmp_path, saved[1])


@pytest.mark.parametrize(
    "change", ["order", "truncated", "receipt", "geometry", "functional", "decision", "blocks"]
)
def test_resealed_mismatch(saved, tmp_path, monkeypatch, change):
    report, refs = saved
    blocks = report["geometry"]["initial"]["Q4-0"]
    entry = blocks[1]["lags"]["16"]
    if change in ("order", "truncated"):
        path = tmp_path / entry["receipt"]["file"]
        lines = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b"".join(lines[::-1] if change == "order" else lines[:-1]))
        entry["receipt"]["sha256"] = decoder.file_hash(path)
    elif change == "receipt":
        report["functional"]["C2-0"]["receipt"]["rows"] -= 1
    elif change == "geometry":
        entry["summary"]["broad_pairs"] -= 1
    elif change == "functional":
        report["functional"]["Q4-0"]["summary"]["means"]["far"]["scores"]["P1"]["hits"] -= 1
    elif change == "decision":
        report["decision"]["arms"]["C2-0"]["functional"] = True
    else:
        blocks.pop()
    _pin(tmp_path, report, monkeypatch)
    with pytest.raises(ValueError, match="decoder"):
        evidence.verify(tmp_path, refs)


@pytest.mark.parametrize("change", ["order", "native", "S", "short"])
def test_unmatched_read_path(saved, tmp_path, change):
    refs = saved[1]
    rows = refs["Q4-0"]
    if change == "order":
        rows.reverse()
    elif change == "short":
        rows.pop()
    else:
        rows[-1]["scores"][change]["nll"] += 0.01
    with pytest.raises(ValueError):
        evidence.verify(tmp_path, refs)


def test_consistent_but_open_decision(saved, tmp_path, monkeypatch):
    report, refs = saved
    for arm in decoder.PRIMARY:
        lags = report["geometry"]["245"][arm][0]["lags"]
        (tmp_path / lags["192"]["receipt"]["file"]).unlink()
        lags["192"] = _probe(tmp_path, arm, "245", 0, 192, broad=False)
    report["decision"] = _outcome(report)
    assert report["decision"]["decision"] == "Review the original scale-only draft"
    _pin(tmp_path, report, monkeypatch)
    with pytest.raises(ValueError, match="closed decoder"):
        evidence.verify(tmp_path, refs)
