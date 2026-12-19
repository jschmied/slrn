"""Small synthetic width files for alignment custody, without models or checkpoints."""

import numpy as np
import pytest
import torch

from eval import cg_alignment_evidence as evidence
from eval import cg_width as width


def _pin(folder, report, monkeypatch):
    path = folder / "report.json"
    width.write_json(path, report)
    monkeypatch.setattr(evidence, "REPORT", width.file_hash(path))


def _arm(folder, arm, refs, *, uniform_wins=False):
    matrix = arm == "M0"
    stages = width.replay.MATRIX if matrix else width.replay.CG
    head = {"native": True} if matrix else {"native": True, "S": False}
    rows = []
    for cell in width.decision._CELLS:
        for i in range(width.decision._COUNT):
            fields = {
                "case_id": f"{cell}-{i}",
                "target": 7,
                "cell": cell,
                "lag": 5 if cell.startswith("near") else 190 + i,
            }
            refs.append({**fields, "scores": {k: {"correct": v} for k, v in head.items()}})
            rows.append({**fields, "load": 1, "duplicates": False, "head": head})
    scores = torch.zeros(len(rows), 2, 2, len(stages), 256, dtype=torch.float64)
    scores[..., 7] = 0.5
    scores[0, 0, 0, 0, 8] = 0.5  # tied first block, combined hit, no N=1 attribution
    if not matrix and not uniform_wins:
        scores[:, 0, :, stages.index("U32"), 8] = 0.75
    labels = torch.full((len(rows),), 7)
    for row, views in zip(
        rows, width.replay._views(scores[:, 0], scores[:, 1], stages, labels), strict=True
    ):
        if row["cell"].endswith("/1"):
            for view in views.values():
                view["first_loss"] = None
        row["views"] = views
    path = folder / f"{arm}.f64"
    scores.numpy().astype("<f8").tofile(path)
    return {
        "state_sha256": arm,
        "scores": {
            "file": path.name,
            "sha256": width.file_hash(path),
            "shape": list(scores.shape),
            "dtype": "<f8",
            "modes": ["intact", "target_only"],
            "stages": list(stages),
        },
        "receipt": width.decoder._save(folder / f"{arm}.jsonl", rows),
        "summary": width.decision.summarize(arm, rows),
    }


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setattr(width.decision, "_COUNT", 3)
    refs = {a: [] for a in width.ARMS}
    records = {a: {"state_sha256": a} for a in width.ARMS}
    arms = {a: _arm(tmp_path, a, refs[a]) for a in width.ARMS}
    report = {
        "environment": width.at_shift.environment(),
        "numpy": np.__version__,
        "decoder_sha256": width.evidence.REPORT,
        "read_path_sha256": width.decoder.REPORT,
        "signal_sha256": width.decoder.previous.source.REPORT,
        "training_positions": 0,
        "template_lag": 192,
        "arms": arms,
        "decision": width.decision.decide({a: m["summary"] for a, m in arms.items()}),
    }
    _pin(tmp_path, report, monkeypatch)
    return report, refs, records


def test_pin():
    assert evidence.REPORT == "fe6692f051b2fbc16b42d4d43a2d2f1d9c702c037090afdfe3f50d7e786d1021"


def test_replay(tmp_path, saved):
    report, refs, records = saved
    assert evidence.verify(tmp_path, refs, records) == report


@pytest.mark.parametrize("file", ["report.json", "C2-0.f64", "Q4-0.jsonl", "M0.f64"])
def test_changed_bytes(tmp_path, saved, file):
    with (tmp_path / file).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="changed evidence"):
        evidence.verify(tmp_path, *saved[1:])


@pytest.mark.parametrize(
    "field",
    [
        "environment",
        "numpy",
        "decoder_sha256",
        "read_path_sha256",
        "signal_sha256",
        "template_lag",
        "training_positions",
    ],
)
def test_wrong_chain(tmp_path, saved, monkeypatch, field):
    saved[0][field] = "changed"
    _pin(tmp_path, saved[0], monkeypatch)
    with pytest.raises(ValueError, match="host, evidence"):
        evidence.verify(tmp_path, *saved[1:])


@pytest.mark.parametrize("field", ["case_id", "cell", "target", "lag", "native", "S", "state"])
def test_unmatched_inputs(tmp_path, saved, field):
    _, refs, records = saved
    row = refs["Q4-0"][-1]
    if field == "state":
        records["M0"]["state_sha256"] = "wrong"
    elif field in row["scores"]:
        row["scores"][field]["correct"] = not row["scores"][field]["correct"]
    else:
        row[field] = "wrong"
    with pytest.raises(ValueError, match="mismatch"):
        evidence.verify(tmp_path, refs, records)


@pytest.mark.parametrize(
    "change", ["length", "gap", "rank", "nonfinite", "layout", "rows", "summary", "decision"]
)
def test_resealed_changes(tmp_path, saved, monkeypatch, change):
    report, refs, records = saved
    entry = report["arms"]["C2-0"]
    rec = entry["scores"]
    if change in ("length", "gap", "rank", "nonfinite"):
        path = tmp_path / rec["file"]
        scores = np.fromfile(path, dtype="<f8").reshape(rec["shape"])
        if change == "length":
            scores = scores[:-1]
        elif change == "gap":
            scores[-1, 1, 1, -1, 7] = 0.25
        elif change == "rank":
            scores[-1, 0, 0, 5, 9] = 0.75  # additional rival, same gap
        else:
            scores[-1, 0, 0, 0, 9] = -np.inf
        scores.tofile(path)
        rec["sha256"] = width.file_hash(path)
    elif change == "layout":
        rec["modes"].reverse()
    elif change == "rows":
        receipt = entry["receipt"]
        path = tmp_path / receipt["file"]
        path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))
        receipt["sha256"] = width.file_hash(path)
    elif change == "summary":
        entry["summary"]["competition"]["BA"]["mean_gap"] += 0.001
    else:
        report["decision"]["flags"]["Q4-0"]["qualifies"] = True
    _pin(tmp_path, report, monkeypatch)
    with pytest.raises(ValueError, match="width|row count"):
        evidence.verify(tmp_path, refs, records)


def test_other_consistent_decision(tmp_path, saved, monkeypatch):
    report, refs, records = saved
    folder = tmp_path / "uniform"
    folder.mkdir()
    arms = {a: _arm(folder, a, [], uniform_wins=True) for a in width.ARMS}
    report["arms"] = arms
    report["decision"] = width.decision.decide({a: m["summary"] for a, m in arms.items()})
    assert report["decision"]["decision"] == "Investigate gate concentration at fixed width"
    _pin(folder, report, monkeypatch)
    with pytest.raises(ValueError, match="alignment decision"):
        evidence.verify(folder, refs, records)
