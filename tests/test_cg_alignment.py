"""Frozen CPU integration, decision boundaries and invalid inputs."""

import json

import pytest

from data.manifests import Case
from data.synthetic import _events
from eval import cg_alignment as job
from eval import cg_alignment_decision as d
from slrn.cg_k_v2 import CGModel


def test_support_counts_histories_not_masks():
    values = [[{"L": 0.08}] * 4] * 80 + [[{"L": 0}] * 4] * 48
    assert d._contrast(values, "L") == {"mean": 0.05, "positive_histories": 80, "supported": True}
    values[79] = [{"L": 1}, {"L": -1}, {"L": 1}, {"L": -1}]
    values[0] = [{"L": 1}] * 4
    assert not d._contrast(values, "L")["supported"]
    values[0] = [{"L": 0.0799}] * 4
    values[79] = [{"L": 0.08}] * 4
    assert not d._contrast(values, "L")["supported"]


def _result(direct=False, transport=False, logits=False, natural=False, local=0, maximum=1):
    pool = {}
    for norm in ("natural", "matched"):
        pool[norm] = {
            k: {
                "D": {"supported": direct},
                "T": {"supported": transport},
                "L": {"supported": natural if norm == "natural" else logits},
                "max_centered": maximum,
            }
            for k in ("0", "1", "both")
        }
    return {"cells": {"far/1": {"local_obstacles": local}}, "substitutions": {"pooled": pool}}


@pytest.mark.parametrize(
    "spec,label",
    [
        ({"maximum": 0.001}, "negligible_response"),
        ({"logits": True, "local": 64}, "local_competition"),
        ({"logits": True, "local": 63}, "other_rivals"),
        ({"natural": True, "transport": True}, "norm_dependence"),
        ({"transport": True}, "normalization"),
        ({"direct": True}, "downstream_cancellation"),
        ({"maximum": 0.00101}, "inspect_orientation"),
    ],
)
def test_priority_and_control(spec, label):
    results = {a: {"S": _result(**spec)} for a in d._PRIMARY}
    results["M0"] = {"native": _result(logits=True, natural=True)}
    assert d.decide(results)["decision"] == label
    results["M0"] = {"native": _result(logits=True)}
    assert d.decide(results)["decision"] == "stop_control"


def test_disagreement_and_skipped_edits():
    results = {
        "C2-0": {"S": _result(logits=True)},
        "Q4-0": {"S": _result()},
        "M0": {"native": _result(natural=True, logits=True)},
    }
    assert d.decide(results)["decision"] == "unresolved"
    with pytest.raises(ValueError, match="incomplete"):
        d._edits([{}])
    with pytest.raises(ValueError, match="128 histories"):
        d.summarize("M0", [])


def _inputs():
    old = job.width.decoder.previous
    groups = {}
    for split, lag in (("near", 4), ("far", 192)):
        for n in (1, 4, 16):
            writes = {j: (j, 255 - j) for j in range(n)}
            groups[f"{split}/{n}"] = [
                Case(f"{split}-{n}", _events(512, writes, {n - 1 + lag: n - 1}, split))
            ]
    models = {a: CGModel(a).eval() for a in old.MEMORY}
    scales = {a: [90.0, 86.0] for a in d._PRIMARY}
    records, refs = {}, {}
    for arm, m in models.items():
        state = old._state_hash(m)
        records[arm] = {"initial_state_sha256": state, "state_sha256": state}
        if arm in job.width.ARMS:
            refs[arm] = []
            for cell, cases in groups.items():
                (row,) = old.replay.run_batch(m, cases, scales.get(arm))
                refs[arm].append({**row, "cell": cell})
    return models, models, records, groups, scales, refs


def test_all_modes_and_receipts(tmp_path, monkeypatch):
    inputs = _inputs()
    monkeypatch.setattr(job.width, "_inputs", lambda *a: inputs)
    monkeypatch.setattr(job.evidence, "verify", lambda *a: {})
    monkeypatch.setattr(job.at_shift, "source", lambda: "test")
    monkeypatch.setattr(d, "_COUNT", 1)
    folders = [tmp_path / p for p in ("root", "prior", "decoder", "width")]
    for folder in folders:
        folder.mkdir()
        with pytest.raises(ValueError, match="separate"):
            job.run(*folders, folder / "nested")
    out = tmp_path / "alignment"
    report = job.run(*folders, out)
    assert report == json.loads((out / "report.json").read_bytes())
    assert report["training_positions"] == 0 and report["decision"]["training_closed"]
    for arm, t in report["arms"].items():
        rec = t["receipt"]
        rows_file = out / rec["file"]
        assert job.file_hash(rows_file) == rec["sha256"]
        rows = [json.loads(line) for line in rows_file.read_text().splitlines()]
        assert len(rows) == rec["rows"] == 6
        assert t["summary"] == d.summarize(arm, rows)
        for row in rows:
            for data in row["modes"].values():
                assert ("swaps" in data) == (row["cell"] == "far/1")
                assert data["trace"]["paths"]["00"]["blocks"]["0"]["cosine"] is None
        ref = inputs[-1][arm][0]
        ref["scores"]["native"]["margin"] += 0.1
        with pytest.raises(ValueError, match="prior score"):
            job._check_prior(rows[0], ref)
    with pytest.raises(FileExistsError):
        job.run(*folders, out)
    with pytest.raises(ValueError, match="prior score"):
        job.run(*folders, tmp_path / "bad")
    assert (tmp_path / "bad/stopped.json").is_file() and not (tmp_path / "bad/report.json").exists()
