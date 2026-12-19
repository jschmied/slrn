"""End-to-end CPU fixtures for the query-conditioned review. No fits or original rows."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from data.manifests import Case
from data.synthetic import _events
from eval import cg_width as job
from eval import cg_width_replay as replay
from slrn.cg_k_v2 import CGModel


def _cases():
    groups = {}
    for split, lags in (("near", (1, 31)), ("far", (128, 255))):
        for n in (1, 4, 16):
            cell = f"{split}/{n}"
            groups[cell] = []
            for i, lag in enumerate(lags):
                writes = {j: (j + i, (3 * j + i) % 256) for j in range(n)}
                w = n - 1 if not i else 0
                if i and n > 1:
                    writes[n - 1] = (n, writes[0][1])
                groups[cell].append(Case(f"{cell}-{i}", _events(512, writes, {w + lag: w}, split)))
    return groups


def test_strict_ranks_first_loss_and_recovery():
    x = torch.zeros(1, 2, len(replay.CG), 256, dtype=torch.float64)
    x[:, :, :, 3] = 0.5
    y = x.clone()
    x[0, 0, 1, 7] = 0.75
    x[0, 1, 1, 7] = 0.25
    x[0, :, 3, :] = 1
    (view,) = replay._views(x, y, replay.CG, torch.tensor([3]))
    assert view["b0"]["first_loss"] == "x"
    assert view["b1"]["first_loss"] == "A"
    assert view["combined"]["first_loss"] == "x"
    stage = view["combined"]["intact"]
    assert stage["x"] == {"rank": 2, "hit": False, "gap": 0}
    assert stage["A"]["rank"] == 256 and stage["BA"]["hit"]
    assert view["combined"]["target_only"]["x"]["rank"] == 1


def test_private_fields_are_unavailable():
    sample = _cases()["far/4"][0].sample
    public = {k: v[None] for k, v in sample.public().items()}
    m = CGModel("C2-0").eval()
    plans = replay.templates.prepare(m)
    with torch.inference_mode():
        a, _, _ = replay._public(m, plans, public, [2, 3], replay.CG)
        sample = replace(sample, targets=torch.zeros_like(sample.targets), queries=(), split="near")
        b, _, _ = replay._public(
            m, plans, {k: v[None] for k, v in sample.public().items()}, [2, 3], replay.CG
        )
        assert torch.equal(a, b)
        with pytest.raises(ValueError, match="public"):
            replay._public(m, plans, {**public, "targets": sample.targets}, [2, 3], replay.CG)


def test_driver_and_scores(tmp_path, monkeypatch):
    prior = job.decoder.previous
    monkeypatch.setattr(job.decision, "_COUNT", 2)
    monkeypatch.setattr(job.at_shift, "source", lambda: "test")
    groups = _cases()
    models = {a: CGModel(a).eval() for a in prior.MEMORY}
    records = {}
    scales = {a: [90.0, 86.0] for a in job.decoder.PRIMARY}
    refs = {}
    for a, m in models.items():
        state = prior._state_hash(m)
        records[a] = {"state_sha256": state, "initial_state_sha256": state}
        if a in job.ARMS:
            refs[a] = []
            for cell, cases in groups.items():
                rows = prior.replay.run_batch(m, cases, scales.get(a))
                refs[a].extend({**row, "cell": cell} for row in rows)
    monkeypatch.setattr(job, "_inputs", lambda *a: (models, models, records, groups, scales, refs))
    folders = [tmp_path / p for p in ("v2", "path", "decoder")]
    for folder in folders:
        folder.mkdir()
    out = tmp_path / "review"
    report = job.run(*folders, out)
    assert report == json.loads((out / "report.json").read_bytes())
    assert report["training_positions"] == 0 and set(report["arms"]) == set(job.ARMS)
    for arm, data in report["arms"].items():
        rec = data["scores"]
        path = out / rec["file"]
        assert job.file_hash(path) == rec["sha256"]
        raw = np.fromfile(path, dtype=rec["dtype"]).reshape(rec["shape"])
        jsonl = out / data["receipt"]["file"]
        assert job.file_hash(jsonl) == data["receipt"]["sha256"]
        rows = [json.loads(line) for line in jsonl.read_text().splitlines()]
        assert len(rows) == len(raw) == 12
        assert data["summary"] == job.decision.summarize(arm, rows)
        for sample, row in zip(raw, rows, strict=True):
            target = row["target"]
            for i, mode in enumerate(rec["modes"]):
                for j, stage in enumerate(rec["stages"]):
                    scores = sample[i, :, j].mean(0)
                    rival = np.delete(scores, target)
                    observed = row["views"]["combined"][mode][stage]
                    assert observed["rank"] == 1 + int((rival >= scores[target]).sum())
                    assert observed["gap"] == pytest.approx(scores[target] - max(rival))
        assert rows[-1]["duplicates"] and rows[-1]["load"] == 16
    with pytest.raises(FileExistsError):
        job.run(*folders, out)
    refs["C2-0"][0]["scores"]["S"]["nll"] += 1
    with pytest.raises(ValueError, match="unmatched prior"):
        job.run(*folders, tmp_path / "bad")
    assert (tmp_path / "bad/stopped.json").is_file() and not (tmp_path / "bad/report.json").exists()


def test_refuse_nested_or_missing_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(job.at_shift, "source", lambda: "test")
    folders = [tmp_path / p for p in ("v2", "path", "decoder")]
    for folder in folders:
        folder.mkdir()
    for folder in folders:
        with pytest.raises(ValueError, match="separate"):
            job.run(*folders, folder / "nested")
    out = tmp_path / "new"
    with pytest.raises(FileNotFoundError):
        job.run(*folders, out)
    assert (out / "stopped.json").is_file() and not (out / "report.json").exists()
