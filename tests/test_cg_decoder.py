"""Small CPU probes and custody failures. No original checkpoints required."""

import json
from copy import deepcopy

import pytest
import torch

from data.manifests import Case
from data.synthetic import _events
from eval import cg_decoder as job
from eval import cg_decoder_geometry as geo
from slrn.cg_k_v2 import CGModel


def test_fixed_grid():
    keys = geo.key_pairs()
    assert len(keys) == 32 and all(len(k) == 2 for k in keys)
    ids = {x for pair in keys for x in pair}
    assert len(ids) == 64 and min(ids) > 1 and max(ids) < 4095
    assert keys == geo.key_pairs()
    refs = geo.bases()
    assert len(refs) == 4
    for a, b in zip(refs, geo.bases(), strict=True):
        assert torch.equal(a, b)
        torch.testing.assert_close(a.T @ a, torch.eye(64, dtype=torch.float64))


def test_cosine_both_directions_ties_and_worst_rival():
    x = torch.eye(4, dtype=torch.float64)
    y = x.clone()
    y[0] = y[1]
    a, b = geo.compare(torch.stack([x, y]))
    assert (a["hits"], a["ties"], a["worst_byte"]) == (2, 2, 0)
    assert (b["hits"], b["ties"], b["worst_byte"], b["rival"], b["collisions"]) == (3, 0, 0, 1, 1)
    for value in (0, float("nan")):
        y[0].fill_(value)
        with pytest.raises(ValueError, match="undefined"):
            geo.compare(torch.stack([x, y]))


@pytest.mark.parametrize("factor", ["W_read_a", "W_read_b"])
def test_rank_loss_stops(factor):
    m = CGModel("C2-0").blocks[0].memory
    with torch.no_grad():
        w = getattr(m, factor).weight
        (w if factor == "W_read_a" else w.T)[0].zero_()
    with pytest.raises(ValueError, match="rank failure"):
        geo.factors(m)


@pytest.mark.parametrize("arm", job.PRIMARY)
@torch.inference_mode()
def test_dictionary_against_native(arm, monkeypatch):
    model = CGModel(arm).eval()
    memory = model.blocks[1].memory
    matrices, stats = geo.factors(memory)
    a, b, v, p, inv = matrices
    assert stats["ranks"] == {"A": 32, "B": 32, "BA": 32}
    torch.testing.assert_close(p.T @ p, v.T @ v)
    torch.testing.assert_close(inv @ b @ a, a)
    keys = geo.key_pairs()[0]
    monkeypatch.setattr(geo, "key_pairs", lambda: [keys])
    result = geo.probe(model, 1, matrices, geo.bases())
    assert set(result) == {"16", "128", "192", "255"}
    row = result["192"][0]
    assert row["keys"] == keys
    assert row["accuracy"]["P"] == row["accuracy"]["V"]
    assert row["uniform_max_error"] < 1e-6 and row["recovery_max_error"] < 1e-10
    q = model.key(torch.tensor(keys).repeat_interleave(256))
    values = model.value(torch.arange(256).repeat(2))
    state = memory.write(q, values, torch.ones(512, dtype=torch.bool)) * geo._decay(memory, 192)
    x = memory.unprojected(
        state, q, q.new_zeros(512, 3), torch.zeros(512, dtype=torch.long)
    ).double()
    for stage, y in [("x", x), ("A", x @ a.T), ("BA", x @ a.T @ b.T)]:
        for actual, expected in zip(
            row["directions"][stage], geo.compare(y.reshape(2, 256, -1)), strict=True
        ):
            assert actual == pytest.approx(expected, abs=1e-12)


def test_refuse_mutation_and_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(job.at_shift, "source", lambda: "test")
    root, prior, out = (tmp_path / name for name in ("v2", "prior", "out"))
    root.mkdir()
    prior.mkdir()
    (prior / "report.json").write_text("{}")
    for folder in (root, prior):
        with pytest.raises(ValueError, match="separate"):
            job.run(root, prior, folder / "nested")
    with pytest.raises(ValueError, match="changed evidence"):
        job.run(root, prior, out)
    assert (out / "stopped.json").is_file() and not (out / "report.json").exists()
    with pytest.raises(FileExistsError):
        job.run(root, prior, out)


def test_two_stage_review(tmp_path, monkeypatch):
    """Use one case per cell and one real pair copied to fill the classification grid."""
    old = job.previous
    monkeypatch.setattr(job.at_shift, "source", lambda: "test")
    monkeypatch.setattr(old.decision, "_COUNT", 1)
    root, prior, out = (tmp_path / name for name in ("v2", "prior", "out"))
    root.mkdir()
    prior.mkdir()
    groups = {}
    for split, lag in (("near", 5), ("far", 192)):
        for n in (1, 4, 16):
            writes = {i: (i + 1, 200 - i) for i in range(n)}
            cell = f"{split}/{n}"
            groups[cell] = [Case(cell, _events(512, writes, {n - 1 + lag: n - 1}, split))]
    models = {arm: CGModel(arm).eval() for arm in old.MEMORY}
    medians = {arm: old.calibration(m) for arm, m in models.items()}
    scales = old._scales(medians)
    outcome = {"decision": "review_decoder_or_saturation", "flags": {"scale": True}}
    report = {
        "initial": {},
        "245": {},
        "training_positions": 0,
        "environment": job.at_shift.environment(),
        "signal_sha256": old.source.REPORT,
        "calibration_rms": medians,
        "scales": scales,
        "decision": outcome,
    }
    records, saved = {}, {}
    for arm, m in models.items():
        state = old._state_hash(m)
        records[arm] = {
            "initial_state_sha256": state,
            "state_sha256": state,
            "checkpoint_sha256": arm,
        }
        rows = []
        saved[arm] = {}
        if arm in job.PRIMARY:
            for cell, cases in groups.items():
                (row,) = old.replay.run_batch(m, cases, scales[arm])
                row["cell"] = cell
                saved[arm][cell] = {**row["scores"]["native"], "blocks": row["blocks"]}
                rows.append(row)
        for stage in ("initial", "245"):
            rec = job._save(prior / f"{arm}-{stage}.jsonl", rows)
            report[stage][arm] = {
                "state_sha256": state,
                "checkpoint_sha256": arm,
                "geometry": old.geometry.geometry(m) if arm in job.PRIMARY else None,
                "rows_file": rec["file"],
                "rows_sha256": rec["sha256"],
                "summary": {},
                "gradients": {},
            }
    job.write_json(prior / "report.json", report)
    monkeypatch.setattr(job, "REPORT", job.file_hash(prior / "report.json"))
    monkeypatch.setattr(old.decision, "decide", lambda *a: outcome)
    monkeypatch.setattr(old.source, "evidence", lambda root: ({}, {}))
    monkeypatch.setattr(old.source, "models", lambda *a: (models, deepcopy(models), records, {}))
    monkeypatch.setattr(old.source, "inputs", lambda *a: (groups, saved))
    real_probe = geo.probe
    keys = geo.key_pairs()[:1]
    monkeypatch.setattr(geo, "key_pairs", lambda: keys)
    monkeypatch.setattr(geo, "LAGS", (192,))
    monkeypatch.setattr(geo, "probe", lambda *a: {"192": real_probe(*a)["192"] * 32})
    result = job.run(root, prior, out)
    assert json.loads((out / "report.json").read_bytes()) == result
    assert result["training_positions"] == 0 and set(result["decision"]["arms"]) == set(job.PRIMARY)
    for arm in job.PRIMARY:
        rec = result["functional"][arm]["receipt"]
        assert rec["rows"] == 6 and job.file_hash(out / rec["file"]) == rec["sha256"]
    _, refs = job._prior(prior)
    arm = "Q4-0"
    polars = [geo.factors(block.memory)[0].polar for block in models[arm].blocks]
    refs[arm][0]["scores"]["S"]["nll"] += 0.1
    with pytest.raises(ValueError, match="unmatched CPU"):
        job._functional(
            models[arm], groups, scales[arm], polars, saved[arm], refs[arm], out / "bad.jsonl"
        )
    assert not (out / "bad.jsonl").exists()
    report["initial"]["Q4-0"]["geometry"] = []
    with pytest.raises(ValueError, match="dictionaries"):
        job._replicate(report, models, models, records)
    (prior / "D0-initial.jsonl").write_text("extra")
    with pytest.raises(ValueError, match="D0-initial"):
        job._prior(prior)
