"""Synthetic CPU fixtures only. Do not draw the registered dev panel."""

import json
import time
from argparse import Namespace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from safetensors.torch import load_file
from test_adapter_stage2 import setup_tiny, tiny

from slrn.adapter.p3_load.inputs import metadata
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2.bridge import panel, score
from slrn.adapter.stage2.inputs import teacher
from slrn.adapter.stage2.metrics import CONTROLS
from slrn.adapter.stage2_fresh.protocol import RATIO
from slrn.adapter.stage2_h2.bridge import Relative, rate
from slrn.adapter.stage2_h2.protocol import SIDES
from slrn.adapter.stage2_intermediate import experiment as ex
from slrn.adapter.stage2_intermediate import metrics
from slrn.adapter.stage2_intermediate.protocol import PLAN
from slrn.adapter.stage2_intermediate.runner import execute
from slrn.adapter.stage2_intermediate.trace import summarize
from slrn.adapter.stage2_trace.protocol import SPACE


def test_tiny_end_to_end(tmp_path, monkeypatch):
    model, head, probes, kv = setup_tiny()
    cases, writers = tiny("train", 32)
    ids = torch.arange(20, 532)
    ids[ids == SPACE] = 550
    d = metadata(cases, ids)
    d.update(
        gold=d["values"][d["y"]],
        new_gold=d["values"][d["edited"]],
        donor=d["index"][np.arange(len(cases)) ^ 1],
    )
    targets = torch.cat([teacher(model, cases[i : i + 16]) for i in (0, 16)])
    monkeypatch.setattr(
        ex, "TEACHER", sha256(targets.view(torch.uint8).numpy().tobytes()).hexdigest()
    )
    monkeypatch.setattr(ex, "N", 2)
    monkeypatch.setattr(ex, "COUNT", 32)
    refs = {"H": Relative(model, RATIO).eval().requires_grad_(False), "KV": kv}
    sets = {"train": (cases, writers), "dev": (cases, writers)}
    (tmp_path / "H.jsonl").write_text("synthetic")
    log = Progress(tmp_path)
    r = ex.run(model, head, probes, refs, sets, d, tmp_path, log, time.monotonic() + 600)
    assert r["frozen"] and r["bypass"] and r["updates"] == 512 and r["slot_hits"] == 256
    assert len(r["bounds"]) == 32 and r["decision"] == "stop_for_review"
    assert all(sha(tmp_path / k) == v for k, v in r["files"].items())
    assert json.loads(json.dumps(r, allow_nan=False)) == r
    with np.load(tmp_path / "scores.npz", allow_pickle=False) as f:
        scores = dict(f)
    with np.load(tmp_path / "trace.npz", allow_pickle=False) as f:
        traces = dict(f)
    assert summarize(traces, scores) == r["propagation"]
    assert len(r["propagation"]) == 48
    assert metrics.recount(scores)["bounds"] == r["bounds"]
    readers = refs.copy()
    for arm in metrics.FITS:
        rows = list(map(json.loads, (tmp_path / (arm + ".jsonl")).read_text().splitlines()))
        assert len(rows) == 256
        for i, v in enumerate(rows):
            assert v["step"] == i + 1 and v["lr"] == rate("C", i) and v["gradient"] > 0
            assert (v["alignment"] > 0) == (arm == "L-D")
            assert v["total"] == pytest.approx(v["ce"] + v["alignment"])
        readers[arm] = Relative(model, RATIO)
        readers[arm].load_state_dict(load_file(tmp_path / (arm + ".safetensors")))
    assert not torch.equal(readers["L"].weight, readers["L-D"].weight)
    bank = panel(model, head, probes, cases, writers, True, log)
    for arm, bridge in readers.items():
        for side in SIDES:
            y = torch.tensor(d["new_gold" if side == "edited" else "gold"])
            ref = score(model, bank, "B" if arm in metrics.FITS else "A", bridge, side, y)
            for k, x in ref.items():
                np.testing.assert_array_equal(x, scores[f"{arm}/{side}/{k}"])
    traces["L/edited/27/raw/delta_vs_space"][0, 0] += 1
    with pytest.raises(ValueError, match="unpaired"):
        summarize(traces, scores)


def test_family_independent():
    rng = np.random.default_rng(77)
    hits = {
        (a, s): rng.random((32, 8)) < 0.5 for a in metrics.READERS for s in ("original", *CONTROLS)
    }
    strict = {a: rng.random(32) < 0.5 for a in metrics.READERS}
    bounds, detail = metrics.paired(hits, strict)
    idx = np.random.default_rng(92).integers(0, 16, (100000, 16), dtype=np.int32)
    assert len(bounds) == 32
    for name, row in bounds.items():
        a, b, measure = name.split("/")
        upper = b != "within" and measure in CONTROLS
        if b == "within":
            x, y = hits[a, "original"], hits[a, measure]
        elif measure == "strict":
            x, y = strict[a], strict[b]
        else:
            side = "original" if measure == "clean" else measure
            x, y = hits[a, side], hits[b, side]
        diff = (x.astype(float) - y).reshape(16, -1).mean(1)
        z = np.quantile(diff[idx].mean(1), 1 - 0.05 / 32 if upper else 0.05 / 32)
        threshold = 0.01 if upper else (-0.10 if measure == "strict" else -0.05) if b == "H" else 0
        assert row["effect"] == diff.mean() and row["bound"] == z and row["threshold"] == threshold
        assert row["passed"] == (z < threshold if upper else z > threshold)
    for k, data in (("clean", {a: hits[a, "original"] for a in metrics.FITS}), ("strict", strict)):
        diff = (data["L-D"].astype(float) - data["L"]).reshape(16, -1).mean(1)
        assert detail[k]["ci95"] == np.quantile(diff[idx].mean(1), [0.025, 0.975]).tolist()


def test_gates_and_collateral(monkeypatch):
    monkeypatch.setattr(metrics, "DRAWS", 4000)
    n = 64
    g = np.ones((n, 8), dtype=int)
    h = g.copy()
    h[:, 3] = 2
    slot = np.tile(np.arange(8), (n, 1))
    d = {
        "gold": g,
        "new_gold": h,
        "target": slot,
        "selected": slot,
        "index": np.arange(n),
        "donor": np.arange(n) ^ 1,
        "change": np.full(n, 3),
    }
    for arm in metrics.READERS:
        for side in SIDES:
            prefix = f"{arm}/{side}/"
            pred = (h if side == "edited" else g).copy()
            if arm == "KV":
                pred[::2, 3] = 0
            if side in CONTROLS:
                pred.fill(0)
            d[prefix + "top"] = pred
            for field in ("ce", "vs_space", "vs_rival", "realized"):
                d[prefix + field] = np.full_like(g, 2 if arm == "KV" else 1)
    result = metrics.recount(d)
    assert result["qualified"] == {"L": True, "L-D": True}
    assert result["interpretation"] == "review_propagation_and_cost"
    d["L/edited/top"][0, 6] = 0
    z = metrics.recount(d)
    assert z["qualified"]["L"] and "L/H/common_losses" in z["review_flags"]
    assert z["common"]["L/H"]["later"]["lost"]["L"] == 1
    d["L/edited/top"][0, 0] = 0
    assert metrics.recount(d)["qualified"] == {"L": False, "L-D": True}
    d["L-D/original/ce"][:] = 2
    assert metrics.recount(d)["interpretation"] == "propose_native_attention"
    d["L-D/original/ce"][:] = 1
    # Clustered gains clear the point threshold (2/512), but the upper bound exceeds 1%.
    d["L-D/wrong/top"][0, :2] = 1
    z = metrics.recount(d)
    gate = z["bounds"]["L-D/KV/wrong"]
    assert gate["effect"] == 2 / 512 and gate["bound"] > 0.01
    assert z["interpretation"] == "uncertain"
    d["H/zero/top"][:] = 1
    assert metrics.recount(d)["interpretation"] == "reference_failure"
    with pytest.raises(ValueError, match="pair"):
        metrics.recount({**d, "donor": d["index"]})
    with pytest.raises(ValueError, match="slot"):
        metrics.recount({**d, "selected": slot[:, ::-1]})


def test_budget_and_receipt_failures(tmp_path):
    assert sha(Path(__file__).parents[1] / "docs/adapter-stage2-intermediate.md") == PLAN
    z = ex.budget(1, 2, 0.1, 0.25, 600)
    assert z["admitted"] and z["with_margin_s"] == pytest.approx(1.25 * (63 + 62 + 51.2 + 8 + 30))
    assert not ex.budget(1, 2, 0.1, 0.25, z["with_margin_s"] - 0.01)["admitted"]
    assert ex.budget(1, 2, 0.1, 0.25, 600, 272)["costs"]["training"] == 24
    root = tmp_path / "input"
    root.mkdir()
    args = Namespace(fresh=root, h2=root, out=root / "nested")
    with pytest.raises(ValueError, match="outside inputs"):
        execute(args)
    (root / "report.json").write_text("{}")
    args.out = tmp_path / "run"
    with pytest.raises(ValueError, match="worker rc"):
        execute(args)
    assert (args.out / "interrupted.json").exists() and not (args.out / "report.json").exists()
    with pytest.raises(FileExistsError):
        execute(args)
