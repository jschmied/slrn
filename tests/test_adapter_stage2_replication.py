"""Synthetic CPU fixtures only. Do not draw the registered dev panel."""

import json
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from test_adapter_stage2 import setup_tiny, tiny

from slrn.adapter.p3_load.inputs import metadata
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2.bridge import panel, score
from slrn.adapter.stage2.metrics import CONTROLS
from slrn.adapter.stage2_fresh.protocol import RATIO
from slrn.adapter.stage2_h2.bridge import Relative
from slrn.adapter.stage2_h2.protocol import SIDES
from slrn.adapter.stage2_intermediate.trace import summarize
from slrn.adapter.stage2_replication import experiment as ex
from slrn.adapter.stage2_replication import metrics
from slrn.adapter.stage2_replication.protocol import PLAN
from slrn.adapter.stage2_replication.runner import execute
from slrn.adapter.stage2_trace.protocol import SPACE


def test_tiny_end_to_end(tmp_path):
    model, head, probes, kv = setup_tiny()
    cases, writers = tiny("train", 512)
    ids = torch.arange(20, 532)
    ids[ids == SPACE] = 550
    d = metadata(cases, ids)
    d.update(
        gold=d["values"][d["y"]],
        new_gold=d["values"][d["edited"]],
        donor=d["index"][np.arange(len(cases)) ^ 1],
    )

    readers = {a: Relative(model, RATIO).eval().requires_grad_(False) for a in ("L", "L-D", "H")}
    readers["KV"] = kv
    log = Progress(tmp_path)
    r = ex.run(
        model, head, probes, readers, cases, writers, d, tmp_path, log, time.monotonic() + 600
    )
    assert r["frozen"] and r["bypass"] and not r["updates"] and not r["teacher_calls"]
    assert r["batches"] == 32 and r["slot_hits"] == 4096 and len(r["bounds"]) == 32
    assert all(sha(tmp_path / k) == v for k, v in r["files"].items())
    assert json.loads(json.dumps(r, allow_nan=False)) == r
    with np.load(tmp_path / "scores.npz", allow_pickle=False) as f:
        scores = dict(f)
    with np.load(tmp_path / "trace.npz", allow_pickle=False) as f:
        traces = dict(f)
    assert summarize(traces, scores) == r["propagation"]
    assert metrics.recount(scores)["bounds"] == r["bounds"]
    events = list(map(json.loads, (tmp_path / "progress.jsonl").read_text().splitlines()))
    measured = [v for v in events if v["phase"] == "evaluate" and v["event"] == "done"]
    assert [v["batch"] for v in measured] == list(range(32))
    pre = json.loads((tmp_path / "preflight.json").read_text())
    assert pre["admitted"] and pre["first_batch_s"] == measured[0]["seconds"]
    gap = r["lens_gaps"]["L/vs_rival"]

    def direct(i):
        return (
            traces[f"L/original/{i}/lens/vs_rival"].astype(float)
            - traces[f"L/shuffled/{i}/lens/vs_rival"]
        )

    assert gap["by_block"] == [direct(i).mean() for i in [26, 27, 28]]
    pairs = (direct(28) - direct(26)).reshape(256, 16).mean(1)
    rng = np.random.default_rng(95)
    boot = np.concatenate(
        [pairs[rng.integers(0, 256, (1000, 256), dtype=np.int32)].mean(1) for _ in range(100)]
    )
    assert gap["ci95"] == np.quantile(boot, [0.025, 0.975]).tolist()
    bank = panel(model, head, probes, cases[:32], writers[:32], True, log)
    for arm, bridge in readers.items():
        for side in SIDES:
            y = torch.tensor(d["new_gold" if side == "edited" else "gold"][:32])
            ref = score(model, bank, "B" if arm in metrics.FITS else "A", bridge, side, y)
            for k, x in ref.items():
                np.testing.assert_array_equal(x, scores[f"{arm}/{side}/{k}"][:32])


def test_family_independent():
    rng = np.random.default_rng(77)
    hits = {
        (a, s): rng.random((32, 8)) < 0.5 for a in metrics.READERS for s in ("original", *CONTROLS)
    }
    strict = {a: rng.random(32) < 0.5 for a in metrics.READERS}
    bounds, detail = metrics.paired(hits, strict)
    idx = np.random.default_rng(95).integers(0, 16, (100000, 16), dtype=np.int32)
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


def test_disposition():
    both = {"L": True, "L-D": True}
    neither = {"L": False, "L-D": False}
    secondary = {"L": False, "L-D": True}
    assert metrics.decision(False, both, neither) == "reference_failure"
    assert metrics.decision(True, both, both) == "propose_L_composition"
    assert metrics.decision(True, both, secondary) == "review_L-D_collateral_and_cost"
    assert metrics.decision(True, both, neither) == "insufficient_precision"
    assert metrics.decision(True, neither, neither) == "review_point_misses"


def test_guards(tmp_path):
    assert sha(Path(__file__).parents[1] / "docs/adapter-stage2-replication.md") == PLAN
    assert ex.budget(2, 115)["admitted"] and not ex.budget(2, 114.99)["admitted"]
    root = tmp_path / "input"
    root.mkdir()
    args = Namespace(intermediate=root, fresh=root, h2=root, out=root / "nested")
    with pytest.raises(ValueError, match="outside inputs"):
        execute(args)
    (root / "report.json").write_text("{}")
    args.out = tmp_path / "run"
    with pytest.raises(ValueError, match="worker rc"):
        execute(args)
    assert (args.out / "interrupted.json").exists() and not (args.out / "report.json").exists()
    with pytest.raises(FileExistsError):
        execute(args)
