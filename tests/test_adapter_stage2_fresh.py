"""Synthetic fixtures only. Do not generate the fresh evaluation in tests."""

import json
import time
from argparse import Namespace
from dataclasses import replace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from test_adapter_stage2 import setup_tiny, tiny

from slrn.adapter.p3_load.inputs import metadata
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2.bridge import new_bridge, panel, score
from slrn.adapter.stage2.metrics import CONTROLS
from slrn.adapter.stage2_fresh.experiment import budget, run
from slrn.adapter.stage2_fresh.inputs import check, keyset
from slrn.adapter.stage2_fresh.metrics import bounds, recount
from slrn.adapter.stage2_fresh.protocol import READERS
from slrn.adapter.stage2_fresh.runner import execute
from slrn.adapter.stage2_h2.bridge import Relative
from slrn.adapter.stage2_h2.protocol import SIDES
from slrn.adapter.stage2_trace.protocol import SPACE


def test_disjoint_order_independent():
    (a, b), _ = tiny("train", 2)
    dup = replace(a.history, keys=a.history.keys[::-1])
    assert keyset(dup) == keyset(a.history)
    assert check([a.history], {keyset(b.history)})
    with pytest.raises(ValueError, match="overlap"):
        check([dup], {keyset(a.history)})
    with pytest.raises(ValueError, match="overlap"):
        check([dup, a.history], set())


def test_independent_bootstrap():
    rng = np.random.default_rng(42)
    hits = {(a, s): rng.random((32, 8)) < 0.5 for a in READERS for s in ("original", *CONTROLS)}
    strict = {a: rng.random(32) < 0.5 for a in READERS}
    result = bounds(hits, strict)
    assert len(result) == 12
    idx = np.random.default_rng(89).integers(0, 16, (100000, 16), dtype=np.int32)
    for k, item in result.items():
        a, s = k.split("/")
        if s == "strict":
            x, y = strict["FC256"], strict[a]
        else:
            x, y = hits["FC256", s], hits[a, s]
        paired = (x.astype(float) - y).reshape(16, -1).mean(1)
        probability = 1 - 0.05 / 12 if s in CONTROLS else 0.05 / 12
        z = np.quantile(paired[idx].mean(1), probability)
        assert item["bound"] == z and item["effect"] == paired.mean()
        assert item["passed"] == (z < 0.01 if s in CONTROLS else z > 0)


def test_control_gates_and_later_losses():
    n = 16
    g = np.ones((n, 8), dtype=int)
    new = g.copy()
    new[:, 3] = 2
    slot = np.tile(np.arange(8), (n, 1))
    d = {
        "gold": g,
        "new_gold": new,
        "target": slot,
        "selected": slot,
        "index": np.arange(n),
        "donor": np.arange(n) ^ 1,
        "change": np.full(n, 3),
    }
    for a in READERS:
        for side in SIDES:
            key = f"{a}/{side}/"
            pred = (new if side == "edited" else g).copy()
            if a != "FC256":
                pred[::2, 3] = 0
            if side in CONTROLS:
                pred.fill(0)
            d[key + "top"] = pred
            for f in ("ce", "vs_space", "vs_rival", "realized"):
                d[key + f] = np.full_like(g, 1 if a == "FC256" else 2)
    assert recount(d)["passed"]
    d["FC256/edited/top"][0, 6] = 0
    z = recount(d)
    assert z["passed"] and z["common_later"]["KV"]["lost"]["FC256"] == 1
    assert "KV/common_losses" in z["review_flags"]
    d["FC256/edited/top"][1, 1] = 0
    assert not recount(d)["passed"]
    d["FC256/edited/top"][1, 1] = 1
    d["FC256/wrong/top"][:, 4] = 1
    assert not recount(d)["bounds"]["KV/wrong"]["passed"]
    d["FC256/wrong/top"][:, 4] = 0
    d["FC256/original/ce"][:] = 2
    assert not recount(d)["passed"]
    with pytest.raises(ValueError, match="slot"):
        recount({**d, "selected": slot[::-1, ::-1]})
    with pytest.raises(ValueError, match="pair"):
        recount({**d, "donor": d["index"]})


@torch.no_grad()
def test_tiny_full_pass(tmp_path):
    model, head, probes, kv = setup_tiny()
    cases, writers = tiny("train", 512)
    ids = torch.arange(20, 532)
    ids[ids == SPACE] = 550
    d = metadata(cases, ids)
    d.update(
        gold=d["values"][d["y"]],
        new_gold=d["values"][d["edited"]],
        donor=d["index"][np.arange(512) ^ 1],
    )
    readers = {"FC256": Relative(model, 0.25), "NC256": new_bridge(model, 1.7), "KV": kv}
    for b in readers.values():
        b.eval().requires_grad_(False)
    log = Progress(tmp_path)
    r = run(model, head, probes, readers, cases, writers, d, tmp_path, log, time.monotonic() + 600)
    assert r["frozen"] and not r["updates"] and r["batches"] == 32 and r["slot_hits"] == 4096
    assert len(r["bounds"]) == 12 and r["decision"] == "stop_for_review"
    assert all(sha(tmp_path / k) == v for k, v in r["files"].items())
    assert json.loads(json.dumps(r, allow_nan=False)) == r
    events = list(map(json.loads, (tmp_path / "progress.jsonl").read_text().splitlines()))
    assert [
        i["batch"] for i in events if i["phase"] == "evaluate" and i["event"] == "done"
    ] == list(range(32))
    with np.load(tmp_path / "scores.npz", allow_pickle=False) as archive:
        data = dict(archive)
    assert recount(data)["bounds"] == r["bounds"]
    # Independently score the first two consecutive batches with the
    # original Stage 2 scorer, including cross-history substitution.
    bank = panel(model, head, probes, cases[:32], writers[:32], True, log)
    for a, b in readers.items():
        for side in SIDES:
            gold = torch.tensor(d["new_gold" if side == "edited" else "gold"][:32])
            ref = score(model, bank, "A", b, side, gold)
            for k, arr in ref.items():
                np.testing.assert_array_equal(arr, data[f"{a}/{side}/{k}"][:32])


def test_worker_and_cost_guards(tmp_path):
    assert budget(2, 115)["admitted"] and not budget(2, 114.99)["admitted"]
    root = tmp_path / "input"
    root.mkdir()
    args = Namespace(stage2=root, trace=root, swap=root, h2=root, out=root / "nested")
    with pytest.raises(ValueError, match="outside inputs"):
        execute(args)
    (root / "report.json").write_text("{}")
    args.out = tmp_path / "fresh"
    with pytest.raises(ValueError, match="worker rc"):
        execute(args)
    assert (args.out / "interrupted.json").exists() and not (args.out / "report.json").exists()
    with pytest.raises(FileExistsError):
        execute(args)
