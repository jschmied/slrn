"""Frozen replay, exact slot controls, lenses, strata and failure behavior."""

import json
import time
from argparse import Namespace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from test_adapter_stage2 import setup_tiny, tiny

from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2.bridge import new_bridge, panel, score
from slrn.adapter.stage2.metrics import ARMS
from slrn.adapter.stage2_trace.capture import compare, project, replay
from slrn.adapter.stage2_trace.experiment import cost, run
from slrn.adapter.stage2_trace.metrics import diagnose, recount
from slrn.adapter.stage2_trace.protocol import SPACE, groups
from slrn.adapter.stage2_trace.runner import execute


def test_rival_tie_and_space():
    logits = torch.zeros(2, 300)
    logits[:, [15, 16, 17, SPACE]] = torch.tensor([[5.0, 2.0, 2.0, 5.0], [1.0, 2.0, 3.0, 4.0]])
    m = project(logits, torch.tensor([15, 16]), torch.tensor([15, 16, 17]))
    assert m["top"].tolist() == [15, SPACE] and m["rival_id"].tolist() == [16, 17]
    assert m["vs_space"].tolist() == [0.0, -2.0] and m["vs_rival"].tolist() == [3.0, -1.0]
    with pytest.raises(ValueError, match="gold"):
        project(logits, torch.tensor([1, 1]), torch.tensor([15, 16, 17]))


def test_independent_value_gather():
    k = torch.eye(16)[None]
    q = k[:, :8]
    slots = torch.arange(8)[None]
    v = k * 1.001
    u = v[:, :8].bfloat16().float()
    old = {key: slots.numpy() for key in ["target", "selected"]}
    signals, d = compare(k, q, v, u, slots, old)
    assert torch.equal(signals["source"], v[:, :8]) and d["relative_l2"].min() > 0
    with pytest.raises(ValueError, match="value mismatch"):
        compare(k, q, v, u.roll(1, 1), slots, old)
    with pytest.raises(ValueError, match="slot"):
        compare(k, q, v, u, slots.flip(1), old)


def test_locked_groups_and_transitions():
    d = {"gold": np.ones(4, dtype=int), "values": np.array([1, 2])}
    for arm, hit in zip(
        ARMS, ([1, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 0], [0, 0, 1, 0]), strict=True
    ):
        d[arm + "/64/top"] = np.array(hit)
    assert np.array_equal(np.stack(list(groups(d).values())), np.eye(4, dtype=bool))
    for k, joint in [
        ("clean/26/lens", [0] * 4),
        ("stored/C/26/lens", [1, 1, 1, 0]),
        ("stored/C/27/lens", [0, 0, 1, 1]),
        ("stored/C/28/lens", [1, 0, 0, 1]),
        ("stored/C/28/raw", [1] * 4),
        ("stored/C/output", [1, 0, 0, 1]),
    ]:
        d[k + "/vs_space"] = np.array(joint) * 2 - 1
        d[k + "/vs_rival"] = np.ones(4)
    d["stored/C/output/top"] = np.array([7, SPACE, SPACE, 7])
    d["source/C/output/top"] = np.array([1, 1, 1, 7])
    r = diagnose(d, "C", np.ones(4, dtype=bool))
    assert r["on_misses"]["first_loss_27"] == 2
    assert r["on_misses"]["regained_by_28"] == 1
    assert r["on_misses"]["first_loss_28"] == 1
    assert r["on_misses"]["absent_at_injection"] == 1
    assert r["majority"] == ["unrounded_rescue"]


@torch.no_grad()
def test_frozen_two_batch_replay(tmp_path):
    model, head, probes, ref = setup_tiny()
    cases, writers = tiny("dev", 32)
    log = Progress(tmp_path)
    values = torch.arange(20, 532)
    values[values == SPACE] = 550
    gold = values[torch.tensor([c.row.targets for c in cases])]
    dev = panel(model, head, probes, cases, writers, True, log)
    old = {
        "gold": gold.numpy(),
        "values": values.numpy(),
        "selected": dev.selected["own"].numpy(),
        "target": np.array([c.history.queries for c in cases]),
        "index": np.arange(32),
    }
    bridges = {"KV": ref}
    for i, arm in enumerate("ABC", 2):
        bridges[arm] = new_bridge(model, float(i)).eval().requires_grad_(False)
    for a, b in bridges.items():
        for key, side in [("64", "original"), ("zero", "zero")]:
            for field, array in score(model, dev, a, b, side, gold).items():
                old[f"{a}/{key}/{field}"] = array
    result = run(
        model, head, bridges, probes, cases, writers, old, tmp_path, log, time.monotonic() + 600
    )
    assert result["batches"] == 2 and result["questions"] == 256
    assert result["frozen"] and result["updates"] == 0 and result["replayed"]
    assert all(sha(tmp_path / k) == v for k, v in result["files"].items())
    assert json.loads((tmp_path / "preflight.json").read_text())["admitted"]
    with np.load(tmp_path / "trace.npz", allow_pickle=False) as archive:
        data = dict(archive)
    assert recount(data) == result["strata"]
    assert data["stored/KV/output/top"].shape == (32, 8)
    data["stored/A/output/ce"][0, 0] += 1
    with pytest.raises(ValueError, match="replay"):
        replay(data, old, slice(None))


def test_guards(tmp_path):
    assert cost(1, 49, 16)["admitted"] and not cost(1, 48, 16)["admitted"]
    root = tmp_path / "screen"
    root.mkdir()
    args = Namespace(stage2=root, out=root / "nested")
    with pytest.raises(ValueError, match="outside inputs"):
        execute(args)
    (root / "report.json").write_text("{}")
    args.out = tmp_path / "fresh"
    with pytest.raises(ValueError, match="worker rc"):
        execute(args)
    assert (args.out / "interrupted.json").exists() and not (args.out / "report.json").exists()
    with pytest.raises(FileExistsError):
        execute(args)
