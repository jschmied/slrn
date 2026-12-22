"""Audit direction, strength, site, controls and admission on a frozen small model."""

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

from slrn.adapter.direct_panel.sites import forward
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2.bridge import new_bridge, panel, score
from slrn.adapter.stage2_swap.experiment import run
from slrn.adapter.stage2_swap.intervene import replay, swap_delta
from slrn.adapter.stage2_swap.metrics import ROWS, comparisons, interpret, recount
from slrn.adapter.stage2_swap.protocol import CELLS, PROBES, SIDES
from slrn.adapter.stage2_swap.runner import execute
from slrn.adapter.stage2_trace.capture import trace
from slrn.adapter.stage2_trace.protocol import SPACE


def test_independent_per_query_scales():
    deltas = {
        "KV": torch.tensor([[0.0, 2.0], [3.0, 4.0]]),
        "A": torch.tensor([[3.0, 0.0], [0.0, -2.0]]),
        "B": torch.tensor([[-2.0, 0.0], [1.0, 0.0]]),
    }
    norms = {"H": torch.tensor([2.0, 4.0]), "L": torch.tensor([8.0, 1.0])}
    assert len(set(CELLS)) == 12
    for d, m, s in CELLS:
        change, ratio = swap_delta(deltas, norms, d, m, s)
        for i in range(2):
            expected = deltas[m][i].norm().item() / norms["H"][i].item()
            assert ratio[i].item() == pytest.approx(expected)
            unit = deltas[d][i] / deltas[d][i].norm()
            torch.testing.assert_close(change[i], unit * expected * norms[s][i])
        if d == m and s == "H":
            assert change is deltas[d]
    deltas["B"][0] = 0
    with pytest.raises(ValueError, match="invalid vector"):
        swap_delta(deltas, norms, "B", "KV", "L")


def test_fixed_cutoffs_and_flags():
    pairs = {k: {"net": 21} for k, _, _ in comparisons()}
    overall = {
        "n": 2048,
        "original_pairs": pairs,
        "bypass": {"hits": 0},
        "original": {r: {"hits": 123} for r in ROWS},
        "shuffled": {r: {"hits": 0} for r in ROWS},
    }
    assert interpret(overall)["site"] == "H" and not interpret(overall)["flags"]
    for s in ["KV", "A"]:
        pairs[f"direction/{s}/H"]["net"] = 513
        pairs[f"strength/{s}/H"]["net"] = 512
        pairs[f"site/B/{s}"]["net"] = -21
    z = interpret(overall)
    assert z["direction"] == "KV" and z["strength"] == "mixed" and z["specialization"]
    assert z["site"] == "mixed" and z["reversals"] == ["site"]
    pairs["site/B/KV"]["net"] = -20
    pairs["direction/A/H"]["net"] = 0
    overall["shuffled"]["A/A/H"] = {"hits": 124, "over_one_percent": 1}
    z = interpret(overall)
    assert not z["specialization"] and z["direction"] == "mixed"
    assert z["ties"] == ["direction/A/H"]
    assert z["flags"] == [
        "A/A/H/wrong_exceeds_bypass",
        "A/A/H/weak_clean",
        "shuffled/A/A/H/rounding",
    ]


@torch.no_grad()
def test_two_batch_independent_replay(tmp_path):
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
        "index": np.arange(len(cases)),
    }
    bridges = {"KV": ref}
    for i, arm in enumerate("ABC", 2):
        bridge = new_bridge(model, float(i)).eval().requires_grad_(False)
        bridge.weight.copy_(bridge.weight.roll(i, 0))
        bridges[arm] = bridge
    # Use the prior screen and trace code as independent native oracles.
    native = []
    for j, q in enumerate(dev.questions["L"]):
        sl = slice(16 * j, 16 * j + 16)
        native.append(
            trace(
                model,
                q,
                bridges,
                {"stored": dev.signals["original"][sl]},
                gold[sl].flatten(),
                values,
            )
        )
    for a, b in bridges.items():
        for key, side in [("64", "original"), ("zero", "zero"), ("shuffled", "shuffled")]:
            for f, array in score(model, dev, a, b, side, gold).items():
                old[f"{a}/{key}/{f}"] = array
        for f in PROBES:
            old[f"{a}/trace/{f}"] = np.concatenate([x[f"stored/{a}/output/{f}"] for x in native])
    result = run(
        model, head, bridges, probes, cases, writers, old, tmp_path, log, time.monotonic() + 600
    )
    assert result["batches"] == len(cases) // 16 and result["questions"] == 8 * len(cases)
    assert result["replayed"] and result["frozen"] and not result["updates"]
    assert all(sha(tmp_path / k) == v for k, v in result["files"].items())
    assert json.loads((tmp_path / "preflight.json").read_text())["admitted"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    with np.load(tmp_path / "swap.npz", allow_pickle=False) as archive:
        data = dict(archive)
    assert result["strata"] == recount(data)["strata"]
    assert next(iter(result["strata"])) == "all"
    for side in SIDES:
        offset = int(side == "shuffled")
        np.testing.assert_array_equal(data[side + "/slot"], (old["target"] - offset) % 16)
        for d, m, s in CELLS:
            base = f"{side}/{d}/{m}/{s}"
            expected = bridges[m].delta(dev.signals[side]).norm(dim=-1).numpy() / data["norm/H"]
            np.testing.assert_allclose(data[base + "/requested"], expected, rtol=1e-6)
            assert result["strata"]["all"][side][f"{d}/{m}/{s}"]["hits"] == int(
                (data[base + "/top"] == old["gold"]).sum()
            )
        # Cross-check an off-diagonal intervention from the prior panel
        # without calling the swap implementation, on both banks and sites.
        v = dev.signals[side][:16]
        b = bridges["B"].delta(v)
        ref_norm = dev.questions["H"][0].delimiters().float().norm(dim=-1)
        ratio = bridges["KV"].delta(v).norm(dim=-1) / ref_norm
        for site in ("H", "L"):
            q = dev.questions[site][0]
            target = ratio * q.delimiters().float().norm(dim=-1)
            change = b * (target / b.norm(dim=-1)).unsqueeze(-1)
            altered = q.hidden.clone()
            for row, delta in enumerate(change.flatten(0, 1)):
                altered[row, q.ends[row]] = q.hidden[row, q.ends[row]] + delta.bfloat16()
            logits = forward(model, replace(q, hidden=altered), site)
            ce = torch.nn.functional.cross_entropy(logits, gold[:16].flatten(), reduction="none")
            np.testing.assert_array_equal(
                data[f"{side}/B/KV/{site}/ce"][:16], ce.reshape(-1, 8).numpy()
            )
    for k in (
        "shuffled/native/B/ce",
        "bypass/L/ce",
        "original/native/C/rival",
        "shuffled/KV/KV/H/ce",
    ):
        bad = {**data, k: data[k] + 1}
        with pytest.raises(ValueError, match="drift"):
            replay(bad, old, slice(None))


def test_guards(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    args = Namespace(stage2=root, trace=root, out=root / "nested")
    with pytest.raises(ValueError, match="outside inputs"):
        execute(args)
    (root / "report.json").write_text("{}")
    args.out = tmp_path / "fresh"
    with pytest.raises(ValueError, match="worker rc"):
        execute(args)
    assert (args.out / "interrupted.json").exists() and not (args.out / "report.json").exists()
    with pytest.raises(FileExistsError):
        execute(args)
