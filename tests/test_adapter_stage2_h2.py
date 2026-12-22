"""Independent screen replay and all four training paths on a tiny frozen Qwen."""

import json
import math
import time
from argparse import Namespace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

import itertools

from safetensors.torch import load_file
from test_adapter_stage2 import setup_tiny, tiny

from slrn.adapter.p3_load.inputs import metadata
from slrn.adapter.s1_data import batches
from slrn.adapter.s1_fit import labels, optimizer
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2.bridge import new_bridge, panel, score, update
from slrn.adapter.stage2_h2.bridge import Relative, rate
from slrn.adapter.stage2_h2.experiment import budget, optimize, replay, run
from slrn.adapter.stage2_h2.metrics import recount
from slrn.adapter.stage2_h2.protocol import FITS, SIDES
from slrn.adapter.stage2_h2.runner import execute
from slrn.adapter.stage2_trace.capture import trace
from slrn.adapter.stage2_trace.protocol import SPACE


def test_schedule_and_cost():
    c, l = ([rate(k, i) for i in range(256)] for k in "CL")
    assert c == c[:64] * 4 and c[0] == 0.001 and all(x > y for x, y in itertools.pairwise(l))
    assert math.fsum(c) == pytest.approx(0.13) and math.fsum(l) == pytest.approx(0.13)
    assert budget(0.02, 0.01, 200)["admitted"] and not budget(1, 0.01, 600)["admitted"]
    with pytest.raises(ValueError, match="schedule"):
        rate("C", 256)


def test_gradient_through_direction_and_zero():
    model, _, _, _ = setup_tiny()
    b = Relative(model, 0.5)
    v = torch.randn(1, 8, 8, requires_grad=True)
    h = torch.randn(8, 3, 32)
    ends = torch.ones(8, dtype=torch.long)
    z = b(h, None, (v, ends))
    assert torch.equal(z[:, 0], h[:, 0]) and torch.equal(z[:, 2], h[:, 2])
    delta = z[:, 1] - h[:, 1]
    torch.testing.assert_close(delta.norm(dim=1), h[:, 1].norm(dim=1) / 2)
    delta[:, 0].sum().backward()
    assert v.grad.norm() > 0
    torch.testing.assert_close((v * v.grad).sum(-1), torch.zeros(1, 8), atol=2e-6, rtol=0)
    assert torch.equal(b(h, None, (torch.zeros_like(v), ends)), h)
    with torch.no_grad():
        b.weight.zero_()
    with pytest.raises(ValueError, match="degenerate"):
        b(h, None, (v, ends))


def test_replay_and_full_screen(tmp_path):
    model, head, probes, ref = setup_tiny()
    sets = {k: tiny(k, n) for k, n in [("train", 512), ("calibration", 64), ("dev", 256)]}
    ids = torch.arange(20, 532)
    ids[ids == SPACE] = 550
    log = Progress(tmp_path)
    train = panel(model, head, probes, *sets["train"], False, log)
    dev = panel(model, head, probes, *sets["dev"], True, log)
    old = metadata(sets["dev"][0], ids)
    gold = ids[torch.tensor(old["y"])]
    new = ids[torch.tensor(old["edited"])]
    old.update(
        gold=gold.numpy(),
        new_gold=new.numpy(),
        selected=dev.selected["own"].numpy(),
        other_selected=dev.selected["other"].numpy(),
        train_index=np.arange(512),
        train_selected=train.selected["own"].numpy(),
    )
    native = new_bridge(model, ref.scale)
    opt = optimizer(native)
    ys = [labels(g, ids) for g in batches(sets["train"][0])]

    def args(j):
        return (
            model,
            train.questions["H"][j],
            "A",
            native,
            train.signals["original"].split(16)[j],
            ys[j],
            opt,
        )

    old["A_losses"] = [update(*args(i % 32), i)["ce"] for i in range(64)]
    old["A_weight"] = native.weight.detach().clone()
    bridges = {"KV": ref, "A": native.eval().requires_grad_(False)}
    for arm, bridge in bridges.items():
        for side in SIDES:
            key = "64" if side == "original" else side
            for f, x in score(
                model, dev, arm, bridge, side, new if side == "edited" else gold
            ).items():
                old[f"{arm}/{key}/{f}"] = x
    # Compute prior clean probes on the original independently cached suffix.
    bridges.update(B=ref, C=ref)
    parts = []
    for j, q in enumerate(dev.questions["L"]):
        sl = slice(16 * j, 16 * j + 16)
        parts.append(
            trace(
                model, q, bridges, {"stored": dev.signals["original"][sl]}, gold[sl].flatten(), ids
            )
        )
    for k in parts[0]:
        if k.startswith(("stored/A/output/", "stored/KV/output/")):
            _, a, _, f = k.split("/")
            old[a + "/trace/" + f] = np.concatenate([p[k] for p in parts])
    result = run(model, head, probes, sets, ids, ref, old, tmp_path, log, time.monotonic() + 600)
    assert result["replayed"] and result["updates"] == 1024 and result["fresh_dev_required"]
    assert result["primary"] == 256 and result["decision"] == "stop_for_review"
    assert len(result["rows"]) == 13 and len(result["pairs"]) == 36
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert all(sha(tmp_path / f) == v for f, v in result["files"].items())
    calibration = json.loads((tmp_path / "calibration.json").read_text())
    assert result["ratio"] == float(np.median(calibration["ratios"]))
    for fit in FITS:
        steps = list(map(json.loads, (tmp_path / (fit + ".jsonl")).read_text().splitlines()))
        assert [x["step"] for x in steps] == list(range(1, 257))
        assert math.fsum(x["lr"] for x in steps) == pytest.approx(0.130)
    with np.load(tmp_path / "scores.npz", allow_pickle=False) as archive:
        data = dict(archive)
    assert recount(data)["pairs"] == result["pairs"]
    for k in ("NC64/shuffled/ce", "NC64/edited/top", "NC64/original/ce"):
        with pytest.raises(ValueError, match="screen score drift"):
            replay("NC64", {**data, k: data[k] + 1}, old)
    assert not np.array_equal(data["RC256/original/ce"], data["NC256/original/ce"])
    for k in ["RC64", "FC64", "FL256", "RL256"]:
        # A tiny BF16 residual can be comparable to a rounding unit.
        # Independently reproduce the actual addition from the saved matrix.
        name = k.replace("R", "N")
        w = load_file(tmp_path / (name + ".safetensors"))["weight"]
        for side in ("original", "shuffled"):
            observed = []
            for q, v in zip(dev.questions["H"], dev.signals[side].split(16), strict=True):
                x = q.delimiters()
                h = x.float().norm(dim=-1, keepdim=True)
                direction = torch.nn.functional.normalize(v @ w.T, dim=-1)
                delta = direction * (h * result["ratio"])
                torch.testing.assert_close(
                    delta.norm(dim=-1), h.squeeze(-1) * result["ratio"], rtol=1e-6, atol=0
                )
                actual = (x + delta.bfloat16()).float() - x.float()
                observed.append(actual.norm(dim=-1) / h.squeeze(-1))
            np.testing.assert_array_equal(
                data[k + "/" + side + "/realized"], torch.cat(observed).numpy()
            )
        assert not data[k + "/zero/realized"].any()
    fail = tmp_path / "fail"
    fail.mkdir()
    with pytest.raises(ValueError, match="trajectory"):
        next(
            optimize(
                model,
                "NC",
                new_bridge(model, ref.scale),
                train,
                ys,
                {"A_losses": [-1]},
                fail,
                log,
                0,
                time.monotonic() + 600,
            )
        )
    assert len((fail / "NC.jsonl").read_text().splitlines()) == 1


def test_runner_rejects_reuse_and_bad_receipt(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    args = Namespace(stage2=root, trace=root, swap=root, out=root / "nested")
    with pytest.raises(ValueError, match="outside inputs"):
        execute(args)
    (root / "report.json").write_text("{}")
    args.out = tmp_path / "fresh"
    with pytest.raises(ValueError, match="worker rc"):
        execute(args)
    assert (args.out / "interrupted.json").exists() and not (args.out / "report.json").exists()
    with pytest.raises(FileExistsError):
        execute(args)
