"""Privileged fit slot isolation, signed paired effects, replay and failure handling."""

import json
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from test_adapter_lm_ranks import rank_fixture

from slrn.adapter.addressing.polarity import ARMS
from slrn.adapter.direct_fit.experiment import direct_reads, generate, load_prior, match
from slrn.adapter.direct_fit.metrics import crossed, summarize
from slrn.adapter.direct_fit.runner import admit, execute
from slrn.adapter.lm_ranks.metrics import Paired
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress


def test_recipient_slots_and_assignment_specific_rows():
    x = torch.arange(64).reshape(2, 16, 2).float()
    slots = torch.tensor([list(range(8)), list(range(8, 16))])
    bank = SimpleNamespace(values={"original": x, "edited": x + 7, "wrong": x + 23})
    head = SimpleNamespace(value=torch.nn.Identity())
    got = direct_reads(bank, head, 3, slots)
    for i in range(2):
        for k, v in bank.values.items():
            assert torch.equal(got[k][i], v[i, slots[i]] - 3)
        assert torch.equal(got["shuffle"][i], x[1 - i, slots[i]] - 3)
    slots[0, 0] = -1
    with pytest.raises(ValueError, match="invalid privileged"):
        direct_reads(bank, head, 3, slots)


def test_paired_interaction_uses_same_donor_draws():
    def cell(rank):
        return {"rank": rank, "hit": rank == 1, "loss_y": rank * 0.25}

    old = np.full((4, 8), 5)
    new = old.copy()
    new[:2] = 1
    ref = {"direct": cell(old), "ridge": cell(old + 1)}
    res = crossed(ref, {"direct": cell(new), "ridge": cell(new + 1)}, Paired(4))
    assert res["direct"]["accuracy"]["estimate"] == 0.5
    assert res["ridge"]["accuracy"]["estimate"] == 0
    assert res["direct"]["nll_reduction"]["estimate"] == 0.5
    assert res["ridge"]["rank_improvement"]["estimate"] == 2
    assert res["direct_minus_ridge"]["accuracy"]["estimate"] == 0.5
    for k in ("rank_improvement", "nll_reduction"):
        assert res["direct_minus_ridge"][k]["lower"] == res["direct_minus_ridge"][k]["upper"] == 0


def test_direct_fit_roundtrip(tmp_path):
    args, previous, root, ranks, baseline = rank_fixture(tmp_path)
    out = tmp_path / "fit"
    out.mkdir()
    r = generate(*args, out, Progress(out), previous, root, ranks)
    assert r["frozen"] and r["indexed_replay"] and r["diagnostic_only"]
    assert r["decision"] == "stop_for_review" and "passes" not in r
    assert r["updates"] == 6 and r["dev_passes"] == 40
    assert len(r["files"]) == 10 and all(sha(out / k) == v for k, v in r["files"].items())
    journal = list(map(json.loads, (out / "progress.jsonl").read_text().splitlines()))
    replay = next(i for i, e in enumerate(journal) if e["phase"] == "baseline")
    assert [
        e["condition"]
        for e in journal[:replay]
        if e["phase"] == "predict" and e["event"] == "start"
    ] == ["off"] + ["replay"] * 3
    assert all(e["phase"] != "training" for e in journal[:replay])
    prior = load_prior(ranks)
    with np.load(out / "shared.npz", allow_pickle=False) as f:
        shared = dict(f)
    for a in ARMS:
        info = r["arms"][a]
        assert info["calibration"] == previous["arms"][a]["calibration"]
        assert info["steps"] == 2 and info["zero_verified"] and info["checks"]["bypass"]
        with np.load(out / f"{a}.npz", allow_pickle=False) as f:
            assert np.array_equal(shared["index"], f["index"])
            data = shared | dict(f)
        assert len(f.files) == 73
        assert summarize(data, a, prior) == {s: info[s] for s in ("restricted", "full")}
        for space in ("restricted", "full"):
            panel = info[space]
            for path, side in (("direct", "privileged"), ("ridge", "original")):
                base = baseline["arms"][a][space]["conditions"][side]
                assert base["nll"] == panel["ridge_fit"][path]["nll"]
                end = panel[path]["conditions"]["original"]
                assert (
                    panel["paired"][path]["accuracy"]["estimate"]
                    == (end["top1"] - base["top1"]) / 128
                )
                assert panel[path]["strict"]["denominator"] == 16
                assert panel[path]["collateral"]["denominator"] == 112
                assert panel[path]["wrong_original"]["denominator"] == r["changed"]
        for path in ("midpoint", "direct", "ridge"):
            scores = data[path + "/wrong/logits"]
            assert info["restricted"][path]["conditions"]["wrong"]["top1"] == int(
                (scores.argmax(-1) == data["z"]).sum()
            )
    shared["off/logits"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="rank replay drift"):
        match(shared, prior, "off", "off")


def test_reject_stale_receipt_and_output_overlap(tmp_path):
    src = tmp_path / "rank"
    src.mkdir()
    (src / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="wrong receipt"):
        admit(src, {})
    root = tmp_path / "source"
    args = Namespace(
        snapshot=root,
        screen=root,
        selection=root,
        stable_address=root,
        lm_screen=root,
        lm_ranks=src,
        out=src / "bad",
    )
    with pytest.raises(ValueError, match="outside inputs"):
        execute(args)
    args.out = tmp_path / "failed"
    with pytest.raises(ValueError, match="worker rc"):
        execute(args)
    assert (args.out / "interrupted.json").exists() and not (args.out / "report.json").exists()
    with pytest.raises(FileExistsError):
        execute(args)
