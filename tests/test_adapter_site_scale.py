"""Fixed-site controls, archive replay and within-question interactions."""

import json
from argparse import Namespace
from dataclasses import replace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from test_adapter_lm_ranks import rank_fixture

from slrn.adapter.direct_fit.experiment import generate as direct_fit
from slrn.adapter.direct_panel import fit, metrics
from slrn.adapter.direct_panel.experiment import generate as direct_panel
from slrn.adapter.lm_ranks.metrics import Paired
from slrn.adapter.site_scale import capture
from slrn.adapter.site_scale import protocol as plan
from slrn.adapter.site_scale.capture import read
from slrn.adapter.site_scale.experiment import generate
from slrn.adapter.site_scale.metrics import compare, development, recount, train_summary
from slrn.adapter.site_scale.runner import LIMIT, execute
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress


def test_registration_and_guards(tmp_path):
    p = plan.specification()
    assert p["cells"] == ["M1", "M2", "H1", "H2"]
    assert p["heads"] == ["GADD", "GDELTA", "COMMON"]
    assert p["steps"] == [118, 220, 236]
    assert p["updates"] == 9 * 236 and p["train_passes"] == 12
    assert p["dev_passes"] == 1 + 3 * 4 + 9 * 6
    assert p["max_bytes"] == 600 * 1024**2 and LIMIT == 1500
    assert p["diagnostic_only"] and p["contrasts"]["interaction"] == [1, -1, -1, 1]
    root = tmp_path / "panel"
    root.mkdir()
    (root / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="wrong receipt"):
        plan.admit_panel(root, {}, {})
    args = Namespace(
        snapshot=root,
        screen=root,
        selection=root,
        stable_address=root,
        lm_screen=root,
        lm_ranks=root,
        direct_fit=root,
        direct_panel=tmp_path / "source",
        out=tmp_path / "source" / "nested",
    )
    with pytest.raises(ValueError, match="outside inputs"):
        execute(args)
    args.out = tmp_path / "fresh"
    with pytest.raises(ValueError, match="worker rc"):
        execute(args)
    assert (args.out / "interrupted.json").exists() and not (args.out / "report.json").exists()
    with pytest.raises(FileExistsError):
        execute(args)


def test_paired_interaction_before_resampling():
    x = np.arange(8 * 8).reshape(8, 8)
    data = {
        name: {
            s: {"accuracy": (x % m == 0, None), "strict": (x % m == 0, x % 4 == 0)}
            for s in ("full", "restricted")
        }
        for name, m in zip(plan.CELLS, [2, 3, 5, 7], strict=True)
    }
    stats = compare(data, Paired(8))
    # Independent intact-pair draws. Subtract the four rows prior to the quantiles.
    draws = np.random.default_rng(65).integers(4, size=(10000, 4))
    delta = (x % 7 == 0).astype(float) - (x % 5 == 0) - (x % 3 == 0) + (x % 2 == 0)
    for k, m in (("accuracy", x >= 0), ("strict", x % 4 == 0)):
        v = delta[m].reshape(4, -1).mean(1)
        low, high = np.percentile(v[draws].mean(1), [2.5, 97.5])
        t = stats["interaction"]["full"][k]
        assert [t[j] for j in ("estimate", "lower", "upper")] == pytest.approx(
            [v.mean(), low, high]
        )
        assert t["denominator"] == m.sum()
    with pytest.raises(ValueError, match="incomplete"):
        compare({"M1": data["M1"]}, Paired(8))


def test_site_scale_round_trip_and_failed_replay(tmp_path, monkeypatch):
    # Shorten only the fixture. Make four train batches with unique IDs.
    for module in (fit, metrics):
        monkeypatch.setattr(module, "TINY", (0, 1, 2, 3))
        monkeypatch.setattr(module, "LONG", (2, 4, 6, 7, 8))
    monkeypatch.setattr(plan, "STEPS", (4, 7, 8))
    args, screen, lm, ranks, _ = rank_fixture(tmp_path)
    root = tmp_path / "prior"
    root.mkdir()
    prior = direct_fit(*args, root, Progress(root), screen, lm, ranks)
    model, heads, probes, _, sets, _, values = args

    train = [replace(c, index=i) for i, c in enumerate(sets["train"] * 2)]
    sets = {**sets, "train": train}
    panel = tmp_path / "panel"
    panel.mkdir()
    common = (model, heads, probes, sets, values)
    parent = direct_panel(*common, panel, Progress(panel), prior, root)
    out = tmp_path / "site"
    out.mkdir()
    res = generate(*common, out, Progress(out), prior, parent, panel)
    assert res["decision"] == "stop_for_review" and res["diagnostic_only"] and "winner" not in res
    assert res["updates"] == 72 and res["dev_passes"] == 67 and res["train_passes"] == 12
    assert len(res["files"]) == 40 and all(sha(out / k) == v for k, v in res["files"].items())
    assert res["artifact_bytes"] == sum((out / k).stat().st_size for k in res["files"])
    assert res["baseline_verified"] and res["frozen"]
    journal = list(map(json.loads, (out / "progress.jsonl").read_text().splitlines()))
    mark = next(i for i, e in enumerate(journal) if e["phase"] == "baseline")
    assert len([e for e in journal[:mark] if e["phase"] == "score" and e["event"] == "done"]) == 13
    assert not any(e["phase"] in ("fit", "train_score") for e in journal[:mark])
    assert not any(p.grad is not None for p in model.parameters())
    shared = read(panel / "dev.npz")
    meta = read(out / "train.npz")
    for a in plan.ARMS:
        training, dev = {}, {}
        for c in plan.CELLS:
            name = a + "-" + c
            t = res["fits"][name]
            assert t["initial_calibration"]["ratio"] == pytest.approx(
                prior["arms"][a]["initial_ratios"]["direct"] * int(c[1]), rel=1e-5
            )
            if c == "M1":
                assert t["steps"] == 0 and not (out / (name + ".safetensors")).exists()
                dev[c] = read(panel / (a + ".npz"))
            else:
                assert t["steps"] == 8 and t["checks"]["zero"]
                rows = list(map(json.loads, (out / (name + ".jsonl")).read_text().splitlines()))
                assert [z["batch"] for z in rows] == list(range(4)) * 2
                dev[c] = read(out / (name + ".npz"))
                assert len(dev[c]) == 37
            training[c] = read(out / (name + "-train.npz"))
            assert len(training[c]) == 8
            info = res["results"][a]["cells"][c]
            assert info["train"]["full"]["first"]["count"] == 256
            assert info["dev"]["full"]["positions"]["before"]["flips"] == 0
            assert info["dev"]["full"]["both_exact"]["denominator"] == res["changed"]
            loss = training[c]["full/log_z"].astype(float) - training[c]["target_logit"]
            dev_loss = info["dev"]["full"]["conditions"]["8"]["nll"]
            assert info["dev"]["full"]["gap"]["nll"] == pytest.approx(dev_loss - loss.mean())
        assert recount(shared, meta, dev, training) == res["results"][a]
        hit = {k: (x["8/rank"] == 1).mean() for k, x in dev.items()}
        interaction = hit["H2"] - hit["H1"] - hit["M2"] + hit["M1"]
        assert (
            res["results"][a]["contrasts"]["interaction"]["full"]["accuracy"]["estimate"]
            == interaction
        )
    bad = training["H1"] | {"index": meta["index"][::-1]}
    with pytest.raises(ValueError, match="training order"):
        train_summary(meta, bad)
    edit = shared["y"] != shared["edited"]
    before = shared["target"] < shared["target"][edit][:, None]
    assert before.any()
    dev["H2"]["edited/top"][before] += 1
    with pytest.raises(ValueError, match="noncausal"):
        development(shared, dev["H2"], {}, None)
    corrupt = dev["M1"]
    corrupt["edited/logits"][0, 0, 0] += 1.0
    np.savez(panel / "COMMON.npz", **corrupt)
    failed = tmp_path / "failed"
    failed.mkdir()
    with pytest.raises(ValueError, match="baseline replay"):
        generate(*common, failed, Progress(failed), prior, parent, panel)
    assert list(failed.glob("*.jsonl")) == [failed / "progress.jsonl"] and not list(
        failed.glob("*.safetensors")
    )
    assert not any(
        e["phase"] == "fit"
        for e in map(json.loads, (failed / "progress.jsonl").read_text().splitlines())
    )


def test_compact_train_receipt_ties_and_frozen_projection(monkeypatch):
    # Reverse list order. Two tokens tie, so their ranks depend on the score space.
    scores = torch.tensor([[0.0, 2.0, 2.0, 1.0]]).repeat(128, 1)
    monkeypatch.setattr(capture, "forward", lambda *args: scores)
    values = torch.tensor([2, 1, 3])
    meta = {"index": np.arange(16), "y": np.zeros((16, 8), dtype=int), "values": values.numpy()}
    model = torch.nn.Linear(1, 1)
    args = (model, [None], "H", model, torch.zeros(16, 8, 2), values, meta)
    with pytest.raises(ValueError, match="frozen"):
        capture.training(*args)
    model.eval().requires_grad_(False)
    compact = capture.training(*args)
    assert (compact["full/top"] == 1).all() and (compact["restricted/top"] == 2).all()
    assert (compact["full/rank"] == 2).all() and (compact["restricted/rank"] == 1).all()
    summary = train_summary(meta, compact)
    for s, x in (("full", scores), ("restricted", scores[:, values])):
        assert summary[s]["all"]["nll"] == pytest.approx(np.log(np.exp(x[0].numpy()).sum()) - 2)
