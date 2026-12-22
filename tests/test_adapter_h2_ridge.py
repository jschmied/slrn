"""Crossed H2 inputs, calibration isolation and fail-closed parent replay."""

import json
from argparse import Namespace
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from test_adapter_lm_ranks import rank_fixture

from slrn.adapter.direct_fit.experiment import generate as direct_fit
from slrn.adapter.direct_panel import fit, metrics
from slrn.adapter.direct_panel.experiment import generate as direct_panel
from slrn.adapter.h2_ridge import protocol as plan
from slrn.adapter.h2_ridge.experiment import generate
from slrn.adapter.h2_ridge.metrics import compare, development, recount
from slrn.adapter.h2_ridge.runner import LIMIT, execute
from slrn.adapter.h2_ridge.signals import norm_check
from slrn.adapter.lm_ranks.metrics import Paired
from slrn.adapter.site_scale import protocol as site_plan
from slrn.adapter.site_scale.capture import read
from slrn.adapter.site_scale.experiment import generate as site_scale
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress


def test_registration_and_guards(tmp_path):
    site = {"fits": {a + "-H2": {"scale": i + 1} for i, a in enumerate(plan.ARMS)}}
    p = plan.specification(site, {})
    assert p["cells"] == ["DD", "DR", "RD", "RR"]
    assert list(p["scales"].values()) == [1, 2, 3]
    assert p["steps"] == [118, 220, 236] and p["updates"] == 708
    assert p["train_passes"] == 12 and p["dev_passes"] == 64
    assert p["max_bytes"] == 600 * 1024**2 and LIMIT == 900
    assert p["diagnostic_only"] and p["ridge"] == 1 / 16
    source = tmp_path / "source"
    source.mkdir()
    (source / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="wrong receipt"):
        plan.admit_site(source, {})
    args = Namespace(
        snapshot=source,
        screen=source,
        selection=source,
        stable_address=source,
        lm_screen=source,
        lm_ranks=source,
        direct_fit=source,
        direct_panel=source,
        site_scale=source,
        out=source / "nested",
    )
    with pytest.raises(ValueError, match="outside inputs"):
        execute(args)
    args.out = tmp_path / "fresh"
    with pytest.raises(ValueError, match="worker rc"):
        execute(args)
    assert (args.out / "interrupted.json").exists() and not (args.out / "report.json").exists()
    with pytest.raises(FileExistsError):
        execute(args)


def test_locked_calibration_even_on_error():
    x = torch.ones(8, 4)
    b = SimpleNamespace(scale=2.0, raw=lambda z: z, delta=lambda z: 2 * z)
    reads = {"D": {"original": x}, "R": {"original": x / 4}}

    def fail(key, bridge):
        assert key == "matched" and bridge.scale == 8.0
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        norm_check(b, x, reads, fail)
    assert b.scale == 2.0


def test_pair_contrasts_and_mask_alignment():
    x = np.arange(64).reshape(8, 8)
    data = {
        name: {s: {"accuracy": (x % m == 0, None)} for s in ("full", "restricted")}
        for name, m in zip(plan.CELLS, (2, 3, 5, 7), strict=True)
    }
    stats = compare(data, Paired(8))
    dd, dr, rd, rr = [(x % m == 0).astype(float) for m in (2, 3, 5, 7)]
    draws = np.random.default_rng(65).integers(4, size=(10000, 4))
    for k, v in {
        "DR-DD": dr - dd,
        "RR-DR": rr - dr,
        "RD-DD": rd - dd,
        "interaction": (rr - dr) - (rd - dd),
        "RR-DD": rr - dd,
    }.items():
        low, high = np.percentile(v.reshape(4, 16).mean(1)[draws].mean(1), [2.5, 97.5])
        t = stats[k]["full"]["accuracy"]
        assert [t[j] for j in ("estimate", "lower", "upper")] == pytest.approx(
            [v.mean(), low, high]
        )
    data["RD"]["full"]["accuracy"] = (x > 0, x > 0)
    with pytest.raises(ValueError, match="mask drift"):
        compare(data, Paired(8))


def test_cross_and_replay(tmp_path, monkeypatch):
    for module in (fit, metrics):
        monkeypatch.setattr(module, "TINY", (0, 1, 2, 3))
        monkeypatch.setattr(module, "LONG", (2, 4, 6, 7, 8))
    for module in (plan, site_plan):
        monkeypatch.setattr(module, "STEPS", (4, 7, 8))
    args, screen, lm, ranks, _ = rank_fixture(tmp_path)
    root, panel, site, out, failed = [
        tmp_path / k for k in ("fit", "panel", "site", "out", "failed")
    ]
    for d in (root, panel, site, out, failed):
        d.mkdir()
    direct = direct_fit(*args, root, Progress(root), screen, lm, ranks)
    model, heads, probes, old, sets, writers, values = args
    train = [replace(c, index=i) for i, c in enumerate(sets["train"] * 2)]
    sets = {**sets, "train": train}
    writers = {**writers, "train": writers["train"] * 2}
    common = (model, heads, probes, sets, values)
    parent = direct_panel(*common, panel, Progress(panel), direct, root)
    prior = site_scale(*common, site, Progress(site), direct, parent, panel)

    def run(folder):
        return generate(
            model,
            heads,
            probes,
            old,
            sets,
            writers,
            values,
            folder,
            Progress(folder),
            direct,
            prior,
            panel,
            site,
        )

    r = run(out)
    assert r["decision"] == "stop_for_review" and r["diagnostic_only"] and "winner" not in r
    assert r["baseline_verified"] and r["substitution_verified"] and r["frozen"]
    assert r["updates"] == 24 and r["dev_passes"] == 64 and r["train_passes"] == 12
    assert sum(map(len, r["replay_sha256"].values())) == 163
    assert len(r["files"]) == 24 and all(sha(out / k) == h for k, h in r["files"].items())
    journal = list(map(json.loads, (out / "progress.jsonl").read_text().splitlines()))
    first = next(i for i, e in enumerate(journal) if e["phase"] == "fit")
    assert [
        (e["phase"], e["dev"], e["train"]) for e in journal[:first] if e["event"] == "verified"
    ] == [("baseline", 13, 3), ("substitution", 31, 6)]
    shared, meta = read(panel / "dev.npz"), read(site / "train.npz")
    for a in plan.ARMS:
        assert r["fits"][a]["scale"] == prior["fits"][a + "-H2"]["scale"]
        rows = list(map(json.loads, (out / (a + "-RR.jsonl")).read_text().splitlines()))
        assert [e["batch"] for e in rows] == list(range(4)) * 2
        dev, tr = {}, {}
        for c, n in zip(plan.CELLS, [37, 31, 25, 37], strict=True):
            prefix = site / (a + "-H2") if c == "DD" else out / (a + "-" + c)
            dev[c] = read(prefix.with_suffix(".npz"))
            tr[c] = read(prefix.with_name(prefix.name + "-train.npz"))
            assert len(dev[c]) == n and len(tr[c]) == 8
            info = r["results"][a]["cells"][c]["dev"]["full"]
            assert ("matched_minus_DR" in info) == (c == "DR")
            assert ("late" in info) == (c in ("RR", "DD"))
            pos = info["positions"]
            if c.endswith("D"):
                assert pos["before"]["flips"] == 0
            assert sum(v["count"] for v in pos.values()) == len(shared["y"]) * 7
            for v in pos.values():
                assert v["flips"] == v["lost"] + v["gained"] + v["changed_misses"]
        assert recount(shared, meta, dev, tr) == r["results"][a]
    edited = shared["y"] != shared["edited"]
    before = shared["target"] < shared["target"][edited][:, None]
    assert before.any()
    dev["RD"]["edited/top"][before] += 1
    with pytest.raises(ValueError, match="noncausal"):
        development(shared, dev["RD"], {}, None, "RD")
    tr["DD"]["target_logit"][0, 0] += 1.0
    np.savez(site / "COMMON-H2-train.npz", **tr["DD"])
    with pytest.raises(ValueError, match="baseline replay"):
        run(failed)
    assert not list(failed.glob("*.safetensors"))
    assert not any(
        e["phase"] in ("fit", "substitution")
        for e in map(json.loads, (failed / "progress.jsonl").read_text().splitlines())
    )
