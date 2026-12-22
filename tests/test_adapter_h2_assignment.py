"""Derangement direction, evidence alignment, calibrated controls and replay guards."""

import json
from argparse import Namespace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from safetensors.torch import save_file
from test_adapter_lm_ranks import rank_fixture

from slrn.adapter.direct_panel.capture import collect, metadata
from slrn.adapter.direct_panel.sites import PanelBridge, diagnostics
from slrn.adapter.h2_assignment import protocol as plan
from slrn.adapter.h2_assignment.assignment import error, ridge
from slrn.adapter.h2_assignment.capture import parent
from slrn.adapter.h2_assignment.experiment import generate
from slrn.adapter.h2_assignment.metrics import recount
from slrn.adapter.h2_assignment.runner import LIMIT, execute
from slrn.adapter.h2_ridge.signals import inputs
from slrn.adapter.lm_read.model import encode, replay
from slrn.adapter.site_scale.capture import at_head, read
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.write_order.states import write


def test_row_assignment_direction_and_joint_invariance():
    # Orthogonal keys cancel the registered ridge shrinkage. Non-involutions
    # distinguish permutation direction and the two histories use different orders.
    k = torch.eye(16).repeat(2, 1, 1)
    q = k[:, :8]
    u = torch.arange(96, dtype=torch.float).view(2, 16, 3)
    p = torch.stack([torch.arange(16).roll(i) for i in (3, 7)])
    original = q @ write("ridge", k, u)
    reads, checks = ridge(k, q, u, p, original)
    torch.testing.assert_close(reads["joint"], u[:, :8])
    torch.testing.assert_close(reads["rebound"], torch.stack([u[i, p[i, :8]] for i in range(2)]))
    assert checks["read_changes"] == 16
    with pytest.raises(ValueError, match="original read"):
        ridge(k, q, u, p, original + 1)
    with pytest.raises(ValueError, match="joint permutation"):
        error(reads["rebound"], original)
    for bad in (torch.arange(16).repeat(2, 1), p % 15):
        with pytest.raises(ValueError, match="derangement"):
            ridge(k, q, u, bad, original)


def test_pins_guard_and_registration(tmp_path):
    r = {"checks": {a: {"scale": 2, "norm_check": {"scale": 3}} for a in plan.ARMS}}
    p = plan.specification(r, {})
    assert p["cells"] == ["DD", "DR", "RD", "RR", "DRM"]
    assert p["updates"] == p["train_passes"] == 0
    assert p["baseline_passes"] == 61 and p["dev_passes"] == 100
    assert p["max_bytes"] == 600 * 1024**2 and LIMIT == 900
    source = tmp_path / "source"
    source.mkdir()
    (source / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="wrong receipt"):
        plan.admit_ridge(source, {}, {})
    args = Namespace(
        **{
            k: source
            for k in (
                "snapshot",
                "screen",
                "selection",
                "stable_address",
                "lm_screen",
                "lm_ranks",
                "direct_fit",
                "direct_panel",
                "site_scale",
                "h2_ridge",
            )
        },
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


def tiny_parents(args, panel, site, source):
    model, heads, probes, old, sets, writers, values = args
    banks, questions = {}, {}
    for k in ("dev", "calibration"):
        banks[k] = encode(
            model, probes["address"], sets[k], writers[k], k == "dev", Progress(panel)
        )
        questions[k] = at_head(model, banks[k].questions)
    h = torch.cat([q.delimiters() for q in questions["calibration"]])

    def score(key, b=None, v=None):
        return collect(model, questions["dev"], "H", b, v, values, sets["dev"], key)

    shared = metadata(sets["dev"], values) | score("off")
    np.savez(panel / "dev.npz", **shared)
    checks = {}
    for a in plan.ARMS:
        dev, e = inputs(banks["dev"], heads[a], probes[a], sets["dev"])
        cal, f = inputs(banks["calibration"], heads[a], probes[a], sets["calibration"])
        drift = replay(sets["dev"], a, dev["R"], probes[a], old)
        b = PanelBridge(model, "linear").eval().requires_grad_(False)
        b.scale = 2.0
        save_file(b.state_dict(), site / (a + "-H2.safetensors"))
        norms = [diagnostics(b, h, cal[k]["original"])["scaled_norm"] for k in ("D", "R")]
        m = norms[0] / norms[1]
        checks[a] = {
            "errors": {"dev": e, "calibration": f},
            "anchor_drift": drift,
            "scale": 2.0,
            "norm_check": {"scale": 2 * m, "multiplier": m},
        }
        for c in ("DD", "DR", "RD", "RR"):
            if c == "RD":
                b.weight.add_(0.1)
                save_file(b.state_dict(), source / (a + "-RR.safetensors"))
            signals = dev[c[1]]
            raw = {"index": shared["index"]} | score("236", b, signals["original"])
            for k in ("shuffle", "wrong", "edited"):
                raw.update(score(k, b, signals[k]))
            if c == "DR":
                b.scale = 2 * m
                raw.update(score("matched", b, signals["original"]))
                b.scale = 2.0
            path = site / (a + "-H2.npz") if c == "DD" else source / (a + "-" + c + ".npz")
            np.savez(path, **raw)
    return {"checks": checks}


def test_panel_round_trip_and_bad_matched_replay(tmp_path):
    args, *_ = rank_fixture(tmp_path)
    panel, site, source, out, failed = [
        tmp_path / k for k in ("panel", "site", "source", "out", "failed")
    ]
    for d in (panel, site, source, out, failed):
        d.mkdir()
    prior = tiny_parents(args, panel, site, source)

    def run(folder):
        return generate(*args, folder, Progress(folder), prior, panel, site, source)

    r = run(out)
    assert r["frozen"] and r["baseline_verified"] and r["diagnostic_only"]
    assert r["decision"] == "stop_for_review" and "winner" not in r
    assert r["dev_passes"] == 100 and r["updates"] == r["train_passes"] == 0
    assert sum(map(len, r["replay_sha256"].values())) == 392
    assert len(r["files"]) == 19 and all(sha(out / k) == v for k, v in r["files"].items())
    journal = list(map(json.loads, (out / "progress.jsonl").read_text().splitlines()))
    mark = next(i for i, e in enumerate(journal) if e["phase"] == "baseline")
    assert journal[mark]["dev"] == 61 and not any(
        e["phase"] == "assignment" for e in journal[:mark]
    )
    assert not any(e["phase"] in ("update", "fit", "train_score") for e in journal)
    shared = read(panel / "dev.npz")
    for a in plan.ARMS:
        archived = parent(site, source, a)
        new = {c: read(out / (a + "-" + c + ".npz")) for c in plan.CELLS}
        result = recount(shared, archived, new)
        assert r["results"][a] == result
        assert [len(new[c]) for c in plan.CELLS] == [13, 13, 13, 13, 31]
        m = result["cells"]["DRM"]["full"]
        hit = archived["DR"]["matched/top"] == shared["values"][shared["y"]]
        post = new["DRM"]["edited/top"] == shared["values"][shared["edited"]]
        assert m["edits"]["strict_count"] == (hit & post & (shared["y"] != shared["edited"])).sum()
        assert m["rebound"]["z"]["denominator"] == r["changed"]
        assert result["cells"]["RD"]["full"]["joint_flips"] == 0
    bad = new["DRM"].copy()
    bad.pop("wrong/top")
    with pytest.raises(ValueError, match="condition drift"):
        recount(shared, archived, new | {"DRM": bad})
    new["DD"]["joint/logits"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="baseline replay"):
        recount(shared, archived, new)
    archived["DR"]["matched/logits"][0, 0, 0] += 1
    np.savez(source / "COMMON-DR.npz", **archived["DR"])
    with pytest.raises(ValueError, match="baseline replay"):
        run(failed)
    assert not list(failed.glob("*.npz"))
