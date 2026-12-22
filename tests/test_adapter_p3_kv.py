"""Frozen KV controls, common queries and exact score receipts."""

import json
from argparse import Namespace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from test_adapter_h2_assignment import tiny_parents
from test_adapter_lm_ranks import rank_fixture

from slrn.adapter.h2_assignment.experiment import generate as assignment
from slrn.adapter.h2_interference.experiment import generate as interference
from slrn.adapter.h2_sensitivity.experiment import generate as sensitivity
from slrn.adapter.p3_kv import protocol as plan
from slrn.adapter.p3_kv.capture import pack, unpack
from slrn.adapter.p3_kv.experiment import ARMS, generate
from slrn.adapter.p3_kv.metrics import recount
from slrn.adapter.p3_kv.reads import budget, calibrate, lookup, prepare, queries
from slrn.adapter.p3_kv.runner import LIMIT, execute
from slrn.adapter.site_scale.capture import read
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress


def test_capacity_and_precision():
    k = torch.ones(2, 16, 128)
    assert budget(k, k) == {"kv": 16384, "T": 65536, "cap": 65536, "slots": 16}
    wide = torch.ones(2, 65, 128)
    with pytest.raises(ValueError, match="state cap"):
        budget(wide, wide)
    x = np.array([0.0, -0.0, 1.0, -20.5, 1024], np.float32)
    raw = {"row/logits": x}
    packed = pack(raw)
    assert packed["row/logits"].nbytes == x.nbytes // 2
    assert unpack(packed)["row/logits"].tobytes() == x.tobytes()
    with pytest.raises(ValueError, match="packed logit"):
        unpack(raw)
    x[0] = 0.1
    with pytest.raises(ValueError, match="lossy"):
        pack(raw)


def test_donor_rotation_and_temperature():
    k = torch.stack([torch.eye(16), torch.eye(16).flip(0)])
    q = k[:, :8]
    cal = calibrate(k, q)
    assert not cal["capped"] and cal["achieved"] == pytest.approx(0.99)
    assert calibrate(k * 0, q) == {"beta": 256.0, "achieved": 1 / 16, "capped": True}
    target = torch.arange(8).expand(2, -1)
    qs, w, raw, info = prepare(k, q, cal, target)
    _, _, alt, _ = prepare(k, q, cal, target + 1)
    assert info["clean"]["correct"] == 16
    for key in raw:
        assert torch.equal(raw[key], alt[key])
    for key, angle in plan.ANGLES.items():
        torch.testing.assert_close((qs[key] * q).sum(-1), torch.full((2, 8), float(np.cos(angle))))
    assert raw["directed/q"][0, 0, 1] == pytest.approx(np.sin(0.4))
    u = torch.arange(32.0).reshape(2, 16, 1)
    for reader in ("hard", "soft"):
        signals = lookup(reader, w["clean"], {"original": u})
        expected = u.flip((0, 1))[:, :8]
        torch.testing.assert_close(
            signals["shuffle"], expected, atol=0.1 if reader == "soft" else 0, rtol=0
        )
    with pytest.raises(ValueError, match="runner-up"):
        queries(k[:, :1].expand_as(k), q)


def test_pins_and_guard(tmp_path):
    p = plan.specification({"checks": {a: {"scale": 2} for a in ARMS}}, {})
    assert p["ridge"] == 1 / 256 and p["updates"] == p["train_passes"] == 0 and LIMIT == 900
    assert p["baseline_passes"] == 31 and p["dev_passes"] == 157
    root = tmp_path / "source"
    root.mkdir()
    (root / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="wrong receipt"):
        plan.admit_sensitivity(root, {}, {})
    with pytest.raises(ValueError, match="outside inputs"):
        execute(Namespace(h2_sensitivity=root, out=root / "new"))


def test_full_panel_and_parent_drift(tmp_path):
    args, *_ = rank_fixture(tmp_path)
    panel, site, source, prior, base, last, out, failed = folders = [
        tmp_path / k for k in ("panel", "site", "source", "prior", "base", "last", "out", "failed")
    ]
    for d in folders:
        d.mkdir()
    ridge = tiny_parents(args, panel, site, source)
    inputs = (ridge, panel, site, source)
    assignment(*args, prior, Progress(prior), *inputs)
    interference(*args, base, Progress(base), *inputs, prior)
    ref = sensitivity(*args, last, Progress(last), *inputs, prior, base)

    def run(folder):
        return generate(
            *args[:3], *args[4:], folder, Progress(folder), ridge, panel, site, prior, base, last
        )

    r = run(out)
    assert r["frozen"] and r["baseline_verified"] and r["diagnostic_only"]
    assert r["decision"] == "stop_for_review" and r["updates"] == r["train_passes"] == 0
    assert r["dev_passes"] == 157 and sum(map(len, r["replay_sha256"].values())) == 276
    assert len(r["files"]) == 25 and all(sha(out / k) == v for k, v in r["files"].items())
    assert all(sha(last / k) == v for k, v in ref["files"].items())
    journal = list(map(json.loads, (out / "progress.jsonl").read_text().splitlines()))
    mark = next(i for i, e in enumerate(journal) if e["phase"] == "baseline")
    assert journal[mark]["dev"] == 31 and not any(
        e["phase"] in ("queries", "temperature") for e in journal[:mark]
    )
    s = read(panel / "dev.npz")
    old = read(last / "COMMON-TDR.npz")
    new = {
        c: read(out / ("COMMON-" + c + ".npz"))
        for c in r["results"]["COMMON"]["cells"]
        if c != "T-clean"
    }
    res = recount(s, old, new)
    assert res == r["results"]["COMMON"] and len(res["contrasts"]) == 9
    assert res["cells"]["T-clean"] == ref["results"]["COMMON"]["cells"]["TDR"]
    for k, m in res["noise"].items():
        clean = k.split("-")[0] + "-clean"
        before = old if clean == "T-clean" else new[clean]
        flips = (before["original/top"] != new[k]["original/top"]).sum()
        assert (
            flips
            == m["full"]["flips"]["count"]
            == sum(m["full"][j]["count"] for j in ("lost", "gained", "changed_misses"))
        )
        assert (
            res["cells"][k]["full"]["conditions"]["row"]["top1"]
            == (new[k]["row/top"] == s["values"][s["edited"]]).sum()
        )
    del new["T-directed"]["row/top"]
    with pytest.raises(ValueError, match="condition drift"):
        recount(s, old, new)
    old["row/top"][0, 0] += 1
    np.savez(last / "COMMON-TDR.npz", **old)
    with pytest.raises(ValueError, match="baseline replay"):
        run(failed)
    assert not list(failed.glob("*.npz"))
