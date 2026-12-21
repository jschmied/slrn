"""Numerics, fixed common hits, archive replay and frozen parent contracts."""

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
from slrn.adapter.h2_interference.reads import check, coefficients
from slrn.adapter.h2_sensitivity import protocol as plan
from slrn.adapter.h2_sensitivity.experiment import ARMS, generate
from slrn.adapter.h2_sensitivity.metrics import common_hits, recount
from slrn.adapter.h2_sensitivity.runner import LIMIT, execute
from slrn.adapter.h2_sensitivity.sensitivity import sensitivity, write
from slrn.adapter.lm_ranks.metrics import Paired
from slrn.adapter.site_scale.capture import read
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress


def test_gain_and_precision():
    k = torch.eye(16)[None]
    u = torch.diag(torch.arange(1.0, 17.0))[None]
    q = k[:, :8]
    state = write(k, u)
    assert state.dtype == torch.float32
    torch.testing.assert_close(state, u)
    stats = sensitivity(state, q, u[:, :8])
    assert stats["state_gain"].item() == 16
    assert stats["relative_gain"][0, 0].item() == 16
    assert stats["relative_gain"][0, 7].item() == 2
    assert stats["direct_gap"].item() == 0
    k[:, 1] = k[:, 0]
    state = write(k, u)
    assert check(q @ state, coefficients(k, q, 1 / 256), u) < 1e-5
    with pytest.raises(ValueError, match="expansion"):
        check(q @ state, coefficients(k, q, 1 / 64), u)


def test_common_hits_and_empty_subset():
    ci = Paired(2)
    x = np.arange(16).reshape(2, 8)

    def measures(hit, change):
        return {"accuracy": (hit, None), "before": (change, x < 8), "after": (change, x >= 8)}

    old = measures(x < 7, x == 1)
    new = measures(x < 5, x == 6)
    d = common_hits(old, new, ci)
    assert d["before"]["count"] == 5 and d["before"]["L_lost"] == 1 and d["before"]["T_lost"] == 0
    assert d["before"]["change"]["estimate"] == -0.2
    assert d["after"]["count"] == 0 and d["after"]["change"] is None


def test_pins_and_guard(tmp_path):
    r = {"checks": {a: {"scale": 2, "norm_check": {"scale": 3}} for a in ARMS}}
    p = plan.specification(r, {})
    assert p["comparison"] == {"L": 1 / 64, "T": 1 / 256}
    assert p["updates"] == p["train_passes"] == 0 and LIMIT == 900
    assert p["baseline_passes"] == 133 and p["dev_passes"] == 187
    root = tmp_path / "source"
    root.mkdir()
    (root / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="wrong receipt"):
        plan.admit_interference(root, {}, {})
    with pytest.raises(ValueError, match="outside inputs"):
        execute(Namespace(h2_interference=root, out=root / "new"))


def test_full_panel_and_parent_drift(tmp_path):
    args, *_ = rank_fixture(tmp_path)
    panel, site, source, prior, base, out, failed = [
        tmp_path / k for k in ("panel", "site", "source", "prior", "base", "out", "failed")
    ]
    for d in (panel, site, source, prior, base, out, failed):
        d.mkdir()
    ridge = tiny_parents(args, panel, site, source)
    inputs = (ridge, panel, site, source)
    assignment(*args, prior, Progress(prior), *inputs)
    ref = interference(*args, base, Progress(base), *inputs, prior)

    def run(folder):
        return generate(*args, folder, Progress(folder), *inputs, prior, base)

    r = run(out)
    assert r["frozen"] and r["baseline_verified"] and r["diagnostic_only"]
    assert r["decision"] == "stop_for_review" and r["updates"] == r["train_passes"] == 0
    assert r["dev_passes"] == 187 and sum(map(len, r["replay_sha256"].values())) == 1055
    assert len(r["files"]) == 13 and all(sha(out / k) == v for k, v in r["files"].items())
    assert all(sha(base / k) == v for k, v in ref["files"].items())
    journal = list(map(json.loads, (out / "progress.jsonl").read_text().splitlines()))
    mark = next(i for i, e in enumerate(journal) if e["phase"] == "baseline")
    assert journal[mark]["dev"] == 133 and not any(
        e["phase"] == "sensitivity" for e in journal[:mark]
    )
    s = read(panel / "dev.npz")
    a = "COMMON"
    new = {c: read(out / (a + "-" + c + ".npz")) for c in plan.NEW}
    old = {c: read(base / (a + "-" + c + ".npz")) for c in plan.OLD}
    res = recount(s, old, new)
    assert res == r["results"][a] and len(res["contrasts"]) == 7
    for c in plan.OLD:
        assert res["cells"][c] == ref["results"][a]["cells"][c]
    for c in plan.NEW:
        m = res["cells"][c]["full"]
        for side, path in m["paths"].items():
            pos = m["edits"]["positions"][side]
            assert sum(path.values()) == pos["count"]
            assert pos["flips"] == path["row_only"] + path["tail_only"] + path["both_changed"]
        row_hit = new[c]["row/top"] == s["values"][s["edited"]]
        assert m["conditions"]["row"]["top1"] == row_hit.sum()
    del new["TDRM"]["row/top"]
    with pytest.raises(ValueError, match="condition drift"):
        recount(s, old, new)
    old["LDRM"]["row/top"][0, 0] += 1
    np.savez(base / "COMMON-LDRM.npz", **old["LDRM"])
    with pytest.raises(ValueError, match="baseline replay"):
        run(failed)
    assert not list(failed.glob("*.npz"))
