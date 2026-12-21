"""Intervention direction, replay barriers, conditioning, paths and receipts."""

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
from slrn.adapter.h2_interference import protocol as plan
from slrn.adapter.h2_interference.experiment import ARMS, generate
from slrn.adapter.h2_interference.metrics import partition, recount
from slrn.adapter.h2_interference.reads import check, coefficients, lower, replace_row
from slrn.adapter.h2_interference.runner import LIMIT, execute
from slrn.adapter.site_scale.capture import read
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress


def test_slot_and_tail():
    k = torch.eye(16).repeat(2, 1, 1)
    q = k[:, :8]
    u = torch.arange(96, dtype=torch.float).view(2, 16, 3)
    v = u.clone()
    e = torch.tensor([2, 4])
    v[0, 2:] += 1
    v[1, 4:] -= 2
    m = replace_row(u, v, e)
    assert torch.equal((m != u).any(-1), torch.arange(16)[None] == e[:, None])
    torch.testing.assert_close(q @ lower(k, m), m[:, :8])
    k[:, 3] = k[:, 2]
    a = coefficients(k, q, plan.LOW)
    assert a[0, 2, 3] > 0.49
    assert check(q @ lower(k, m), a, m) < 1e-5
    with pytest.raises(ValueError, match="expansion"):
        check(q @ lower(k, v), a, m)
    v[0, 0] += 1
    with pytest.raises(ValueError, match="noncausal"):
        replace_row(u, v, e)


def test_partition():
    x = np.array([0] * 6)
    y = np.array([0, 1, 0, 1, 1, 0])
    z = np.array([0, 1, 1, 0, 2, 1])
    assert partition(x, y, z, np.arange(6) < 5) == {
        "stable": 1,
        "row_only": 1,
        "tail_only": 1,
        "cancelled": 1,
        "both_changed": 1,
    }


def test_receipt_and_output_guard(tmp_path):
    r = {"checks": {a: {"scale": 2, "norm_check": {"scale": 3}} for a in ARMS}}
    p = plan.specification(r, {})
    assert p["lower_ridge"] == 1 / 64 and p["ridge"] == 1 / 16
    assert p["updates"] == p["train_passes"] == 0 and LIMIT == 900
    assert p["baseline_passes"] == 70 and p["dev_passes"] == 133
    root = tmp_path / "source"
    root.mkdir()
    (root / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="wrong receipt"):
        plan.admit_assignment(root, {}, {})
    with pytest.raises(ValueError, match="outside inputs"):
        execute(Namespace(h2_assignment=root, out=root / "new"))


def test_replay_and_recount(tmp_path):
    args, *_ = rank_fixture(tmp_path)
    panel, site, source, prior, out, failed = [
        tmp_path / k for k in ("panel", "site", "source", "prior", "out", "failed")
    ]
    for d in (panel, site, source, prior, out, failed):
        d.mkdir()
    ridge = tiny_parents(args, panel, site, source)
    assignment(*args, prior, Progress(prior), ridge, panel, site, source)

    def run(folder):
        return generate(*args, folder, Progress(folder), ridge, panel, site, source, prior)

    r = run(out)
    assert r["frozen"] and r["baseline_verified"] and r["diagnostic_only"]
    assert r["decision"] == "stop_for_review" and r["updates"] == r["train_passes"] == 0
    assert r["dev_passes"] == 133 and sum(map(len, r["replay_sha256"].values())) == 516
    assert len(r["files"]) == 22 and all(sha(out / k) == v for k, v in r["files"].items())
    journal = list(map(json.loads, (out / "progress.jsonl").read_text().splitlines()))
    mark = next(i for i, e in enumerate(journal) if e["phase"] == "baseline")
    assert journal[mark]["dev"] == 70 and not any(e["phase"] == "intervene" for e in journal[:mark])
    s = read(panel / "dev.npz")
    a = "COMMON"
    new = {c: read(out / (a + "-" + c + ".npz")) for c in plan.CELLS}
    old = {c: read((prior if c == "DRM" else source) / (a + "-" + c + ".npz")) for c in plan.PATHS}
    res = recount(s, old, new)
    assert res == r["results"][a]
    assert len(res["contrasts"]) == 7
    for c in plan.CELLS:
        m = res["cells"][c]["full"]
        for side, path in m["paths"].items():
            pos = m["edits"]["positions"][side]
            assert sum(path.values()) == pos["count"]
            assert pos["flips"] == path["row_only"] + path["tail_only"] + path["both_changed"]
        row_hit = new[c]["row/top"] == s["values"][s["edited"]]
        assert m["conditions"]["row"]["top1"] == row_hit.sum()
    del new["DRM"]["row/top"]
    with pytest.raises(ValueError, match="condition drift"):
        recount(s, old, new)
    old["DRM"]["edited/top"][0, 0] += 1
    np.savez(prior / "COMMON-DRM.npz", **old["DRM"])
    with pytest.raises(ValueError, match="baseline replay"):
        run(failed)
    assert not list(failed.glob("*.npz"))
