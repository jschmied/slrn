from time import monotonic

import numpy as np
import pytest

pytest.importorskip("transformers")
import test_adapter_stage2_trained_foldback_v2 as base

from slrn import i008s as s
from slrn.adapter.stage2_trained_foldback import metrics as old


def test_inventory():
    pools = [p.split() for p in s.inputs.POOLS.values()]
    assert all(len(p) == 30 for p in pools)
    fresh = {w for pool in pools for w in pool}
    i = s.inputs.i
    assert len(fresh) == 120 and fresh.isdisjoint(
        i.build_exclusion_set(
            [w for pool in i.POOLS.values() for w in pool], i.build_word_splits()[1]
        )
    )


def test_guards():
    rows = [
        {
            "epoch": k,
            "val_sem_kl": float(k > 2),
            "guard": {"gate_passed": True, "integrity_passed": True},
        }
        for k in range(1, 13)
    ]
    assert s.choose(rows) == 1
    rows[0]["val_sem_kl"] = 1
    assert s.choose(rows) == 2
    rows[1]["guard"]["gate_passed"] = False
    assert s.choose(rows) == 1
    rows[2]["guard"]["integrity_passed"] = False
    with pytest.raises(ValueError):
        s.choose(rows)
    with pytest.raises(ValueError):
        s.choose(rows[:-1])


def test_joint():
    interval = s.m.intervals(s.m.draws(n_draws=200))
    a, b = np.ones(30), np.zeros(30)
    assert s.contrast(a, b, interval, "PASS")["passed"]
    assert not s.contrast(a, b, interval, "PARTIAL")["passed"]
    assert not s.contrast(a, a, interval, "PASS")["passed"]


def test_tiny_trajectory(tmp_path, monkeypatch):
    model = base.tiny_qwen(seed=47)
    recon = base.tiny_recon()
    panel, tok = base.compact_exit2b_panel("P1")
    panel["selection"] = {
        k: v for k, v in panel.items() if k.startswith("val_") or k == "candidates"
    }
    for k, v in {"IN_DEPTH": 2, "TAP_EARLY": 3, "TAP_LATE": 4, "BRIDGE_RANK": 4}.items():
        monkeypatch.setattr(s.e, k, v)
    monkeypatch.setattr(old, "VAL_COPY_FLOOR", 0.0)
    monkeypatch.setattr(old, "VAL_WRONG_Q_MAX", 1.01)
    files = {}
    hooks = s.Reselection(tmp_path, files)
    res = s.e.run(
        model,
        tok,
        panel,
        recon,
        tmp_path,
        base.Progress(tmp_path),
        monotonic() + 180,
        files,
        diag_decision=base._dummy_diag_decision("P1"),
        rank=4,
        epochs=12,
        n_draws=100,
        reselection=hooks,
    )
    assert res["eval_executed"] and len(list(tmp_path.glob("epoch-*.safetensors"))) == 13
    report = s.recount(tmp_path, panel, res)
    assert report["arms"]["HEAD"]["all_four"]["hits"] == 0
    assert not report["passed"]
    (tmp_path / "epoch-01.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError):
        hooks.reload(1, model)


def test_audit(tmp_path, monkeypatch):
    bridge = s.e.DualTapFoldbackBridge(16, rank=4)
    state = {k: v.detach().clone() for k, v in bridge.state_dict().items()}
    old, new = tmp_path / "old", tmp_path / "new"
    pin = s.e.save_bridge_atomic(old, state)
    monkeypatch.setattr(s, "HISTORICAL", pin)
    assert s.replay_audit(old, old, pin, 16, 4)["bitwise_equal"]
    state["lin.weight"][0, 0] += 1
    sha = s.e.save_bridge_atomic(new, state)
    audit = s.replay_audit(old, new, sha, 16, 4)
    assert not audit["bitwise_equal"] and audit["max_abs"] == pytest.approx(1)
    with pytest.raises(ValueError):
        s.replay_audit(new, new, sha, 16, 4)


def test_predraw_snapshot(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "i008s",
            "--smoke",
            "--snapshot",
            str(tmp_path / "missing"),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    monkeypatch.setattr(s.fs, "start", lambda *a, **kw: pytest.fail("claimed before tokenizer"))
    with pytest.raises(ValueError, match="snapshot directory"):
        s.main()
    (tmp_path / "missing").mkdir()

    def fail(*a, **kw):
        raise OSError("bad tokenizer")

    monkeypatch.setattr(s.r.Qwen2TokenizerFast, "from_pretrained", fail)
    with pytest.raises(OSError, match="bad tokenizer"):
        s.main()
