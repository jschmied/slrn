"""Small random causal model and fabricated panels. No network or checkpoint."""

from time import monotonic

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM

from slrn.adapter.lm_read.inputs import receipt
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_joint_readout.seals import atomic
from slrn.adapter.stage2_override_routing import inference as inf
from slrn.adapter.stage2_override_routing import inputs, override, routing, runner
from slrn.adapter.stage2_override_routing import metrics as m
from slrn.adapter.stage2_override_routing.archive import Archive


def fake_panel(monkeypatch):
    def vocab(r, words):
        assert len(words) == len(set(words))
        return {w: i + 1 for i, w in enumerate(words)}

    monkeypatch.setattr(inputs, "vocabulary", vocab)
    monkeypatch.setattr(inputs, "pair", lambda *a: ([], []))
    monkeypatch.setattr(inputs, "donor", lambda *a: [])
    return inputs.routing(None)


def tiny():
    torch.manual_seed(42)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=9800,
            hidden_size=16,
            num_hidden_layers=28,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            attn_implementation="sdpa",
        )
    )
    model.lm_head = torch.nn.Linear(16, 256, bias=False)
    return model.bfloat16().eval().requires_grad_(False)


def archive(root):
    return Archive(root, Progress(root), monotonic() + 600, {})


def test_override_boundaries():
    q = np.ones((2, 36), bool)
    n = q.copy()
    t = np.ones((2, 2, 36), bool)
    n[0, 24:] = False
    t[0, 0, [0, 3, 6, 9]] = False
    gate = override.text_gate(q, n, t)
    assert not gate["failed"] and gate["eligible_count"] == 20
    t[0, 0, 1] = False
    assert "eligible" in override.text_gate(q, n, t)["failed"]
    ok = np.ones_like(t)
    ok[1, 0, :6] = False
    e = np.arange(36) < 20
    rev = np.zeros_like(t)
    rev[:, :, :4] = True
    assert override.gated_summary(ok, rev, e)["interpretation"] == "PASS"
    rev[:, :, 4] = True
    assert override.gated_summary(ok, rev, e)["interpretation"] == "MISS"


def test_family_swap_and_position_invariance(monkeypatch):
    p = fake_panel(monkeypatch)
    proto = {s["word"] for s in p["proto"]}
    rules = {tuple(s["rule"]) for s in p["proto"]}
    assert len(proto) == 32 and len(rules) == 4
    for f in p["families"]:
        assert not proto.intersection(s["word"] for s in f["sources"] + f["dest"])
        assert not rules.intersection(tuple(s["rule"]) for s in f["sources"])
    table = m.schedule(p)
    m.audit_schedule(p, **table)
    gold = table["gold"]
    y = np.arange(512).reshape(64, 4, 2)
    a = m.evaluate(gold, y, y, **table)
    assert a["strict"].all() and not a["changed"].any()
    wrong = m.evaluate((gold + 1) % 4, y, y, **table)
    assert not wrong["strict"].any() and wrong["changed"].any()
    z = m.evaluate(np.zeros_like(gold), y, y, **table)
    assert z["correct"].mean() == 0.25 and not z["strict"].any()
    arms = {"direct28": a, "directslot": z, "oracle": a, "text28": a}
    assert m.bounds(arms, 300)["interpretation"] == "PASS"
    arms["direct28"] = z
    assert m.bounds(arms, 300)["interpretation"] == "MISS"
    table["values"][0, 0, 0, 1, 1] = -1
    with pytest.raises(ValueError, match="bad lookup"):
        m.audit_schedule(p, **table)


def test_score_tie_and_archive(tmp_path):
    y = torch.zeros(3, 256)
    d = inf.score(y, [4, 2, 1], [4, 2, 1])
    inf.validate(d, [4, 2, 1], [4, 2, 1])
    assert (d["top"] == 0).all() and (d["forced"] == 1).all()
    d["top"][0] = 9
    with pytest.raises(ValueError, match="score mismatch"):
        inf.validate(d, [4, 2, 1], [4, 2, 1])
    store = archive(tmp_path)
    store.save("evidence", **d)
    with (tmp_path / "evidence.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="artifact drift"):
        store.read("evidence")


@torch.no_grad()
def test_native_replay_and_early_taps():
    model = tiny()
    x = torch.randint(0, 200, (4, 77))
    h, pos = inf.prefix(model, x.tolist(), 44)
    taps, z = inf.taps(model, h, pos)
    assert taps.shape == (4, 4, 16)
    n = inf.finish(model, h, pos)
    assert inf.same(n, inf.project(model, z))
    short, ks = inf.donors(model, x[:, :9].tolist(), True)
    y = inf.splice(h, short, 44, [])
    z, k = inf.kv_pass(model, y, pos, 44)
    assert not inf.same(k, ks)
    replay, _ = inf.kv_pass(model, h, pos, 44, k)
    a, b = inf.project(model, z), inf.project(model, replay)
    assert inf.compare(a, b, [1, 7])["equal"].all()
    assert inf.same(n, inf.finish(model, h, pos))
    with pytest.raises(IndexError):
        inf.kv_pass(model, h, pos, 44, k[:, :1])
    assert all(not l.self_attn.k_proj._forward_hooks for l in model.model.layers)


def test_calibration_and_recount(tmp_path, monkeypatch):
    table = m.schedule(fake_panel(monkeypatch))
    gold = table["gold"]
    labels = np.tile(np.arange(4), 8)
    vectors = np.repeat(np.eye(4)[labels, None], 4, axis=1)
    store = archive(tmp_path)
    store.save("prototypes", vectors=vectors, labels=labels)
    store.save("centroids", **m.calibrate(vectors, labels))
    q = np.repeat(np.eye(4)[gold.ravel(), None], 4, axis=1)
    q[:, 0] = np.eye(4)[0]
    for name in ("text", "direct", "empty"):
        routing.save_queries(store, name, q)
    y = np.arange(512).reshape(64, 4, 2)
    arms = {"direct": m.evaluate(gold, y, y, **table), "empty": m.evaluate(gold, y * 0, y, **table)}
    bound = m.bounds
    monkeypatch.setattr(m, "bounds", lambda x: bound(x, 200))
    a = routing.replay(store, table, y, y, arms, True)
    assert a == routing.replay(store, table, y, y, arms, False)
    assert a["interpretation"] == "PASS" and a["routes"]["direct18"]["strict"] == 1.0
    with pytest.raises(ValueError, match="degenerate"):
        m.calibrate(vectors * 0, labels)


def test_receipt_and_source(tmp_path):
    pin = runner.digest(runner.sources())
    runner.admit(pin)
    with pytest.raises(ValueError, match="drift"):
        runner.admit("bad")
    store = archive(tmp_path)
    store.begin("test")
    store.seal("text", {"pass": True})
    (tmp_path / "worker-stack.log").touch()
    plan = atomic(tmp_path / "plan.json", {"test": True})
    atomic(
        tmp_path / "result.json",
        {
            "screen": "A",
            "plan_sha256": plan,
            "files": store.files,
            "interpretation": "INCONCLUSIVE",
        },
    )
    runner.finish(tmp_path, monotonic(), 0)
    assert receipt(tmp_path, sha(tmp_path / "report.json"))[0]["worker_rc"] == 0


def test_override_stop_without_interventions(tmp_path, monkeypatch):
    queries = [{"Q": [1], "N": [1], "T": [[1], [1]]}] * 2
    panel = {
        "rows": [{"queries": queries, "prior": 2, "targets": [3, 4]}] * 36,
        "choices": [2, 3, 4],
    }
    monkeypatch.setattr(override, "prefix", lambda *a: (None, None))
    monkeypatch.setattr(override, "finish", lambda *a: torch.zeros(36, 5))
    result = override.run(None, panel, archive(tmp_path))
    assert result["gate"]["stable_count"] == 0 and not result["latent_run"]
    assert (tmp_path / "text.json").exists() and not (tmp_path / "donors.npz").exists()


@pytest.mark.parametrize(
    "a,b,oracle", [(False, False, False), (False, True, True), (True, True, False)]
)
def test_dependency_stops(tmp_path, monkeypatch, a, b, oracle):
    p = fake_panel(monkeypatch)
    monkeypatch.setattr(routing, "text", lambda *args: None)
    monkeypatch.setattr(routing, "text_gate", lambda *args: {"pass_A": a, "pass_B": b})

    def dest(model, p, store, dest):
        assert (store.out / "text.json").exists() and b

    monkeypatch.setattr(routing, "destination", dest)
    monkeypatch.setattr(routing, "oracle", lambda *args: ({"passed": oracle}, {}))
    result = routing.run(None, p, archive(tmp_path))
    assert not result["routing_run"] and result["interpretation"] == "INCONCLUSIVE"
    assert (tmp_path / "oracle.json").exists() == b
