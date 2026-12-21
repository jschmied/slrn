"""State-only LM reads, paired dual gates and the disk admission boundary."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

hf = pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from safetensors.torch import load_file
from test_adapter_selection import examples

from slrn.adapter.addressing.inputs import indices
from slrn.adapter.addressing.polarity import ARMS
from slrn.adapter.interference.inputs import load
from slrn.adapter.lm_read.experiment import generate, privileged
from slrn.adapter.lm_read.inputs import admit, receipt
from slrn.adapter.lm_read.metrics import contrast, report
from slrn.adapter.lm_read.model import Bridge, encode, memory
from slrn.adapter.s1_model import Adapter
from slrn.adapter.selection.runner import generate as selection
from slrn.adapter.stable_address.inputs import WriteInput
from slrn.adapter.stable_address.panel import predict
from slrn.adapter.stage0 import save, sha
from slrn.adapter.stage1 import Progress


def test_model_path(tmp_path):
    torch.manual_seed(65)
    model = (
        hf.Qwen2ForCausalLM(
            hf.Qwen2Config(
                vocab_size=600,
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                tie_word_embeddings=True,
                attn_implementation="sdpa",
            )
        )
        .to(torch.bfloat16)
        .eval()
        .requires_grad_(False)
    )
    heads = {a: Adapter(model, a).eval().requires_grad_(False) for a in ARMS}
    dev = examples(False)
    train = examples(True)
    sets = {"dev": dev, "calibration": train, "probe": train * 2, "train": train * 2}
    seq = tuple((1,) * (q % 3) + (q + 1, 3) for q in range(16))
    writers = {
        k: [WriteInput(len(c.row.original) + len(c.row.gap), seq) for c in cs]
        for k, cs in sets.items()
    }
    sets["alternate"] = [
        replace(c, row=replace(c.row, suffixes=tuple((9,) + s for s in c.row.suffixes)))
        for c in dev
    ]
    log = Progress(tmp_path)
    selection(model, heads, train, dev, tmp_path, log)
    probes, _ = load(tmp_path, "cpu")
    old = indices(dev)
    old["edited"] = np.asarray([c.targets("edited") for c in dev])
    bank = encode(model, probes["address"], dev, writers["dev"], True, log)
    rows = {
        s: {a: heads[a].value(t.float()) - probes[a]["v_mean"] for a in ARMS}
        for s, t in bank.values.items()
    }
    predict(old, bank.keys, bank.query, rows, probes)
    values = torch.arange(20, 532)
    with pytest.raises(ValueError, match="gates not sealed"):
        privileged(model, None, None, None, None, None, None, tmp_path, "GADD")
    prev, root = None, None
    for mode in ("preflight", "screen", "word-order"):
        out = tmp_path / mode
        out.mkdir()
        result = generate(
            mode, model, heads, probes, old, sets, writers, values, out, Progress(out), prev, root
        )
        json.dumps(result, allow_nan=False)
        assert result["updates"] == (6 if mode == "screen" else 0)
        assert result["frozen"] and result["stable_reproduced"]
        assert all(sha(out / k) == v for k, v in result["files"].items())
        for a, t in result["arms"].items():
            assert not any(t["anchor_drift"].values())
            if mode == "preflight":
                assert t["disposable_steps"] == 2 and t["checks"]["gradient_error"] <= 1.0e-4
                assert not list(out.glob("*.safetensors"))
                continue
            assert t["zero_verified"]
            assert all(
                t[s]["gate"]["limits"]["strict"]["denominator"] == 16
                for s in ("restricted", "full")
            )
            if mode == "screen":
                w = load_file(out / f"{a}.safetensors")
                assert set(w) == {"weight"} and not torch.equal(w["weight"], Bridge(model).weight)
                assert "privileged" in t and "privileged" not in (out / "gates.json").read_text()
            else:
                assert "vs_exact" in t and not list(out.glob("*.safetensors"))
        prev, root = result, out
    reads, _ = memory(bank, heads["GADD"], probes["GADD"]["v_mean"])
    assert not reads["zero"].any()
    assert not torch.equal(reads["original"], reads["shuffle"])


def scores(cases):
    rows = {}
    values = np.arange(100, 612)
    for side in ("original", "edited", "wrong", "off", "shuffle"):
        rows[side] = []
        for c in cases:
            y = np.array(c.targets(side))
            if side in ("off", "shuffle"):
                y = (y + 1) % 512
            row = {"index": c.index}
            for space, top in (("restricted", y), ("full", values[y])):
                row[space] = {"top": top.tolist(), "nll": [2.0 if side == "off" else 1.0] * 8}
                if side == "wrong":
                    row[space]["original_nll"] = [3.0] * 8
            rows[side].append(row)
    return rows, values


def test_full_ids_and_wrong_collisions():
    cs = examples(False)
    # Force exactly one extra accidental collision.
    c = cs[0]
    q = c.history.queries[0]
    labels = list(c.history.labels)
    labels[c.permutation[q]] = labels[q]
    cs[0] = replace(c, history=replace(c.history, labels=tuple(labels)))
    rows, values = scores(cs)
    res = report(cs, rows, values)
    assert res["passed"]
    assert res["full"]["gate"]["limits"]["gain_wrong"]["denominator"] < 128
    assert res["binding_nll"]["full"]["wrong_original"]["estimate"] == 2
    for row in rows["original"]:
        row["full"]["top"] = [0] * 8
    failed = report(cs, rows, values)
    assert failed["restricted"]["gate"]["passed"] and not failed["passed"]
    assert contrast(cs, rows["original"], rows["edited"], values)["full"]["recovered"] == 112
    with pytest.raises(ValueError, match="condition"):
        report(cs, dict(rows, privileged=rows["original"]), values)


def test_receipt_guards(tmp_path):
    with pytest.raises(ValueError, match="required"):
        admit("screen", None, None, {})
    save(tmp_path / "plan.json", {"mode": "screen", "common": {}})
    save(tmp_path / "data.json", {})
    arms = {
        a: {s: {"gate": {"passed": s == "restricted"}} for s in ("full", "restricted")}
        for a in ARMS
    }
    r = {
        "mode": "screen",
        "plan_sha256": sha(tmp_path / "plan.json"),
        "files": {"data.json": sha(tmp_path / "data.json")},
        "frozen": True,
        "controls_checked": True,
        "stable_reproduced": True,
        "arms": arms,
        "decision": "word_order_eligible",
        "updates": 354,
    }
    save(tmp_path / "completed.json", r)
    r["completed_sha256"] = sha(tmp_path / "completed.json")
    save(tmp_path / "report.json", r)
    digest = sha(tmp_path / "report.json")
    with pytest.raises(ValueError, match="dual-space"):
        admit("word-order", tmp_path, digest, {})
    with pytest.raises(ValueError, match="predecessor"):
        admit("screen", tmp_path, digest, {})
    (tmp_path / "data.json").write_text("changed")
    with pytest.raises(ValueError, match="artifact"):
        receipt(tmp_path, digest)
    (tmp_path / "interrupted.json").touch()
    with pytest.raises(ValueError, match="interrupted"):
        receipt(tmp_path, digest)


def test_word_order_rebuilds_both_gates(tmp_path):
    from slrn.adapter.lm_read.inputs import verify_pass

    cases = examples(False)
    rows, ids = scores(cases)
    arm = report(cases, rows, ids)
    previous = {"arms": {a: arm for a in ARMS}, "passes": list(ARMS)}
    save(tmp_path / "off.json", rows.pop("off"))
    for a in ARMS:
        save(tmp_path / f"{a}-final.json", rows)
    verify_pass(tmp_path, previous, cases, ids.tolist())
    for item in rows["original"]:
        item["full"]["top"] = [0] * 8
    (tmp_path / "GADD-final.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="gate replay"):
        verify_pass(tmp_path, previous, cases, ids.tolist())


def test_isolated_failed_worker(tmp_path):
    from argparse import Namespace

    from slrn.adapter.lm_read.runner import execute

    src = tmp_path / "missing"
    args = Namespace(
        mode="preflight",
        snapshot=src,
        screen=src,
        selection=src,
        stable_address=src,
        previous=None,
        receipt_sha256=None,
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
