"""Offline boundary, matching, decision, and failure checks."""

import json
import time
from argparse import Namespace
from dataclasses import replace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from slrn.adapter.bench import Rendered
from slrn.adapter.s1_data import make_case, sample
from slrn.adapter.s1_fit import labels, optimizer
from slrn.adapter.s1_model import Adapter
from slrn.adapter.stable_address.inputs import WriteInput
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2 import metrics
from slrn.adapter.stage2.bridge import new_bridge, panel, retrieve, update
from slrn.adapter.stage2.experiment import preflight
from slrn.adapter.stage2.inputs import histories, teacher, teacher_inputs
from slrn.adapter.stage2.runner import execute


def tiny(split, n):
    cases, writers = [], []
    for i in range(n):
        h = sample("train", i) if split == "train" else histories_for_tests[split][i]
        tokens = tuple(v for j, label in enumerate(h.labels) for v in (j + 1, label + 20, 7))
        edited = list(tokens)
        edited[3 * h.queries[h.change] + 1] = h.new + 20
        seq = tuple((1, j + 1, 3) + (4,) * (j % 2) for j in range(16))
        row = Rendered(
            tokens,
            tuple(edited),
            tuple(range(1, 48, 3)),
            (11,) * 5,
            tuple(seq[j] for j in h.queries),
            tuple(h.labels[q] for q in h.queries),
            h.change,
            h.new,
        )
        cases.append(make_case(i, h, row, 7))
        writers.append(WriteInput(53, seq))
    return cases, writers


histories_for_tests = histories()


def setup_tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(65)
    model = (
        Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=600,
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=6,
                num_attention_heads=4,
                num_key_value_heads=2,
                tie_word_embeddings=True,
                attn_implementation="sdpa",
            )
        )
        .bfloat16()
        .eval()
        .requires_grad_(False)
    )
    head = Adapter(model, "COMMON").eval().requires_grad_(False)
    probes = {
        "COMMON": {"v_mean": torch.zeros(8)},
        "address": {"query": torch.randn(8, 32), "query_mean": torch.zeros(32)},
    }
    ref = new_bridge(model, 1.0).eval().requires_grad_(False)
    return model, head, probes, ref


def test_teacher_scope_positions_and_freshness():
    assert histories() == histories_for_tests
    cases, _ = tiny("train", 2)
    x, p, e = teacher_inputs(cases, "cpu")
    assert len(x) == 16 and p[0, 47:50].tolist() == [47, 53, 54]
    assert x[0, : e[0] + 1].tolist() == list(cases[0].row.original + cases[0].row.suffixes[0])
    for split in ("dev", "calibration"):
        with pytest.raises(ValueError, match="teacher"):
            teacher_inputs(tiny(split, 1)[0], "cpu")
    with pytest.raises(ValueError, match="teacher"):
        teacher_inputs([replace(cases[0], index=1)], "cpu")


def test_memory_substitution():
    k = torch.eye(16).repeat(2, 1, 1)
    k[1] = k[1].roll(3, 0)
    q = torch.eye(16)[:8].repeat(2, 1, 1)
    v = torch.arange(32).view(2, 16, 1).expand(-1, -1, 16).float() + 0.001
    reads, slots, size = retrieve(k, q, {"original": v, "wrong": v.flip(1), "edited": v + 1})
    assert size == 1024
    assert slots["own"][0].tolist() == list(range(8))
    assert slots["other"][0].tolist() == list(range(3, 11))
    assert reads["other"][0, 0, 0] == 19
    assert reads["wrong"][0, 1, 0] == 14
    assert reads["shuffled"][0, 1, 0] == v[0, 0, 0].bfloat16().float()
    assert reads["original"][0, 1, 0] == 1 and reads["edited"][0, 1, 0] == 2
    assert not reads["zero"].any()


def test_real_qwen_and_budget(tmp_path):
    model, head, probes, ref = setup_tiny()
    sets = {k: tiny(k, 16) for k in ("calibration", "train")}
    ids = torch.arange(20, 532)
    log = Progress(tmp_path)
    with pytest.raises(ValueError, match="preflight cost"):
        preflight(model, head, probes, sets, ids, ref, tmp_path, log, time.monotonic())
    r = json.loads((tmp_path / "preflight.json").read_text())
    assert not r["admitted"] and r["ratios"]["H"]["ratio"] == pytest.approx(
        r["ratios"]["L"]["ratio"]
    )
    assert r["checks"]["C"]["update"]["alignment"] > 0
    assert r["checks"]["C"]["update"]["ce"] == r["checks"]["B"]["update"]["ce"]
    assert r["checks"]["C"]["update"]["gradient"] != r["checks"]["B"]["update"]["gradient"]
    cases, writers = sets["train"]
    t = teacher(model, cases)
    x, p, e = teacher_inputs(cases, "cpu")
    assert not t.requires_grad
    # Compute independently with a 4-D triangle. Position jumps must not
    # create a packed-sequence boundary hiding the factual prefix.
    keep = torch.ones(x.size(1), x.size(1), dtype=torch.bool).tril()[None, None]
    ref = model.model(
        x[:16],
        position_ids=p[:16],
        use_cache=False,
        attention_mask=(torch.arange(x.size(1))[None, :] <= e[:16, None]),
    ).last_hidden_state
    assert torch.equal(t[:16], ref[torch.arange(16), e[:16]])
    changed = x[:16].clone()
    changed[:, :48] = 0
    altered = model.model(
        changed, position_ids=p[:16], use_cache=False, attention_mask={"full_attention": keep}
    ).last_hidden_state
    assert not torch.equal(t[0], altered[0, e[0]])
    assert all(p.grad is None for p in model.parameters())
    bank = panel(model, head, probes, cases, writers, False, log)
    b = new_bridge(model, 1.0)
    with pytest.raises(ValueError, match="teacher scope"):
        update(
            model,
            bank.questions["L"][0],
            "B",
            b,
            bank.signals["original"],
            labels(cases, ids),
            optimizer(b),
            0,
            t,
        )


def test_paired_controls_and_order(monkeypatch):
    monkeypatch.setattr(metrics, "DRAWS", 2000)
    slot = np.tile(np.arange(8), (16, 1))
    gold = np.ones_like(slot)
    new = gold.copy()
    new[:, 3] = 2
    data = {"gold": gold, "new_gold": new, "target": slot, "selected": slot}
    for arm, m in zip(metrics.ARMS, (7, 2, 4, 6), strict=True):
        for k in [*(str(i) for i in metrics.CHECKS), "edited", *metrics.CONTROLS]:
            y = (slot < m).astype(int)
            if k in metrics.CONTROLS:
                y[:] = 0
            if k == "edited":
                y[:, 3] = 2
                y[:, 4] = 0
            data[arm + "/" + k + "/top"] = y
            data[arm + "/" + k + "/ce"] = gold.astype(float)
    r = metrics.recount(data)
    assert r["decision"] == "multi_fact_and_paraphrase"
    assert len(r["bounds"]) == 23 and len(r["paired"]) == 12
    assert r["rows"]["C"]["strict"]["hits"] == 16 and r["rows"]["A"]["strict"]["hits"] == 0
    assert r["rows"]["C"]["later"]["lost"] == 16 and r["rows"]["C"]["earlier"]["flips"] == 0
    assert r["paired"]["C-KV"]["effect"] == -0.125
    r["bounds"]["C-B"]["margin"] = 0
    assert metrics.decision(r["bounds"]) == "borderline_second_seed"
    data["C/wrong/top"] = data["C/64/top"]
    assert metrics.recount(data)["decision"] == "diagnose_write_carry_readout"


def test_output_guard(tmp_path):
    args = Namespace(out=tmp_path / "nested", p3_load=tmp_path)
    with pytest.raises(ValueError, match="outside inputs"):
        execute(args)
    args.p3_load = tmp_path / "source"
    args.p3_load.mkdir()
    (args.p3_load / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="worker rc"):
        execute(args)
    assert (args.out / "interrupted.json").exists() and not (args.out / "report.json").exists()
    with pytest.raises(FileExistsError):
        execute(args)
