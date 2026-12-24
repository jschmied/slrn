"""Offline crossover controls, including planted scoring, pairing, token and seal faults."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM

from slrn.adapter.stage2_trained_foldback import diagnostic as d
from slrn.adapter.stage2_trained_foldback import diagnostic_panel as dp


def fixture():
    labels = list(dp.CATEGORIES)
    tokens = {w: i for i, w in enumerate(labels + list(dp.PLACEHOLDER_OPTIONS), 1)}
    base = [0] * 67
    base[44] = 9788
    base[38:41] = [2, 8, 0]
    for j, w in zip(dp.OPTIONS, dp.PLACEHOLDER_OPTIONS, strict=True):
        base[j] = tokens[w]
    rows = []
    for i in range(4):
        order = labels[i:] + labels[:i]
        for task in range(4):
            ids = base.copy()
            ids[38:41] = [1, 0, 0]
            ids[58] = task % 2
            for j, w in zip(dp.OPTIONS, order, strict=True):
                ids[j] = tokens[w]
            rows.append({"rotation": i, "neutral": ids, "h2_number": 100, "options": order})
    return {
        "tokens": tokens,
        "h2_rows": rows,
        "val_h2_neutral": {"280": base},
        "val_contexts": [
            {"word": f"v{i % 80}", "ctx_idx": i, "gold": 10 + i % 80} for i in range(160)
        ],
        "h1_rows": [
            {
                "word": f"e{i}",
                "h1_id": i,
                "gold": 100 + i,
                "label": labels[i % 4],
                "pair_idx": i % 60,
            }
            for i in range(120)
        ],
        "candidates": {
            "val_copy": list(range(10, 90)),
            "copy": list(range(100, 220)),
            "category": [1, 2, 3, 4],
        },
    }


def test_only_options_task_and_record_change():
    p = fixture()
    arms = dp.layout(p)
    assert len(arms) == 28 and sum(len(a["gold"]) for a in arms.values()) == 3760

    def changes(a, b):
        return [
            i for i, (x, y) in enumerate(zip(arms[a]["ids"], arms[b]["ids"], strict=True)) if x != y
        ]

    assert changes("100-VP", "100-EP") == []
    assert changes("100-EP", "100-ER3") == list(dp.OPTIONS)
    assert changes("280-ER1", "280-EC1") == [58]
    assert changes("100-VR1", "280-VR1") == [38, 39]
    p["h2_rows"][4]["neutral"][59] = 42
    with pytest.raises(ValueError, match="anchor layout"):
        dp.layout(p)


def test_paired_flips_original_pairs_and_exact_threshold():
    p = fixture()
    scores = {}
    for name, spec in dp.layout(p).items():
        y = np.array(spec["gold"])
        scores[name] = {"gold": y, "top": y.copy(), "nll": np.zeros(len(y))}
    for i in range(4):
        scores[f"100-VR{i}"]["top"][:8] = -1
        scores[f"100-ER{i}"]["top"][:6] = -1
        # Carrier 60 belongs to pair 0, already failed. Carrier 66 fails pair 6.
        scores[f"100-EC{i}"]["top"][[60, 66]] = -1
    summary = dp.summarize(p, scores)
    r = summary["records"]["100"]
    assert r["contrast_pp"]["P"] == 5 and r["contrast_pp"]["W"] == 0
    assert summary["branch"] == "P1" and summary["guide"] == "record_sensitive"
    assert r["flips"]["V"] == {"losses": 32, "gains": 0, "comparisons": 640}
    assert r["all_four"] == {"hits": 212, "quartets": 240}
    assert r["category_hits_by_position_of_120"] == [118] * 4
    assert summary["records"]["280"]["all_four"]["hits"] == 240
    scores["100-VR0"]["top"][0] = 10
    assert dp.summarize(p, scores)["branch"] == "P0"


def test_contrast_identity_and_limits():
    c = dp.decompose(70, 50, 45, 50)
    assert c["P"] + c["W"] == c["fixed_gap"] == 20
    assert c["interaction"] == 25 and dp.guide([c, c]) == "cohort_specific"
    for rates, expected in [
        ((70, 60, 60, 50), "both"),
        ((60, 60, 50, 50), "word_generalization"),
        ((60, 50, 60, 50), "vary_real_lists"),
        ((50, 50, 50, 50), "unresolved"),
    ]:
        c = dp.decompose(*rates)
        assert dp.guide([c, c]) == expected


def test_tiny_qwen_cross_recount_and_resealed_corruption(tmp_path, monkeypatch):
    p = fixture()
    monkeypatch.setattr(d, "LAYOUT", d.digest(dp.layout(p)))
    torch.manual_seed(701)
    model = (
        Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=9800,
                hidden_size=8,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                intermediate_size=16,
                attn_implementation="sdpa",
            )
        )
        .bfloat16()
        .eval()
        .requires_grad_(False)
    )
    vecs = {k: torch.randn(len(rows), 8, dtype=torch.bfloat16) for k, rows in dp.cohorts(p).items()}
    files = {"layout.json": d.atomic(tmp_path / "layout.json", dp.layout(p))}
    d.cross(model, p, vecs, tmp_path, files, depth=1)
    summary = d.recount(tmp_path, p, files)
    assert summary["records"]["280"]["cells"]["VR"]["rows"] == 640
    path = tmp_path / "280-EC3.json"
    data = json.loads(path.read_text())
    data["batches"][0]["slot"] = "bad"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="evidence drift"):
        d.recount(tmp_path, p, files)
    files[path.name] = d.sha(path)
    with pytest.raises(ValueError, match="carrier reuse"):
        d.recount(tmp_path, p, files)


@pytest.mark.skipif("SLRN_TFB1" not in os.environ, reason="private tfb1 archive")
def test_sealed_inputs_and_report(tmp_path, monkeypatch):
    folder = Path(os.environ["SLRN_TFB1"])
    p = dp.sealed(folder)
    pin = d.digest(d.sources())
    model, _ = d.load_bridge_verified(
        folder / "adapter.safetensors", 1536, 64, "cpu", expected_sha=dp.BRIDGE
    )
    assert model.param_count() == 201280 and not any(t.requires_grad for t in model.parameters())
    if "SLRN_TOKENIZER" in os.environ:
        tok = d.Qwen2TokenizerFast.from_pretrained(
            os.environ["SLRN_TOKENIZER"], local_files_only=True
        )
        assert d.build(tok) == p
    files = {}
    for name, value in [
        ("plan.json", d.plan(p, pin)),
        ("layout.json", dp.layout(p)),
        ("anchors.json", {k: d.read(folder, k)[1]["logits_sha"] for k in ("val_copy", dp.FOLD)}),
    ]:
        files[name] = d.atomic(tmp_path / name, value)
    files["progress.jsonl"] = d.atomic(tmp_path / "progress.jsonl", {})
    # Exercise report/recount with synthetic logits, never a stand-in model result.
    monkeypatch.setattr(
        d.inf,
        "encode_h2_prefix_h10",
        lambda m, ids, depth: torch.zeros(len(ids), 67, 8, dtype=torch.bfloat16),
    )

    def fake_patch(m, h, v, slot, depth):
        x = torch.zeros(len(v), 152000)
        return x, {"slot": d.sha_tensor(v), "off_before": "a", "off_after": "a"}

    monkeypatch.setattr(d.inf, "run_h2_patch", fake_patch)
    d.cross(
        None,
        p,
        {k: torch.zeros(len(r), 8, dtype=torch.bfloat16) for k, r in dp.cohorts(p).items()},
        tmp_path,
        files,
    )
    summary = d.recount(tmp_path, p, files)
    d.atomic(tmp_path / "result.json", {"files": files, "summary": summary})
    report = d.verify_result(SimpleNamespace(out=tmp_path, tfb1=folder))
    assert report["records"]["100"]["contrast_pp"]["P"] == 0 and report["branch"] == "P0"
    a, meta = d.read(folder, "val_copy")
    a["top"][0] = -1
    with pytest.raises(ValueError, match="original replay"):
        d.match(folder, "val_copy", a, meta)


def test_replay_tiny_28_layer_and_reject_carrier_change(tmp_path, monkeypatch):
    from slrn.adapter.stage2_native_recon.adapters import ResidualRecon
    from slrn.adapter.stage2_trained_foldback.bridge import FoldbackBridge

    torch.manual_seed(7)
    model = (
        Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=256,
                hidden_size=8,
                num_hidden_layers=28,
                num_attention_heads=2,
                num_key_value_heads=1,
                intermediate_size=16,
                attn_implementation="sdpa",
            )
        )
        .bfloat16()
        .eval()
        .requires_grad_(False)
    )
    recon = ResidualRecon(8, rank=2).eval().requires_grad_(False)
    bridge = FoldbackBridge(8, rank=2).eval().requires_grad_(False)
    bridge.up.weight.normal_()
    bank = {"donor_keys": list("abcd")}
    h1 = [{**bank, "neutral": [3] * 65 + [i]} for i in range(4)]
    p = {
        "val_contexts": [
            {**bank, "ctx_idx": i, "neutral_h1": r["neutral"], "gold": 10 + i, "h2_number": 280}
            for i, r in enumerate(h1)
        ],
        "banks": [bank],
        "h1_rows": h1,
        "train_contexts": [],
        "h2_rows": [
            {"neutral": [4] * 67, "h1_id": i, "gold": base + i, "task": task}
            for i in range(4)
            for task, base in (("copy", 20), ("category", 30))
        ],
        "val_h2_neutral": {"280": [5] * 67},
        "short_donors": {k: {"ids": [6] * 8 + [i]} for i, k in enumerate("abcd")},
        "candidates": {
            k: list(range(b, b + 4)) for k, b in [("val_copy", 10), ("copy", 20), ("category", 30)]
        },
    }

    def save_ref(folder, stem, scores, meta):
        d.ex._save_arm(folder, {}, stem, scores, meta)
        return meta["logits_sha"]

    with monkeypatch.context() as mp:
        mp.setattr(d, "match", save_ref)
        _, anchors = d.replay(model, recon, bridge, p, tmp_path, float("inf"))
    vectors, replayed = d.replay(model, recon, bridge, p, tmp_path, float("inf"))
    assert replayed == anchors and d.inf.same(vectors["V"], vectors["E"])
    bridge.b_out.add_(1)
    with pytest.raises(ValueError, match="original replay failed"):
        d.replay(model, recon, bridge, p, tmp_path, float("inf"))
