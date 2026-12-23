"""Small synthetic causal paths. No snapshot, prior runs or GPU required."""

import json
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM

from slrn.adapter.lm_read.inputs import receipt
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_joint_readout.seals import atomic
from slrn.adapter.stage2_semantic_slot import experiment as ex
from slrn.adapter.stage2_semantic_slot import inference as inf
from slrn.adapter.stage2_semantic_slot import inputs, metrics, runner


def panel():
    rows = []
    donors = {}
    for i in range(960):
        noun = i // 16 * 2 + (i % 4) // 2 + 1
        cat = 121 + (noun - 1) % 4
        donor = i // 16 * 16 + (i % 4) // 2 * 2
        x = [0] * 44 + [noun] + [0] * 20 + [i % 2, 0]
        rows.append(
            {
                "true": x,
                "neutral": x[:44] + [0] + x[45:],
                "gold": cat if i % 2 else noun,
                "donor": donor,
                "label": cat,
                "rotation": i % 16 // 4,
                "position": i % 16 // 4,
                "order": str(i % 16 // 4),
                "provenance": "fresh",
            }
        )
        if i == donor:
            donors[str(i)] = {"C": [1] * 44 + x[44:], "D": [2] * 8 + x}
    return {
        "rows": rows,
        "choices": list(range(1, 125)),
        "donors": donors,
        "batch_starts": list(range(0, 960, 64)),
    }


def test_draw_and_ids():
    pairs = list(inputs.draw())
    assert len({w for pair, _ in pairs for _, w in pair}) == 120
    assert all(pair[0][0] != pair[1][0] and len(set(order)) == 4 for pair, order in pairs)
    with pytest.raises(ValueError):
        runner.admit("bad")
    p = panel()
    x, g = inf.inputs(p, 64, "G")
    assert np.array_equal(x, inf.inputs(p, 64, "T")[0][inf.indices(64)[0] - 64])
    assert np.array_equal(g[0], np.r_[0:44, 52:75])


def test_bootstrap_and_ties():
    idx = np.random.default_rng(42).integers(0, 60, (501, 60))
    interval = metrics.intervals(idx)
    x = (np.arange(60) % 9 - 4) / 8
    for v in (x, x[::-1], x - x):
        assert interval(v) == np.quantile(v[idx].mean(1), 0.05 / 180)
        assert interval(v, True) == np.quantile(v[idx].mean(1), [0.025, 0.975]).tolist()
    rates = {"copy": np.ones(60), "category": np.ones(60), "all_four": np.zeros(60)}
    assert metrics.gate(rates, rates, interval)["failed"] == [
        "all_four",
        "copy_gain",
        "category_gain",
    ]
    p = panel()
    chunks = [inf.record(p, i, torch.zeros(64, 125)) for i in p["batch_starts"]]
    a = ex.combine(chunks)
    metrics.check_scores(p, a)
    assert np.all(a["forced"] == np.tile([1, 121], 480))
    a["top"][0] = 1
    with pytest.raises(ValueError, match="logit"):
        metrics.check_scores(p, a)


def test_native_cpu_and_gap():
    torch.manual_seed(3)
    config = Qwen2Config(
        vocab_size=9800,
        hidden_size=16,
        num_hidden_layers=28,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        attn_implementation="sdpa",
    )
    model = Qwen2ForCausalLM(config).bfloat16().eval().requires_grad_(False)
    p = panel()
    text, t, c = inf.text_batch(model, p, 64)
    patch, tr = inf.patch_batch(model, p, 64, c)
    ex.check_patch(p, 64, text, t, patch, tr)
    assert len(tr["cells"]) == 58
    assert tr["cells"]["M0"]["logits"] == t["T"]["logits"]
    assert tr["cells"]["U26"]["before"] == tr["cells"]["N26"]["after"]
    assert tr["cells"]["M26"]["before"] == tr["cells"]["Z26"]["after"]
    # A position gap must leave attention to the preceding context intact.
    baseline = patch["G2"].copy()
    p["rows"][64]["true"][43] = 42
    g, _, _ = inf.encode(model, p, 64, "G")
    assert not np.array_equal(inf.bits(g[2][:, 44])[0], baseline[0])
    patch["blank2"][0, 0] ^= 1
    with pytest.raises(ValueError):
        ex.check_patch(p, 64, text, t, patch, tr)


def toy(monkeypatch, miss):
    def blocks(base, layers, h, pos):
        h = h.clone()
        if 20 in layers:
            noun = h[:, 44, 0].long()
            label = (noun - 1) % 4 + 121
            h[:, -1, 0] = noun if miss else torch.where(h[:, -2, 0] == 1, label, noun)
        return h

    def head(h):
        return torch.nn.functional.one_hot(h[:, 0].long(), 125).bfloat16() * 10

    monkeypatch.setattr(inf, "blocks", blocks)
    monkeypatch.setattr(inf, "gap_blocks", blocks)
    base = SimpleNamespace(
        layers=list(range(1, 29)), embed_tokens=lambda x: x[..., None].bfloat16(), norm=lambda x: x
    )
    return SimpleNamespace(model=base, lm_head=head, device="cpu")


@pytest.mark.parametrize("miss", [True, False])
def test_seal_replay(tmp_path, monkeypatch, miss):
    p = panel()
    model = toy(monkeypatch, miss)
    if miss:
        monkeypatch.setattr(inf, "patch_batch", lambda *a: pytest.fail("intervention after miss"))
    monkeypatch.setattr(ex, "draws", lambda: np.random.default_rng(181).integers(0, 60, (250, 60)))
    files = {"plan.json": atomic(tmp_path / "plan.json", {"test": True})}
    start = monotonic()
    r = ex.run(model, p, tmp_path, Progress(tmp_path), start + 600, files)
    assert len(r["sites"]) == 35 and "M0" not in r["sites"]
    if miss:
        assert r["missed_text_tasks"] == ["category"]
        assert set(r["sites"].values()) == {"not_run"} and not list(tmp_path.glob("patch*"))
    else:
        assert r["matched_depths"] == r["transfer_depths"] == [2, 6, 10, 14, 18]
        assert not r["by_depth"]["22"]["M"]["passed"]
        assert r["by_depth"]["22"]["U"]["copy"] == 0
        assert r["outcomes"]["M2"]["all_16"]["hits"] == 60
        assert r["outcomes"]["M26"]["tasks"]["copy"]["opponent_gold"]["hits"] == 480
        assert len(r["differences"]) == 28
    r.update(files=files, plan_sha256=files.pop("plan.json"))
    atomic(tmp_path / "result.json", r)
    (tmp_path / "worker-stack.log").touch()
    runner.finish(tmp_path, start, 0)
    report, _ = receipt(tmp_path, sha(tmp_path / "report.json"))
    assert report["sites"] == r["sites"]
    path = tmp_path / "text-0.json"
    d = json.loads(path.read_text())
    d["T"]["ids"] = "bad"
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="input replay"):
        ex.collect(tmp_path, p, not miss)


def test_matched_and_independent_must_share_depth():
    gates = {k: {"passed": k in {"T", "U2", "C6", "M14"}} for k in ("T", *inf.CELLS)}
    gates["T"]["missed_tasks"] = []
    result = metrics.decision({"gates": gates})
    assert result["matched_depths"] == [14] and not result["transfer_depths"]
    gates["M14"]["passed"] = False
    assert metrics.decision({"gates": gates})["interpretation"] == "matched_miss"
    del gates["D18"]
    with pytest.raises(ValueError, match="screen/patch"):
        metrics.decision({"gates": gates})
