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
from slrn.adapter.stage2_slot_patch import experiment as ex
from slrn.adapter.stage2_slot_patch import inference as inf
from slrn.adapter.stage2_slot_patch import inputs, metrics, runner


def panel():
    rows = []
    blank = []
    for i, pair in enumerate(inputs.pairs()):
        for j in (0, 1):
            blank.append({"ids": [31, 5, 6 + j, 8]})
        for a, w in enumerate(pair):
            for j in (0, 1):
                rows.append(
                    {
                        "ids": [31, 1 + 2 * a, 6 + j, 8],
                        "neutral": 2 * i + j,
                        "word": inputs.WORDS.index(w),
                        "gold": 1 + 2 * a + j,
                        "donor": 4 * i + 2 * a,
                    }
                )
    return {
        "true": rows,
        "neutral": blank,
        "positions": list(range(4)),
        "letters": list(range(1, 27)),
        "slot": 1,
        "batch_starts": list(range(0, 512, 64)),
    }


def test_registered_pairs():
    ps = inputs.pairs()
    assert len({w for p in ps for w in p}) == 256
    assert [sum(len(a) == n for a, b in ps) for n in (4, 5, 6)] == [56, 42, 30]
    assert all(len(a) == len(b) and len({a[0], a[-1], b[0], b[-1]}) == 4 for a, b in ps)
    assert ps == inputs.pairs()
    with pytest.raises(ValueError):
        runner.admit("wrong")


def test_gate_and_paired_sampling():
    rng = np.random.default_rng(42)
    idx = rng.integers(0, 128, (1000, 128))
    full = np.ones(128)
    half = (np.arange(128) % 2).astype(float)
    r = {"first": full, "last": full, "all_four": half}
    g = metrics.gate(r, {"first": full, "last": 1 - half}, idx)
    assert g["failed"] == ["all_four", "first_gain"]
    assert g["checks"]["all_four"]["lower"] == np.quantile(half[idx].mean(1), 0.05 / 15)
    assert g["checks"]["last_gain"]["lower"] == g["checks"]["all_four"]["lower"]
    assert metrics.interval(half - half, idx, [0.025, 0.975]) == [0.0, 0.0]


def test_real_blocks_controls_and_leak_detection():
    torch.manual_seed(31)
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=28,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        attn_implementation="sdpa",
    )
    model = Qwen2ForCausalLM(config).bfloat16().eval().requires_grad_(False)
    p = panel()
    _, trace, c = inf.text_batch(model, p, 0)
    before = c["N", 14].clone()
    data, checks = inf.patch_batch(model, p, 0, c)
    assert inf.same(before, c["N", 14])
    assert checks["P0"]["logits"] == trace["T"]["logits"]
    assert checks["P14"]["before"] == checks["N14"]["after"]
    assert checks["P26"]["before"] == checks["N26"]["after"]
    assert data["donors"].tolist() == [i - i % 2 for i in range(64)]
    c["T", 14].view(torch.int16)[1, 1, 0] ^= 1
    with pytest.raises(ValueError, match="instruction"):
        inf.check_prefix(c["T", 14], c["N", 14], 1)
    c["T"].view(torch.int32)[0, 0] ^= 1
    with pytest.raises(ValueError, match="full-logit"):
        inf.patch_batch(model, p, 0, c)


def toy(monkeypatch, miss):
    # A single causal read at layer 20. Injecting after layer 26 cannot affect it.
    def blocks(base, layers, h, pos):
        h = h.clone()
        if 20 in layers:
            h[:, -1] = h[:, 1]
            if not miss:
                h[:, -1] += h[:, 2] - 6
        return h

    def head(h):
        return torch.nn.functional.one_hot(h[:, 0].long(), 32).bfloat16() * 10

    monkeypatch.setattr(inf, "blocks", blocks)
    base = SimpleNamespace(
        layers=list(range(1, 29)), embed_tokens=lambda x: x[..., None].bfloat16(), norm=lambda x: x
    )
    return SimpleNamespace(model=base, lm_head=head, device="cpu")


@pytest.mark.parametrize("miss", [True, False])
def test_seal_stop_and_patch_recount(tmp_path, monkeypatch, miss):
    model = toy(monkeypatch, miss)
    p = panel()
    monkeypatch.setattr(
        ex, "draws", lambda: np.random.default_rng(164).integers(0, 128, (200, 128))
    )
    if miss:
        monkeypatch.setattr(inf, "patch_batch", lambda *a: pytest.fail("patched after miss"))
    files = {"plan.json": atomic(tmp_path / "plan.json", {"synthetic": True})}
    start = monotonic()
    result = ex.run(model, p, tmp_path, Progress(tmp_path), start + 600, files)
    assert result["gates"]["T"]["passed"] != miss
    if miss:
        assert result["sites"] == {"P14": "not_run", "P26": "not_run"}
        assert result["missed_text_instructions"] == ["last"]
        assert not list(tmp_path.glob("patch*"))
    else:
        assert result["sites"] == {"P14": "pass", "P26": "miss"}
        assert result["differences"]["P14_minus_P26"]["joint_all_four"]["10"] == 128
        assert result["outcomes"]["P14"]["pairs"]["instruction_A"]["joint"]["11"] == 128
        assert result["outcomes"]["P26"]["overall"]["hits"] == 0
        assert result["nominated"] == ["P14"]
    result.update(plan_sha256=files.pop("plan.json"), files=files)
    atomic(tmp_path / "result.json", result)
    (tmp_path / "worker-stack.log").touch()
    runner.finish(tmp_path, start, 0)
    r, _ = receipt(tmp_path, sha(tmp_path / "report.json"))
    assert r["gates"] == result["gates"]
    f = tmp_path / "text-0.json"
    d = json.loads(f.read_text())
    d["prefix"]["14"]["instruction_equal"] = False
    f.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="prefix"):
        ex.collect(tmp_path, p, not miss)


def test_ties_and_tamper():
    p = panel()
    p["letters"].reverse()
    rows = inf.record(p, 0, torch.zeros(64, 32))
    a = {k: np.concatenate([v] * 8) for k, v in rows.items()}
    metrics.check_scores(p, a)
    assert (a["top"] == 0).all() and (a["forced"] == 1).all()
    assert (a["ties"] == 32).all()
    a["top"][0] = 1
    with pytest.raises(ValueError, match="logit"):
        metrics.check_scores(p, a)
