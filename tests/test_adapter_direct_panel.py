"""Diagnostic-only intervention sites, controls, ordered schedules and receipts."""

import json
from argparse import Namespace

import numpy as np
import pytest
import torch

hf = pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from test_adapter_lm_ranks import rank_fixture
from test_adapter_selection import examples

from slrn.adapter.direct_fit.experiment import generate as direct_fit
from slrn.adapter.direct_panel import fit, metrics, sites
from slrn.adapter.direct_panel.experiment import generate
from slrn.adapter.direct_panel.protocol import GRID, LONG, TINY, admit, check_sample, specification
from slrn.adapter.direct_panel.runner import LIMIT, execute
from slrn.adapter.s1_fit import labels, optimizer
from slrn.adapter.s1_model import cache
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress


def test_registration():
    plan = specification()
    assert LIMIT == 1500 and len(set(GRID)) == 12
    assert plan["tiny"] == [
        "M-linear",
        "L-linear",
        "N-linear",
        "H-linear",
        "M-random",
        "M-double",
        "M-factor",
        "M-silu",
        "L-factor",
        "L-silu",
        "H-factor",
        "H-silu",
    ]
    assert TINY == (0, 59, 102, 118) and LONG == (59, 118, 177, 220, 236)
    assert plan["updates"] == len(GRID) * 118 + 3 * 236 == 2124
    assert plan["tiny_passes"] == 1 + 12 * (len(TINY) + 3) == 85
    assert plan["dev_passes"] == 1 + 3 * (1 + len(LONG) + 3) == 28
    assert plan["diagnostic_only"] and plan["long"] == ["GADD", "GDELTA", "COMMON"]
    with pytest.raises(ValueError, match="sample drift"):
        check_sample(examples(True))


def test_distinct_boundaries_and_initialization():
    torch.manual_seed(65)
    model = (
        hf.Qwen2ForCausalLM(
            hf.Qwen2Config(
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
        .to(torch.bfloat16)
        .eval()
        .requires_grad_(False)
    )
    cases = examples(True)
    cached = cache(model, cases).questions
    q = sites.prefixes(model, [cached])
    assert [sites.boundary(model, s) for s in "MLNH"] == [3, 4, 6, 6]
    for left, right in zip("MLN", "LNH", strict=True):
        assert not torch.equal(q[left][0].hidden, q[right][0].hidden)
    v = torch.randn(16, 8, 8)
    values = torch.arange(20, 532)
    init = sites.PanelBridge(model, "linear")
    ratio = sites.diagnostics(init, cached.delimiters(), v)["ratio"]
    prior = {"calibration": {"scale": 1.0}, "initial_ratios": {"direct": ratio}}
    weights = {}
    for site, kind in GRID:
        question = q[site][0]
        b, info = sites.initialize(model, site, kind, question.delimiters(), v, prior)
        assert info["ratio"] == pytest.approx(ratio * (2 if kind == "double" else 1))
        assert torch.equal(b.weight, init.weight) == (kind != "random")
        checks = sites.verify(model, site, b, question, v, cases, values)
        assert max(checks["gradient_errors"].values()) <= 1.0e-4
        if kind in ("factor", "silu"):
            assert torch.equal(b.A, weights.setdefault("A", b.A.detach().clone()))
            assert torch.count_nonzero(b.B) == 0
            opt = optimizer(b)
            for i in range(2):
                row = fit.update(model, question, site, b, v, labels(cases, values), opt, i, 118)
                assert (row["gradients"]["A"] == 0) == (i == 0)
            assert torch.count_nonzero(b.B) > 0
    assert all(p.grad is None for p in model.parameters())


def test_complete_panel_short_cpu_fixture(tmp_path, monkeypatch):
    # Keep every scoring path. Use fewer optimizer steps for this CPU test only.
    for module in (fit, metrics):
        monkeypatch.setattr(module, "TINY", (0, 1, 2, 3))
        monkeypatch.setattr(module, "LONG", (1, 2, 3, 5, 6))
    args, screen, lm, ranks, _ = rank_fixture(tmp_path)
    root = tmp_path / "prior"
    root.mkdir()
    prior = direct_fit(*args, root, Progress(root), screen, lm, ranks)
    model, heads, probes, _, sets, _, values = args
    sets = {**sets, "train": sets["train"] + sets["train"][:16]}
    out = tmp_path / "panel"
    out.mkdir()
    res = generate(model, heads, probes, sets, values, out, Progress(out), prior, root)
    assert res["decision"] == "stop_for_review" and res["diagnostic_only"] and "passes" not in res
    assert res["frozen"] and res["baseline_verified"] and res["updates"] == 54
    assert res["tiny_passes"] == 85 and res["dev_passes"] == 28
    assert len(res["files"]) == 47 and all(sha(out / k) == v for k, v in res["files"].items())
    assert list(res["fits"]) == specification()["tiny"] + specification()["long"]
    journal = list(map(json.loads, (out / "progress.jsonl").read_text().splitlines()))
    first = next(i for i, e in enumerate(journal) if e["phase"] == "fit")
    assert journal[first - 1]["phase"] == "baseline"
    assert [
        e["condition"] for e in journal[:first] if e["phase"] == "score" and e["event"] == "done"
    ] == ["off", "off", "old118", "old118", "old118"]
    for name, t in res["fits"].items():
        tiny = name in specification()["tiny"]
        rows = list(map(json.loads, (out / (name + ".jsonl")).read_text().splitlines()))
        assert [x["batch"] for x in rows] == ([0] * 3 if tiny else [0, 1, 2] * 2)
        assert len(rows) == t["steps"]
        with np.load(out / ("tiny.npz" if tiny else "dev.npz")) as f:
            shared = dict(f)
        with np.load(out / (name + ".npz")) as f:
            raw = dict(f)
        assert len(raw) == (43 if tiny else 55)
        assert all(t[k] == v for k, v in metrics.summarize(shared, raw, tiny).items())
        assert t["full"]["strict"]["denominator"] == 16
        assert t["full"]["collateral"]["denominator"] == 112
        assert t["switch"]["eligible"] == int((shared["y"] != shared["z"]).sum())
        if tiny:
            assert "paired" not in t["full"] and "lower" not in t["full"]["strict"]
            assert t["memorization_check"] == (
                t["full"]["conditions"]["3"]["top1"] >= 122
                and t["full"]["conditions"]["shuffle"]["top1"] <= 6
            )
        else:
            assert t["scale"] == prior["arms"][name]["calibration"]["scale"]
            assert len(t["matched_batch_reductions"]) == 3
            hits = {
                k: int((raw[k + "/logits"].argmax(-1) == shared["y"]).sum())
                for k in ("6", "old118", "5")
            }
            for key in ("old118", "5"):
                paired = t["restricted"]["paired"][key]
                assert paired["accuracy"]["estimate"] == (hits["6"] - hits[key]) / 128
        raw["index"] = raw["index"][::-1]
        with pytest.raises(ValueError, match="order drift"):
            metrics.summarize(shared, raw, tiny)

    # Even a tiny change to the last reference head must block all optimization.
    path = root / "COMMON.npz"
    with np.load(path) as f:
        damaged = dict(f)
    damaged["direct/original/logits"][0, 0, 0] += 1.0
    np.savez(path, **damaged)
    failed = tmp_path / "replay-failed"
    failed.mkdir()
    with pytest.raises(ValueError, match="rank replay drift"):
        generate(model, heads, probes, sets, values, failed, Progress(failed), prior, root)
    assert not list(failed.glob("*.safetensors"))
    assert not any(
        e["phase"] == "fit"
        for e in map(json.loads, (failed / "progress.jsonl").read_text().splitlines())
    )


def test_panel_guards(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    (root / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="wrong receipt"):
        admit(root, {}, {})
    args = Namespace(
        snapshot=root,
        screen=root,
        selection=root,
        stable_address=root,
        lm_screen=root,
        lm_ranks=root,
        direct_fit=tmp_path / "direct",
        out=tmp_path / "direct" / "nested",
    )
    with pytest.raises(ValueError, match="outside inputs"):
        execute(args)
    args.out = tmp_path / "panel"
    with pytest.raises(ValueError, match="worker rc"):
        execute(args)
    assert (args.out / "interrupted.json").exists() and not (args.out / "report.json").exists()
    with pytest.raises(FileExistsError):
        execute(args)
