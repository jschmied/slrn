"""Frozen write-order mechanisms, paired intervals and guarded CPU replay."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

hf = pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from test_adapter_selection import examples

from slrn.adapter.addressing.polarity import ARMS
from slrn.adapter.interference.inputs import load
from slrn.adapter.interference.runner import generate as interference
from slrn.adapter.interference.states import audit
from slrn.adapter.s1_model import Adapter
from slrn.adapter.selection.runner import generate as selection
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.write_order.inputs import admit_prior
from slrn.adapter.write_order.metrics import (
    contrast,
    draw_weights,
    interpret,
    order_result,
    summarize,
)
from slrn.adapter.write_order.runner import execute, generate
from slrn.adapter.write_order.states import (
    RIDGE,
    ROUTES,
    decompose,
    expansion,
    factor,
    permutation_error,
    read,
    write,
)


@pytest.mark.parametrize("route", ROUTES)
def test_chronological_expansion(route):
    torch.manual_seed(65)
    k = torch.nn.functional.normalize(torch.randn(4, 16, 128), dim=-1)
    q = torch.nn.functional.normalize(torch.randn(4, 8, 128), dim=-1)
    u, mean = torch.randn_like(k), torch.randn(128)
    state = write(route, k, u)
    assert state[0].nbytes == (4227072 if route == "centered" else 65536)
    pred = read(route, q, state, mean)
    coeff = expansion(route, k, q)
    assert audit(pred, mean, coeff, u).max() <= 1e-5
    with pytest.raises(ValueError, match="expansion drift"):
        audit(pred, mean, coeff, u.flip(1))
    if route == "ridge":
        assert RIDGE == 1 / 16
        assert torch.equal(state, write(route, k, u, factor(k)))
        assert permutation_error(k, u, state).max() <= 1e-5
        with pytest.raises(ValueError, match="ridge order"):
            permutation_error(k, u, state + 1)
        single = write(route, k[:, :1], u[:, :1])
        torch.testing.assert_close(k[:, :1] @ single, u[:, :1])
    if route == "centered":
        a = q.double() @ k.double().mT
        torch.testing.assert_close(coeff, a * a - a * a.mean(-1, keepdim=True))
        torch.testing.assert_close(state, write(route, k.flip(1), u.flip(1)))
    if route == "reverse":
        keys = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
        vals = torch.eye(2)[None]
        assert torch.equal(keys[:, :1] @ write(route, keys, vals), vals[:, :1])


def test_centered_audit_before_offset_rounding():
    # A large offset would lose the centered product in an FP32 round trip.
    k = torch.eye(2)[None]
    u = torch.eye(2)[None] * 1e-5
    mean = torch.full((2,), 1024.0)
    state = write("centered", k, u)
    pred = read("centered", k, state, mean)
    assert state.dtype == torch.float32
    assert torch.equal(pred.float(), mean.expand_as(pred))
    assert audit(pred, mean, expansion("centered", k, k), u).max() < 1e-5


def test_row_drift_includes_cancellation():
    a = torch.zeros(2, 1, 2)
    b = torch.ones_like(a)
    u = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]], [[3.0, 0.0], [-2.0, 0.0]]])
    out = decompose(a, b, u, u, torch.tensor([0, 1]))
    assert out["edited"].tolist() == [[1.0], [2.0]]
    assert out["inner"].tolist() == [[-1.0], [-6.0]]
    assert out["total"].tolist() == [[0.0], [1.0]]
    assert out["rest"].tolist() == [[1.0], [3.0]]


def test_order_contrast_and_decision():
    rng = np.random.default_rng(42)
    earlier = rng.random((16, 8)) < 0.5
    hits = rng.random((16, 8)) < 0.6
    res = contrast(hits, earlier, draw_weights(16))
    draws = np.random.default_rng(65).integers(8, size=(10000, 8))

    def ratio(mask):
        den = mask.reshape(8, 16).sum(1)[draws].sum(1)
        return (mask & hits).reshape(8, 16).sum(1)[draws].sum(1) / den

    np.testing.assert_allclose(
        [res["lower"], res["upper"]], np.percentile(ratio(earlier) - ratio(~earlier), [2.5, 97.5])
    )
    with pytest.raises(ValueError, match="undefined"):
        contrast(hits, np.ones_like(hits), draw_weights(16))

    def heads(lo, hi):
        return {a: {"order": {"lower": lo, "upper": hi}} for a in ARMS}

    details = {"delta": heads(0.3, 0.4), "reverse": heads(-0.4, -0.3)}
    assert order_result(details) == "supports_overwrite"
    details["reverse"][ARMS[0]]["order"]["upper"] = 0
    assert order_result(details) == "inconclusive"
    details["reverse"] = heads(0.1, 0.2)
    assert order_result(details) == "persistent_order_effect"
    passes = {"reverse": [True] * 3, "ridge": [False] * 3, "centered": [False] * 3}
    assert interpret(True, passes) == "neither"
    passes["ridge"][0] = True
    assert interpret(True, passes) == "mixed"
    passes["centered"] = [True] * 3
    assert interpret(True, passes) == "centered_control"
    passes["ridge"] = [True] * 3
    assert interpret(True, passes) == "same_size_ridge"
    assert interpret(False, passes) == "review_controls"


def test_frozen_panel(tmp_path):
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
    old = tmp_path / "selection"
    old.mkdir()
    prior = selection(model, heads, examples(True), dev, old, Progress(old))
    probes, previous = load(old, "cpu")
    anchor = tmp_path / "interference"
    anchor.mkdir()
    baseline = interference(model, heads, probes, previous, dev, anchor, Progress(anchor))
    with np.load(anchor / "scores.npz", allow_pickle=False) as receipt:
        saved = dict(receipt)
    result = generate(model, heads, probes, previous, saved, dev, tmp_path, Progress(tmp_path))
    assert result["updates"] == 0 and result["frozen"] and result["anchor_reproduced"]
    assert result["interference_reproduced"] and not any(result["interference_drift"].values())
    assert result["decision"] == "stop_for_review"
    assert all(sha(old / f) == h for f, h in prior["files"].items())
    assert sha(anchor / "scores.npz") == baseline["files"]["scores.npz"]
    assert sha(tmp_path / "scores.npz") == result["files"]["scores.npz"]
    with np.load(tmp_path / "scores.npz", allow_pickle=False) as receipt:
        data = dict(receipt)
    assert all(result[k] == v for k, v in summarize(data).items())
    assert all(baseline[k] == v for k, v in result["interference"].items())
    json.dumps(result, allow_nan=False)
    for route in ROUTES:
        for arm in ARMS:
            row = result["routes"][route]["arms"][arm]
            assert max(row["errors"].values()) <= 1e-5
            slices = result["slices"][route][arm]
            groups = [slices["edits"][g] for g in ("name", "relation", "other")]
            assert sum(g["count"] for g in groups) == len(dev) * 7
            assert sum(g["flips"] for g in groups) == row["probe"]["hits"]["collateral"]
            assert (
                sum(v["hits"] for q in slices["quarters"] for v in q.values())
                == row["probe"]["hits"]["original"]
            )
            assert data[f"{arm}/{route}/drift/rows"].shape == (len(dev), 8, 16)
    data["COMMON/reverse/drift/total"] += 1
    with pytest.raises(ValueError, match="edit drift"):
        summarize(data)


def test_input_and_spawn_guards(tmp_path):
    screen, old, prior, out = [tmp_path / p for p in ("screen", "selection", "prior", "out")]
    for d in (screen, old, prior):
        d.mkdir()
        (d / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="wrong interference"):
        admit_prior(prior, {})
    (prior / "interrupted.json").touch()
    with pytest.raises(ValueError, match="interrupted interference"):
        admit_prior(prior, {})
    with pytest.raises(ValueError, match="outside"):
        execute(tmp_path / "snapshot", screen, old, prior, prior / "out")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "slrn.adapter.write_order",
            "--snapshot",
            str(tmp_path / "snapshot"),
            "--screen",
            str(screen),
            "--selection",
            str(old),
            "--interference",
            str(prior),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode and "wrong screen digest" in result.stderr
    assert (out / "interrupted.json").exists() and not (out / "report.json").exists()
