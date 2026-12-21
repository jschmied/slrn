"""Frozen panel algebra, guard failures and end-to-end CPU replay."""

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
from slrn.adapter.interference.inputs import admit, load
from slrn.adapter.interference.metrics import gate, interpret, summarize
from slrn.adapter.interference.panel import compare
from slrn.adapter.interference.runner import execute, generate
from slrn.adapter.interference.states import ROUTES, audit, expansion, lift, read, write
from slrn.adapter.s1_model import Adapter
from slrn.adapter.selection.runner import generate as selection
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress


@pytest.mark.parametrize("route", ROUTES)
def test_expansion_and_state_size(route):
    torch.manual_seed(65)
    k = torch.nn.functional.normalize(torch.randn(4, 16, 128), dim=-1)
    q = torch.nn.functional.normalize(torch.randn(4, 8, 128), dim=-1)
    u = torch.randn_like(k)
    mean = torch.randn(128)
    state = write(route, k, u)
    expected_bytes = 65536 if route == "delta" else 4227072
    assert state[0].nbytes == expected_bytes
    c = expansion(route, k, q)
    pred = read(route, q, state, mean)
    assert audit(pred, mean, c, u).max() <= 1e-5
    with pytest.raises(ValueError, match="expansion drift"):
        audit(pred, mean, c, u.flip(0))
    if route == "quadratic":
        torch.testing.assert_close(
            lift(q) @ lift(k).transpose(1, 2), (q @ k.transpose(1, 2)).square()
        )
    else:
        # A second identical unit key must replace the first row's answer.
        keys = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
        rows = torch.eye(2)[None]
        assert torch.equal(keys[:, :1] @ write(route, keys, rows), rows[:, 1:])
        assert torch.equal(keys[:, :1] @ write(route, keys, rows.flip(1)), rows[:, :1])


def test_preregistered_panel():
    assert gate(True, True, 0.2)
    assert not gate(True, True, 0.199999)
    assert not gate(True, False, 0.3)
    assert not gate(False, True, 0.3)
    yes, no = [True] * 3, [False] * 3
    assert interpret(False, {"delta": yes, "quadratic": yes}) == "review_controls"
    assert interpret(True, {"delta": yes, "quadratic": yes}) == "same_size_delta"
    assert interpret(True, {"delta": no, "quadratic": yes}) == "quadratic_control"
    assert interpret(True, {"delta": [True, False, True], "quadratic": no}) == "mixed"
    assert interpret(True, {"delta": no, "quadratic": no}) == "neither"


def test_replay_drift():
    with pytest.raises(ValueError, match="prediction"):
        compare({"top": np.array([1])}, {"top": np.array([2])})
    with pytest.raises(ValueError, match="numeric"):
        compare({"slots/original": np.array([0.01])}, {"slots/original": np.array([0.02])})
    with pytest.raises(ValueError, match="fields"):
        compare({}, {"y": np.array([1])})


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
    result = generate(model, heads, probes, previous, dev, tmp_path, Progress(tmp_path))
    assert result["updates"] == 0 and result["frozen"] and result["anchor_reproduced"]
    assert not any(result["anchor_drift"].values())
    assert result["decision"] == "stop_for_review"
    assert result["files"]["scores.npz"] == sha(tmp_path / "scores.npz")
    assert all(sha(old / f) == h for f, h in prior["files"].items())
    with np.load(tmp_path / "scores.npz", allow_pickle=False) as receipt:
        data = dict(receipt)
    assert all(result[k] == v for k, v in summarize(data).items())
    json.dumps(result, allow_nan=False)
    for route in ROUTES:
        for arm in ARMS:
            row = result["routes"][route]["arms"][arm]
            assert max(row["errors"].values()) <= 1e-5
            assert row["probe"]["limits"]["strict"]["denominator"] == len(dev)
            assert row["probe"]["limits"]["collateral"]["denominator"] == 7 * len(dev)
            assert sum(q["hits"] for q in row["by_quarter"]) == row["probe"]["hits"]["original"]
            expected = (
                row["probe"]["hits"]["original"]
                - prior["arms"][arm]["probes"]["fixed"]["hits"]["original"]
            ) / (8 * len(dev))
            assert row["gaps"]["over_fixed"]["estimate"] == expected
    np.testing.assert_allclose(
        data["quadratic/slots/original"], data["slots/original"] ** 2, atol=1e-6
    )


def test_guards(tmp_path):
    screen, old, out = [tmp_path / k for k in ("screen", "selection", "out")]
    for d in (screen, old):
        d.mkdir()
        (d / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="selection digest"):
        admit(old, {})
    (old / "interrupted.json").touch()
    with pytest.raises(ValueError, match="interrupted selection"):
        admit(old, {})
    with pytest.raises(ValueError, match="outside"):
        execute(tmp_path / "snapshot", screen, old, old / "out")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "slrn.adapter.interference",
            "--snapshot",
            str(tmp_path / "snapshot"),
            "--screen",
            str(screen),
            "--selection",
            str(old),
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
