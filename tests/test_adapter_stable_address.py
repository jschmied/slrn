"""Frozen address provenance, crossed-read isolation and guard tests."""

import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

hf = pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from test_adapter_selection import examples

from slrn.adapter.addressing.polarity import ARMS
from slrn.adapter.interference.inputs import load
from slrn.adapter.interference.runner import generate as interference
from slrn.adapter.s1_model import Adapter
from slrn.adapter.selection.runner import generate as selection
from slrn.adapter.stable_address import inputs
from slrn.adapter.stable_address.inputs import WriteInput, admit_order, from_prefix, prepare
from slrn.adapter.stable_address.metrics import interpret, summarize
from slrn.adapter.stable_address.panel import ROUTES, build, read
from slrn.adapter.stable_address.runner import execute, generate
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.write_order.runner import generate as write_order
from slrn.adapter.write_order.states import RIDGE


def test_address_uses_only_stems():
    c = examples(False)[0]
    row = c.row
    cues = tuple((j + 1,) for j in range(16))
    args = (row.writes, len(row.gap), cues, (17, 18))
    key = from_prefix(row.original, *args)
    assert key == from_prefix(row.edited, *args) == from_prefix(c.wrong(), *args)
    assert key.start == len(row.original) + len(row.gap)
    assert key.sequences == tuple((17, 18, j + 1) for j in range(16))
    with pytest.raises(ValueError, match="stem drift"):
        from_prefix((0,) + row.original[1:], *args)
    with pytest.raises(ValueError, match="ambiguous"):
        from_prefix(row.original, row.writes, 2, (cues[0],) * 16, (1,))


def test_unqueried_stems_and_reordering(monkeypatch):
    cases = examples(False)
    wrapper = (19,) * 15
    mapping = {inputs.stem(*k): (j + 1,) for j, k in enumerate(cases[0].history.keys)}

    class Fake:
        tail = "tail"

        def encode(self, text):
            return wrapper if text == inputs.QUESTION + self.tail else mapping[text]

    monkeypatch.setattr(inputs, "Renderer", lambda tok: Fake())

    def plan(subset):
        c = cases[0]
        row = replace(c.row, suffixes=tuple(wrapper + (j + 1,) for j in subset))
        hist = replace(c.history, queries=subset)
        return prepare(None, [replace(c, row=row, history=hist)] * 16)

    assert plan(tuple(range(8))) == plan(tuple(range(15, 7, -1)))


@pytest.mark.parametrize("route", ROUTES)
def test_matrix_boundary(route):
    torch.manual_seed(65)
    c = torch.nn.functional.normalize(torch.randn(4, 16, 128), dim=-1)
    u = torch.randn_like(c)
    state = build(route, c, u)
    assert state[0].nbytes == 65536 and state.dtype == torch.float32
    g = c.double() @ c.double().mT
    expect = (
        g
        if route == "shared_add"
        else (1 + RIDGE)
        * g
        @ torch.linalg.solve(
            g + RIDGE * torch.eye(16), torch.eye(16, dtype=torch.double).expand_as(g)
        )
    )
    torch.testing.assert_close(read(c, state).double(), expect @ u.double(), rtol=1e-5, atol=3e-6)
    torch.testing.assert_close(
        read(c, build(route, c.flip(1), u.flip(1))), read(c, state), rtol=1e-5, atol=3e-6
    )


def test_primary_gate():
    passes = {"shared_add": [True] * 3, "shared_ridge": [False] * 3}
    assert interpret(True, passes) == "mixed"
    passes["shared_ridge"] = [True] * 3
    assert interpret(True, passes) == "shared_ridge"
    assert interpret(False, passes) == "review_controls"
    assert interpret(True, {r: [False] * 3 for r in ROUTES}) == "neither"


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
    directory = tmp_path / "order"
    directory.mkdir()
    order_report = write_order(
        model, heads, probes, previous, saved, dev, directory, Progress(directory)
    )
    with np.load(directory / "scores.npz", allow_pickle=False) as receipt:
        order = dict(receipt)
    seq = tuple((1,) * (q % 3) + (q + 1, 3) for q in range(16))
    writers = [WriteInput(len(c.row.original) + len(c.row.gap), seq) for c in dev]
    result = generate(
        model, heads, probes, previous, saved, order, writers, dev, tmp_path, Progress(tmp_path)
    )
    assert result["updates"] == 0 and result["frozen"] and result["order_reproduced"]
    assert not any(result["order_drift"].values()) and result["address_invariant"]
    assert result["decision"] == "stop_for_review"
    assert all(sha(old / f) == h for f, h in prior["files"].items())
    assert sha(anchor / "scores.npz") == baseline["files"]["scores.npz"]
    assert sha(directory / "scores.npz") == order_report["files"]["scores.npz"]
    assert sha(tmp_path / "scores.npz") == result["files"]["scores.npz"]
    with np.load(tmp_path / "scores.npz", allow_pickle=False) as receipt:
        data = dict(receipt)
    assert all(result[k] == v for k, v in summarize(data).items())
    assert all(order_report[k] == v for k, v in result["write_order"].items())
    json.dumps(result, allow_nan=False)
    assert result["geometry"]["min_cosine"] > 0.99
    for route in ROUTES:
        for arm in ARMS:
            row = result["routes"][route]["arms"][arm]
            assert max(row["errors"].values()) <= 1e-5
            assert row["probe"]["limits"]["collateral"]["denominator"] == len(dev) * 7
            assert np.array_equal(data[f"{route}/slots/original"], data[f"{route}/slots/edited"])
    for route in ("ridge", "centered"):
        for arm in ARMS:
            for label in ("aV", "bU"):
                groups = result["crossed"][route][arm][label]
                assert sum(g["count"] for g in groups.values()) == len(dev) * 7
                for g in groups.values():
                    assert (
                        sum(g[k] for k in ("both", "neither", "original_only", "edited_only"))
                        == g["count"]
                    )
    data["cross/COMMON/ridge/aV/top"][:] = 0
    altered = summarize(data)
    for k in ("routes", "passes", "decision", "interpretation", "clean"):
        assert altered[k] == result[k]
    data["shared_add/slots/edited"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="assignment-dependent"):
        summarize(data)


def test_input_and_spawn_guards(tmp_path):
    screen, old, prior, order, out = [
        tmp_path / p for p in ("screen", "selection", "prior", "order", "out")
    ]
    for d in (screen, old, prior, order):
        d.mkdir()
        (d / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="wrong write-order"):
        admit_order(order, {})
    (order / "interrupted.json").touch()
    with pytest.raises(ValueError, match="interrupted write-order"):
        admit_order(order, {})
    with pytest.raises(ValueError, match="outside"):
        execute(tmp_path / "snapshot", screen, old, prior, order, order / "out")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "slrn.adapter.stable_address",
            "--snapshot",
            str(tmp_path / "snapshot"),
            "--screen",
            str(screen),
            "--selection",
            str(old),
            "--interference",
            str(prior),
            "--write-order",
            str(order),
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
