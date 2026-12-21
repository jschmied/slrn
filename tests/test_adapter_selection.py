"""Small CPU probes, including a real frozen BF16 Qwen2 forward."""

import json
import math
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

hf = pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from safetensors.torch import load_file

from slrn.adapter.addressing.polarity import ARMS
from slrn.adapter.bench import Rendered, draw
from slrn.adapter.s1_data import BATCH, make_case, sample
from slrn.adapter.s1_model import Adapter
from slrn.adapter.selection.data import SIDES, extract
from slrn.adapter.selection.metrics import accuracy, interpret, slot_terms, summarize
from slrn.adapter.selection.probes import (
    RIDGE,
    checked_read,
    oracle,
    ridge,
    scores,
    swap,
    train_address,
)
from slrn.adapter.selection.runner import execute, generate
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress


def examples(train):
    cases = []
    for i in range(BATCH):
        h = sample("train", i) if train else draw(16, i)
        seq = tuple(x for j, k in enumerate(h.labels) for x in (j + 1, k + 20, 7)) + (2,) * (i % 3)
        edited = list(seq)
        edited[3 * h.queries[h.change] + 1] = h.new + 20
        row = Rendered(
            seq,
            tuple(edited),
            tuple(range(1, 48, 3)),
            (5, 6),
            tuple((1,) * (q % 3) + (q + 1, 3) for q in h.queries),
            tuple(h.labels[q] for q in h.queries),
            h.change,
            h.new,
        )
        cases.append(make_case(i, h, row, 7))
    return cases


def test_ridge_matches_augmented_least_squares():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(8, 8, 7))
    x[:, :, 0] = 0
    y = rng.integers(0, 512, size=(8, 8))
    fit = ridge(torch.tensor(x), torch.tensor(y))
    z = x.reshape(-1, 7)
    z = (z - z.mean(0)) / np.maximum(z.std(0), 1e-6)
    labels = np.eye(512)[y.ravel()]
    a = np.vstack([z, math.sqrt(len(z) * RIDGE) * np.eye(7)])
    b = np.vstack([labels - labels.mean(0), np.zeros((7, 512))])
    expected = z @ np.linalg.lstsq(a, b, rcond=None)[0] + labels.mean(0)
    np.testing.assert_allclose(scores(fit, torch.tensor(x)).reshape(-1, 512), expected, atol=1e-12)


def test_train_order_and_reproducibility(tmp_path):
    k = torch.randn(32, 16, 24)
    q = torch.randn(32, 8, 24)
    ids = torch.arange(8).expand(32, -1)
    a = train_address(k, q, ids, 8, tmp_path / "a")
    torch.manual_seed(2026)
    b = train_address(k, q, ids, 8, tmp_path / "b")
    assert all(torch.equal(x, b[key]) and not x.requires_grad for key, x in a.items())
    steps = [json.loads(line) for line in (tmp_path / "a").read_text().splitlines()]
    assert len(steps) == 8
    for i, s in enumerate(steps):
        assert s["step"] == i + 1 and s["start"] == 16 * (i % 2)
        assert s["key_grad"] > 0 and s["query_grad"] > 0
        assert s["lr"] == pytest.approx(0.0005 * (1 + math.cos(math.pi * i / 8)))


def test_state_only_read_and_donor_slots():
    x = torch.randn(4, 16, 8)
    k = torch.eye(16).expand(4, -1, -1)
    slots = torch.arange(8).expand(4, -1)
    q = oracle(k, slots)
    mean = x.mean((0, 1))
    state = k.transpose(1, 2) @ (x - mean)
    read, error = checked_read(q, state, mean, k, x)
    torch.testing.assert_close(read, oracle(x, slots))
    assert error.max() < 1e-5
    assert torch.equal(swap(state), state[[1, 0, 3, 2]])
    with pytest.raises(ValueError, match="mixture"):
        checked_read(q, swap(state), mean, k, x)


def test_ties_and_edit_masks():
    target = np.zeros((4, 8), dtype=int)
    meta = {"target": target, "name": target + 1, "relation": target + 2}
    terms = slot_terms(np.ones((4, 8, 16)), meta)
    assert (terms["top"] == 1 / 16).all() and (terms["energy"] == 1 / 16).all()
    assert (terms["name"] == 0.5).all() and (terms["margin"] == 0).all()
    z = target + 1
    z[:, 7] = 0
    edited = target.copy()
    edited[:, 0] = 2
    data = {"y": target, "z": z, "edited": edited, "change": np.zeros(4, dtype=int)}
    for side, x in zip(
        (*SIDES, "zero", "donor"), (target, z, edited, target + 3, target + 3), strict=True
    ):
        data["p/" + side + "/top"] = x
    result = accuracy(data, "p")
    assert result["strong"] and result["hits"]["strict"] == 4
    assert result["limits"]["wrong"]["denominator"] == 28
    assert result["limits"]["collateral"]["denominator"] == 28
    data["p/donor/top"] = target
    assert not accuracy(data, "p")["clean"]


@pytest.mark.parametrize(
    "strong,gaps,sep,diff,expected",
    [
        ("stock", "", False, False, "injection_or_decoder"),
        ("raw", "raw_value", False, False, "value_projection"),
        ("value fixed", "value_stock fixed_stock", False, False, "addressing_or_write_rule"),
        ("value refit", "value_stock refit_fixed", False, False, "mixture_decoder"),
        ("value", "value_stock", False, False, "address_features"),
        ("value", "value_stock value_fixed", True, True, "interference"),
        ("value fixed", "value_stock", False, False, "inconclusive"),
        ("value", "", False, False, "inconclusive"),
    ],
)
def test_preregistered_decision(strong, gaps, sep, diff, expected):
    passed = {k: k in strong.split() for k in ("raw", "value", "stock", "fixed", "refit")}
    clear = {
        k: k in gaps.split()
        for k in ("raw_value", "fixed_stock", "value_stock", "refit_fixed", "value_fixed")
    }
    assert interpret(True, passed, clear, sep, diff) == expected
    assert interpret(False, passed, clear, sep, diff) == "review_controls"


def test_recount_and_boundaries(tmp_path):
    torch.manual_seed(65)
    config = hf.Qwen2Config(
        vocab_size=600,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        attn_implementation="sdpa",
    )
    model = hf.Qwen2ForCausalLM(config).to(torch.bfloat16).eval().requires_grad_(False)
    heads = {k: Adapter(model, k).eval().requires_grad_(False) for k in ARMS}
    train, dev = examples(True), examples(False)
    feats = extract(model, dev, SIDES)
    changed = [replace(c, row=replace(c.row, original=c.row.edited)) for c in dev]
    assert torch.equal(extract(model, changed, ("original",))["query"], feats["query"])
    for i, c in enumerate(dev):
        j = c.history.queries[c.row.change]
        assert torch.equal(feats["original"][i, 0, j], feats["edited"][i, 0, j])
    result = generate(model, heads, train, dev, tmp_path, Progress(tmp_path))
    assert result["updates"] == 4 and result["frozen"] and result["controls_checked"]
    assert all(sha(tmp_path / f) == v for f, v in result["files"].items())
    params = load_file(tmp_path / "probes.safetensors")
    assert params["address.key"].shape == (8, 32)
    assert params["raw.weight"].dtype == torch.float64
    with np.load(tmp_path / "scores.npz", allow_pickle=False) as archive:
        data = dict(archive)
    assert all(result[k] == v for k, v in summarize(data).items())
    for arm in ARMS:
        assert result["arms"][arm]["mixture_error_max"] <= 1e-5
        for route in ("stock", "fixed", "refit"):
            assert len(np.unique(data[arm + "/" + route + "/zero/top"])) == 1
    assert np.array_equal(data["suffix/original/top"], data["suffix/edited/top"])
    assert np.array_equal(data["index"], np.arange(BATCH))


def test_spawn_and_input_guards(tmp_path):
    screen = tmp_path / "screen"
    screen.mkdir()
    (screen / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="outside"):
        execute(tmp_path / "snapshot", screen, screen / "out")
    out = tmp_path / "out"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "slrn.adapter.selection",
            "--screen",
            str(screen),
            "--snapshot",
            str(tmp_path / "snapshot"),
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
