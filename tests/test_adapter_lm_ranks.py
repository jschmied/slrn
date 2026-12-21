"""Frozen rank receipts, changed assignment pairs, label-free centering and replay."""

import json
from argparse import Namespace

import numpy as np
import pytest
import torch

hf = pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from test_adapter_selection import examples

from slrn.adapter.addressing.inputs import indices
from slrn.adapter.addressing.polarity import ARMS
from slrn.adapter.interference.inputs import load
from slrn.adapter.lm_ranks.capture import full_rank, offset
from slrn.adapter.lm_ranks.experiment import check_rows, generate
from slrn.adapter.lm_ranks.metrics import Paired, rank, summarize, switches, within_history
from slrn.adapter.lm_ranks.runner import admit, execute
from slrn.adapter.lm_read.experiment import generate as lm_read
from slrn.adapter.lm_read.model import encode
from slrn.adapter.s1_metrics import paired_limits
from slrn.adapter.s1_model import Adapter
from slrn.adapter.selection.runner import generate as selection
from slrn.adapter.stable_address.inputs import WriteInput
from slrn.adapter.stable_address.panel import predict
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress


def test_stable_ranks_and_best_rival():
    x = np.array([[3, 5, 5, 5], [1, 1, 1, 1], [9, 4, 0, 1], [3, 4, 5, 5]], dtype=np.float32)
    y = np.array([2, 0, 0, 1])
    raw = full_rank(torch.tensor(x), torch.tensor(y))
    r, ties = rank(x, y)
    assert r.tolist() == [2, 1, 1, 3] and ties.tolist() == [2, 3, 0, 0]
    assert raw["rank"].tolist() == r.tolist() and raw["ties"].tolist() == ties.tolist()
    assert raw["rival"].tolist() == [5, 1, 4, 5]


def test_both_directions_ties_and_collisions():
    y = np.zeros((2, 8), dtype=int)
    z = np.ones_like(y)
    z[:, 7] = 0
    a = np.zeros((2, 8, 2))
    b = a.copy()
    a[:, :, 0] = [1, 1, 1, 0, 0, -1, -1, 99]
    b[:, :, 1] = [1, 0, -1, 1, -1, 0, -1, 99]
    ci = Paired(2)
    raw = switches(a, b, y, z, np.zeros(2), ci)
    assert raw["joint"] == [[2, 2, 2], [2, 0, 2], [0, 2, 2]]
    assert raw["collisions"] == 2 and raw["eligible"] == 14
    assert raw["both_correct"]["estimate"] == raw["both_reversed"]["estimate"] == 1 / 7
    assert raw["original_y"]["wins"] == 6 and raw["wrong_z"]["wins"] == 4
    adjusted = switches(a, b, y, z, np.array([2.0, 0.0]), ci)
    assert adjusted["wrong_z"]["wins"] == 14 and adjusted["original_y"]["wins"] == 0


def test_duplicate_values_only_count_once():
    x = np.zeros((1, 2, 512))
    x[:, :, 0] = 2
    x[:, :, 1] = 1
    x[:, :, 2] = 5
    info = within_history(x, np.array([[1, 0]]), np.array([[0, 0, 1]]))
    assert info["mean_distinct"] == 2
    assert info["repeated"]["mean_rank"] == 1 and info["single"]["mean_rank"] == 2
    with pytest.raises(ValueError, match="missing"):
        within_history(x, np.array([[1, 4]]), np.array([[0, 0, 1]]))


def test_paired_limits_and_calibration():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 8, 512)).astype(np.float32)
    centered = x - offset(x)
    np.testing.assert_allclose(centered.mean((0, 1)), 0.0, atol=1.0e-12)
    with pytest.raises(ValueError, match="calibration"):
        offset(x[:, :7])
    changes = rng.integers(-500, 501, size=(64, 8))
    mask = rng.random((64, 8)) > 0.2
    expected = paired_limits(64, {"m": changes * mask}, {"m": mask}, 0.025)["m"]
    assert Paired(64)(changes, mask) == expected


def rank_fixture(tmp_path):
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
    dev, train = examples(False), examples(True)
    sets = {"dev": dev, "calibration": train, "probe": train * 2, "train": train * 2}
    seq = tuple((1,) * (q % 3) + (q + 1, 3) for q in range(16))
    writers = {
        k: [WriteInput(len(c.row.original) + len(c.row.gap), seq) for c in cs]
        for k, cs in sets.items()
    }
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
    previous = None
    args = model, heads, probes, old, sets, writers, values
    for mode in ("preflight", "screen"):
        root = tmp_path / mode
        root.mkdir()
        previous = lm_read(mode, *args, root, Progress(root), previous)
    out = tmp_path / "audit"
    out.mkdir()
    r = generate(*args, out, Progress(out), previous, root)
    return args, previous, root, out, r


def test_frozen_rank_replay(tmp_path):
    args, _, _, out, r = rank_fixture(tmp_path)
    old = args[3]
    assert (
        r["frozen"]
        and r["diagnostic_only"]
        and r["updates"] == 0
        and r["decision"] == "stop_for_review"
    )
    assert all(sha(out / k) == v for k, v in r["files"].items())
    assert r["gates_reproduced"] and r["indexed_replay"]
    events = [
        e
        for e in map(json.loads, (out / "progress.jsonl").read_text().splitlines())
        if e["event"] in ("start", "verified", "sealed")
    ]
    before = next(i for i, e in enumerate(events) if e["phase"] == "model")
    assert all(
        e.get("condition", "").endswith("privileged") for e in events[before + 1 : before + 4]
    )
    assert next(i for i, e in enumerate(events) if e["phase"] == "offsets") < next(
        i for i, e in enumerate(events) if e.get("split") == "dev"
    )

    def archive(name):
        with np.load(out / name, allow_pickle=False) as f:
            return dict(f)

    data = archive("model.npz") | archive("direct.npz")
    indexed = archive("ranks.npz")
    assert len(indexed) == 73 and np.array_equal(indexed["index"], data["index"])
    cal = archive("calibration.npz")
    assert summarize(data, cal) == r["arms"]
    for a, info in r["arms"].items():
        bias = cal[a].astype(float).reshape(-1, 512).mean(0)
        np.testing.assert_array_equal(bias, cal[a + "/offset"])
        assert info["restricted"]["switch"]["eligible"] == int((old["y"] != old["z"]).sum())
        for s in ("original", "off", "wrong", "shuffle", "edited", "privileged"):
            key = "off" if s == "off" else a + "/" + s
            x = data[key + "/logits"].astype(float) - bias
            y = data[{"edited": "edited", "wrong": "z"}.get(s, "y")]
            scores = info["adjusted"]["conditions"][s]
            assert scores["top1"] == int((x.argmax(-1) == y).sum())
            order = np.argsort(-x, axis=-1, kind="stable")
            ranks = np.argmax(order == y[..., None], axis=-1) + 1
            assert scores["mean_rank"] == ranks.mean()
            assert np.array_equal(ranks, indexed[f"{a}/adjusted/{s}/rank"])
            assert np.array_equal(x.argmax(-1), indexed[f"{a}/adjusted/{s}/top"])
    cal["GADD/offset"][0] += 1.0
    with pytest.raises(ValueError, match="offset drift"):
        summarize(data, cal)
    with pytest.raises(ValueError, match="indexed LM"):
        check_rows([{"index": 1}], [{"index": 2}])


def test_failed_and_stale_inputs(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    (src / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="wrong receipt"):
        admit(src)
    args = Namespace(
        snapshot=src, screen=src, selection=src, stable_address=src, lm_screen=src, out=src / "bad"
    )
    with pytest.raises(ValueError, match="outside inputs"):
        execute(args)
    args.out = tmp_path / "failed"
    with pytest.raises(ValueError, match="worker rc"):
        execute(args)
    assert (args.out / "interrupted.json").exists() and not (args.out / "report.json").exists()
    with pytest.raises(FileExistsError):
        execute(args)
