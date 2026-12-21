"""CPU checks for the frozen dev diagnostic. No external weights or downloads."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from safetensors.torch import save_file

from slrn.adapter.addressing import inputs
from slrn.adapter.addressing.inputs import ROUTES, SIDES, indices, load_head, screen_receipt
from slrn.adapter.addressing.metrics import combine, functional, margins, summarize
from slrn.adapter.addressing.readout import features, mixture, oracle_delta, score
from slrn.adapter.addressing.runner import controls, evaluate
from slrn.adapter.bench import Rendered, draw
from slrn.adapter.s1_data import BATCH, make_case
from slrn.adapter.s1_fit import evaluate as screen_evaluate
from slrn.adapter.s1_metrics import records
from slrn.adapter.s1_model import CANDIDATES, Adapter, cache
from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress


@pytest.fixture
def model():
    hf = pytest.importorskip("transformers")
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
    return hf.Qwen2ForCausalLM(config).eval().requires_grad_(False)


def examples():
    cases = []
    for i in range(BATCH):
        h = draw(16, i)
        prefix = tuple(x for j, k in enumerate(h.labels) for x in (j + 2, 1, k + 20, 7)) + (8,) * (
            i % 3
        )
        edited = list(prefix)
        edited[4 * h.queries[h.change] + 2] = h.new + 20
        row = Rendered(
            prefix,
            tuple(edited),
            tuple(range(2, 64, 4)),
            (9, 11),
            tuple((4,) * (j % 3) + (q + 2, 1) for j, q in enumerate(h.queries)),
            tuple(h.labels[q] for q in h.queries),
            h.change,
            h.new,
        )
        cases.append(make_case(i, h, row, 7))
    return cases


@pytest.mark.parametrize("arm", CANDIDATES)
def test_scan(model, arm):
    head = Adapter(model, arm)
    k, v, b = head.extract(torch.randn(3, 16, 32))
    x = torch.randn(3, 24, 32)
    b = torch.rand_like(b)
    for key in (k, head.extract(torch.randn(3, 16, 32))[0]):
        state, read, a, checks = mixture(head, key, v, b, x)
        assert checks["read_error"].max() < 1e-5 and checks["state_error"].max() < 1e-5
        torch.testing.assert_close(read, a @ v)
        torch.testing.assert_close(state, head.scan((key, v, b)))
        naive = (head.direction(x) @ key.transpose(1, 2)) * b.transpose(1, 2)
        if arm in ("COMMON", "GDELTA"):
            assert not torch.allclose(naive, a)
        else:
            torch.testing.assert_close(naive, a)


def test_control_and_centering():
    data = indices(examples())
    controls(data)
    scores = np.eye(16)[data["target"]]
    result = margins(scores, data)
    assert (result["center_stronger"] > 0).all()
    np.testing.assert_allclose(
        margins(scores + np.arange(16), data)["center_stronger"], result["center_stronger"]
    )
    assert np.all(margins(np.zeros_like(scores), data)["top_share"] == 1 / 16)


def test_oracle(model):
    head = Adapter(model, "COMMON")
    target = torch.tensor(indices(examples())["target"])
    v = torch.randn(BATCH, 16, 8)
    stock = torch.randn(BATCH, 8 * 3, 32)
    forced, small = oracle_delta(head, v, target, stock)
    assert not small.any()
    torch.testing.assert_close(forced.norm(dim=-1), stock.norm(dim=-1))
    row = head.output(v[0, target[0, 1]])
    torch.testing.assert_close(forced[0, 3] / forced[0, 3].norm(), row / row.norm())
    zero, small = oracle_delta(head, v * 0, target, stock)
    assert small.all() and not zero.any()


def test_replay_drift():
    cases = examples()
    ids = torch.arange(20, 532)
    x = torch.randn(len(cases) * 8, 600)
    rows = records(x, cases, ids, "wrong")
    score(x, cases, ids, ("wrong", rows))
    rows[0]["full"]["original_nll"][0] += 0.01
    with pytest.raises(ValueError, match="stock loss"):
        score(x, cases, ids, ("wrong", rows))
    rows[0]["restricted"]["top"][0] += 1
    with pytest.raises(ValueError, match="stock prediction"):
        score(x, cases, ids, ("wrong", rows))
    with pytest.raises(ValueError, match="stock index"):
        score(x, cases, ids, ("wrong", rows[::-1]))


def test_symmetric_collision_mask():
    data = indices(examples())
    data["z"][:, 0] = data["y"][:, 0]
    valid = data["y"] != data["z"]
    for route in ROUTES:
        for side in SIDES:
            prefix = f"ADD0/{side}/{route}/restricted_"
            data[prefix + "top"] = data["y"]
            data[prefix + "y"] = np.where(valid, 3 if side == "wrong" else 1, 21)
            data[prefix + "z"] = np.where(valid, 7 if side == "original" else 1, 1)
    report = functional(data, "ADD0", "restricted", range(512))["intervals"]
    assert report["stock_B"]["denominator"] == valid.sum()
    assert report["stock_B"]["estimate"] == 4
    assert report["pre_B_gain"]["estimate"] == 0
    assert report["stock_matched"]["denominator"] == valid.size


def test_screen_rejection(tmp_path):
    (tmp_path / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        screen_receipt(tmp_path)
    (tmp_path / "interrupted.json").touch()
    with pytest.raises(ValueError, match="interrupted"):
        screen_receipt(tmp_path)


def test_evaluate_frozen(model, tmp_path, monkeypatch):
    cases = examples()
    values = list(range(20, 532))
    model.to(torch.bfloat16)
    f = cache(model, cases, True)
    q, w = features(model, cases)
    assert torch.equal(f.questions.hidden, q.hidden)
    for s in SIDES:
        assert torch.equal(f.writes[s][:, 0], w[s][:, 0])
    assert torch.equal(w["original"][:, 1, 0], w["wrong"][:, 1, 0])
    heads, pred = {}, {}
    monkeypatch.setattr(inputs, "COUNT", len(cases))
    for arm in CANDIDATES:
        h = Adapter(model, arm)
        h.scale = 1.75
        weights = tmp_path / f"{arm}.safetensors"
        save_file(h.state_dict(), weights, metadata={"scale": str(h.scale)})
        p = tmp_path / f"{arm}-predictions.json"
        ref = screen_evaluate(model, h, [f], cases, torch.tensor(values), SIDES)
        p.write_text(json.dumps(ref))
        r = {
            "weights_sha256": sha(weights),
            "predictions_sha256": sha(p),
            "init": {"scale": h.scale},
        }
        heads[arm], pred[arm] = load_head(tmp_path, model, arm, r)
        assert heads[arm].scale == h.scale
        r["init"]["scale"] = 1
        with pytest.raises(ValueError, match="scale"):
            load_head(tmp_path, model, arm, r)
        r["weights_sha256"] = ""
        with pytest.raises(ValueError, match="artifact"):
            load_head(tmp_path, model, arm, r)
    result = evaluate(
        model, cases, np.full((BATCH, 8), 2), heads, pred, values, tmp_path, Progress(tmp_path)
    )
    assert result["frozen"] and result["controls"] and result["batches"] == 1
    path = tmp_path / "batch-00.npz"
    assert sha(path) == result["files"][path.name]
    with np.load(path, allow_pickle=False) as receipt:
        data = combine([dict(receipt)])
    for arm in CANDIDATES:
        entry = result["arms"][arm]
        assert summarize(data, arm, values) == entry
        for s in SIDES:
            by_side = entry["selection"][s]
            assert by_side["replay_error_max"] == 0 and by_side["oracle_rms_max_difference"] < 1e-5
            assert by_side["stock"]["stem_from_end"][0]["count"] == BATCH * 8
            for route in ("stock", "pre"):
                key = f"{arm}/{s}/{route}/"
                a = data[key + "a"]
                np.testing.assert_allclose(
                    data[key + "stem_target"][:, :, 0],
                    np.take_along_axis(a, data["target"][..., None], axis=-1)[..., 0],
                )


def test_package_spawn_reaches_admission(tmp_path):
    root = tmp_path / "screen"
    root.mkdir()
    (root / "report.json").write_text("{}")
    out = tmp_path / "diagnostic"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "slrn.adapter.addressing",
            "--screen",
            str(root),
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
    assert process.returncode != 0 and "wrong screen digest" in process.stderr
    assert (out / "interrupted.json").exists() and not (out / "report.json").exists()
    assert [
        json.loads(row)["phase"] for row in (out / "progress.jsonl").read_text().splitlines()
    ] == ["worker", "screen", "worker"]
