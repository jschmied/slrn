"""3B baseline checks using synthetic scores and a tiny sharded checkpoint."""

import json
import time
from argparse import Namespace
from pathlib import Path

import pytest

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from test_adapter_stage2 import setup_tiny
from test_adapter_stage2_conditional import TOKENS, perfect

from slrn.adapter.stage0 import load_model, sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_3b import experiment as ex
from slrn.adapter.stage2_3b import inputs, metrics, snapshot
from slrn.adapter.stage2_3b.protocol import PLAN
from slrn.adapter.stage2_3b.runner import execute
from slrn.adapter.stage2_conditional import metrics as prior

START = inputs.START


def test_same_gates_as_conditional():
    d = perfect(START)
    d["top"][:51, [0, 5]] = 2518
    for passed in (True, False):
        r = metrics.summarize(d, START, TOKENS)
        assert r["passed"] == passed
        assert len(r["by_presentation"]) == 4 and len(r["by_layout"]) == 16
        assert r["aliases"]["red"] == (102 if passed else 103)
        old = prior.summarize(d, START, TOKENS)
        assert all(r[k] == old[k] for k in ("full", "forced", "gates", "passed"))
        d["top"][51, 0] = 2518
    with pytest.raises(ValueError, match="panel"):
        metrics.summarize(perfect(7824), START, TOKENS)


@pytest.mark.parametrize("outcome", ["screen_miss", "validation_miss", "text_pass", "tamper"])
def test_sealed_screen(monkeypatch, tmp_path, outcome):
    model, *_ = setup_tiny()
    state = ex.fingerprint(model, {}, {})[1]
    for name in ("manifest", "plan"):
        (tmp_path / (name + ".json")).write_text("{}")

    def group(i, n):
        return [{"index": j, "tokens": [7, 3]} for j in range(i, i + n)]

    manifest = {
        "width": 86,
        "preflight": group(0, 16),
        "screen": group(START, 128),
        "validation": group(START + 128, 128),
    }
    order = []

    def evaluate(model, batch, width):
        i = batch[0]["index"]
        order.append(i)
        assert width == 86 and len(batch) == 16
        if i >= 8464:
            lock = json.loads((tmp_path / "selection.json").read_text())
            assert lock["screen"]["passed"] and len(lock["files"]) == 8
            assert all(sha(tmp_path / k) == v for k, v in lock["files"].items())
        d = perfect(i)
        if outcome == "screen_miss" or (i >= 8464 and outcome == "validation_miss"):
            d["top"][:] = 2518
        return {k: v[:16] for k, v in d.items()}

    monkeypatch.setattr(ex, "evaluate", evaluate)
    log = Progress(tmp_path)
    if outcome == "tamper":
        event = log.event

        def changed(phase, action, **kw):
            event(phase, action, **kw)
            if phase == "selection":
                (tmp_path / "selection.json").write_text("{}")

        monkeypatch.setattr(log, "event", changed)
        with pytest.raises(ValueError, match="artifacts changed"):
            ex.run(model, manifest, tmp_path, log, time.monotonic() + 600)
        assert order == [0, 0] + list(range(8336, 8464, 16))
        return
    r = ex.run(model, manifest, tmp_path, log, time.monotonic() + 600)
    assert r["interpretation"] == outcome and r["decision"] == "stop_for_review"
    assert (
        r["state_sha256"]
        == state
        == json.loads((tmp_path / "initial.json").read_text())["state_sha256"]
    )
    assert r["passed"] == (outcome == "text_pass")
    end = 8464 if outcome == "screen_miss" else 8592
    assert order == [0, 0] + list(range(8336, end, 16))
    assert (r["validation"] is None) == (outcome == "screen_miss")
    assert all(sha(tmp_path / k) == v for k, v in r["files"].items())
    json.dumps(r, allow_nan=False)


def test_reject_misplaced_output_and_scores(tmp_path):
    with pytest.raises(ValueError, match="outside inputs"):
        execute(Namespace(completion_run=tmp_path, out=tmp_path / "child"))
    manifest = {"screen": [{"tokens": [7, 3]}] * 128}
    with pytest.raises(ValueError, match="boundary"):
        metrics.recount(perfect(START), None, manifest)
    miss = perfect(START)
    miss["top"][:] = 6303
    with pytest.raises(ValueError, match="boundary"):
        metrics.recount(miss, perfect(8464), manifest)


def test_registered_plain_prompt_and_pins():
    doc = Path("docs/adapter-stage2-3b.md")
    assert sha(doc) == PLAN and START == 8336
    text = doc.read_text()
    old = Path("docs/adapter-stage2-conditional.md").read_text()

    def prompt(s):
        return s.split("```text\n")[1].split("\n```")[0]

    assert prompt(text) == prompt(old) and prompt(text).endswith("Answer:")
    assert snapshot.MODEL["revision"] in text
    assert len(snapshot.MODEL["files"]) == 6
    for name, pin in snapshot.MODEL["files"].items():
        assert f"| `{name}` | {pin['bytes']} | `{pin['sha256']}` |" in text


def test_sharded_load_and_reject_drift(tmp_path, monkeypatch):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=1024,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(config).bfloat16().eval().requires_grad_(False)
    model.save_pretrained(tmp_path, max_shard_size="100kB", safe_serialization=True)
    shards = sorted(tmp_path.glob("*.safetensors"))
    assert len(shards) == 2
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (tmp_path / name).write_text("{}")
    files = {
        p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
        for p in tmp_path.iterdir()
        if p.name != "generation_config.json"
    }
    assert set(files) == set(snapshot.MODEL["files"])
    monkeypatch.setitem(snapshot.MODEL, "files", files)
    (tmp_path / "model.safetensors").write_bytes(b"untrusted override")
    with snapshot.snapshot(tmp_path) as folder:
        assert {f.name for f in folder.iterdir()} == set(files)
        loaded = load_model(folder).eval().requires_grad_(False)
    assert not folder.exists()
    assert ex.fingerprint(loaded, {}, {})[1] == ex.fingerprint(model, {}, {})[1]
    index = tmp_path / snapshot.INDEX
    data = index.read_bytes()
    index.write_text(json.dumps({"weight_map": {"a": shards[0].name, "b": "unexpected"}}))
    pins = files[index.name]
    files[index.name] = {"bytes": index.stat().st_size, "sha256": sha(index)}
    with pytest.raises(ValueError, match="shard index"):
        snapshot.verify(tmp_path)
    index.write_bytes(data)
    files[index.name] = pins
    for p in [*shards, tmp_path / "tokenizer.json", index]:
        data = p.read_bytes()
        p.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        with pytest.raises(ValueError, match="pin mismatch"):
            snapshot.verify(tmp_path)
        p.write_bytes(data)
