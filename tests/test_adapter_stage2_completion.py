"""Final completion screen, using synthetic predictions only."""

import json
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from test_adapter_stage2 import setup_tiny
from test_adapter_stage2_conditional import TOKENS, perfect

from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_completion import experiment as ex
from slrn.adapter.stage2_completion import inputs, metrics
from slrn.adapter.stage2_completion.protocol import PLAN
from slrn.adapter.stage2_completion.runner import execute
from slrn.adapter.stage2_conditional import metrics as prior

START = inputs.START


def test_registration_and_boundary():
    doc = Path("docs/adapter-stage2-completion.md")
    assert sha(doc) == PLAN and START == 8080
    assert inputs.ASSISTANT == "Answer: The selected record's code word is"
    assert inputs.ASSISTANT in doc.read_text()
    old = "<|im_start|>system\n" + inputs.prior.SYSTEM + "<|im_end|>\n<|im_start|>user\nbody"
    tail = "<|im_end|>\n<|im_start|>assistant\nAnswer:"
    new = old + tail + inputs.SUFFIX

    def template(chat, **kwargs):
        assert chat[1]["content"] == "body" and chat[-1]["content"] == inputs.ASSISTANT
        assert kwargs["continue_final_message"] and not kwargs["tokenize"]
        return new

    codes = {
        inputs.SUFFIX: (5, 6),
        new: (1, 5, 6),
        new + " " + inputs.WORDS[0]: (1, 5, 6, 7),
        new + " " + inputs.WORDS[1]: (1, 5, 6, 8),
    }
    r = Namespace(
        tok=Namespace(decode=lambda ids, **kw: old + tail, apply_chat_template=template),
        tail=tail,
        encode=codes.__getitem__,
        values=[7, 8],
    )
    assert inputs.extend(r, (1,), [0, 1]) == (1, 5, 6)
    codes[new + " " + inputs.WORDS[1]] = (1, 5, 9)
    with pytest.raises(ValueError, match="code boundary"):
        inputs.extend(r, (1,), [0, 1])
    codes[new] = (1, 4, 6)
    with pytest.raises(ValueError, match="prefix"):
        inputs.extend(r, (1,), [0, 1])


def test_alias_and_flip_layouts():
    d = perfect(START)
    red, blue = inputs.COLORS
    d["top"][:, 0] = red
    d["top"][:, 4] = red
    d["top"][:, 5] = blue
    d["top"][:4, 7] = 0
    r = metrics.summarize(d, START, TOKENS)
    assert r["aliases"] == {
        "red": 256,
        "blue": 128,
        "match": 256,
        "opposite": 128,
        "codes": 636,
        "remaining": 4,
    }
    assert r["other"] == 388
    assert r["by_presentation"]["SRB"]["aliases"]["remaining"] == 4
    assert r["by_presentation"]["BRS"]["aliases"]["remaining"] == 0
    assert r["by_layout"]["SBR_SRB"]["aliases"]["remaining"] == 1
    assert r["by_layout"]["SRB_BRS"]["aliases"]["remaining"] == 0
    for table, n in [("by_presentation", 4), ("by_layout", 16)]:
        cells = r[table]
        assert len(cells) == n
        for key, count in r["aliases"].items():
            assert sum(c["aliases"][key] for c in cells.values()) == count
        for which in ("full", "forced"):
            for edge, counts in r[which]["edges"].items():
                for field, total in counts.items():
                    assert sum(c[which]["edges"][edge][field] for c in cells.values()) == total
    with pytest.raises(ValueError, match="alias"):
        metrics.summarize(d, START, np.tile([7, red], (128, 1)))


def test_same_gates_as_conditional():
    d = perfect(START)
    d["top"][:51, [0, 5]] = 2518
    for passed in (True, False):
        r = metrics.summarize(d, START, TOKENS)
        assert r["passed"] == passed
        old = prior.summarize(d, START, TOKENS)
        assert all(r[k] == old[k] for k in ("full", "forced", "gates", "passed"))
        d["top"][51, 0] = 2518
    with pytest.raises(ValueError, match="panel"):
        metrics.summarize(perfect(7824), START, TOKENS)


@pytest.mark.parametrize("outcome", ["screen_miss", "validation_miss", "completion_pass", "tamper"])
def test_sealed_screen(monkeypatch, tmp_path, outcome):
    model, *_ = setup_tiny()
    state = ex.fingerprint(model, {}, {})[1]
    for name in ("manifest", "plan"):
        (tmp_path / (name + ".json")).write_text("{}")

    def group(i, n):
        return [{"index": j, "tokens": [7, 3]} for j in range(i, i + n)]

    manifest = {
        "width": 93,
        "preflight": group(0, 16),
        "screen": group(START, 128),
        "validation": group(START + 128, 128),
    }
    order = []

    def evaluate(model, batch, width):
        i = batch[0]["index"]
        order.append(i)
        assert width == 93 and len(batch) == 16
        if i >= 8208:
            lock = json.loads((tmp_path / "selection.json").read_text())
            assert lock["screen"]["passed"] and len(lock["files"]) == 8
            assert all(sha(tmp_path / k) == v for k, v in lock["files"].items())
        d = perfect(i)
        if outcome == "screen_miss" or (i >= 8208 and outcome == "validation_miss"):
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
            ex.run(model, manifest, tmp_path, log, time.monotonic() + 600, state)
        assert order == [0, 0] + list(range(8080, 8208, 16))
        return
    r = ex.run(model, manifest, tmp_path, log, time.monotonic() + 600, state)
    assert r["interpretation"] == outcome and r["decision"] == "stop_for_review"
    assert r["end_explicit_1_5b_on_miss"] == (outcome != "completion_pass")
    assert r["passed"] == (outcome == "completion_pass")
    end = 8208 if outcome == "screen_miss" else 8336
    assert order == [0, 0] + list(range(8080, end, 16))
    assert (r["validation"] is None) == (outcome == "screen_miss")
    assert all(sha(tmp_path / k) == v for k, v in r["files"].items())
    json.dumps(r, allow_nan=False)


def test_reject_misplaced_output_and_scores(tmp_path):
    with pytest.raises(ValueError, match="outside inputs"):
        execute(Namespace(conditional_run=tmp_path, out=tmp_path / "child"))
    manifest = {"screen": [{"tokens": [7, 3]}] * 128}
    with pytest.raises(ValueError, match="boundary"):
        metrics.recount(perfect(START), None, manifest)
    miss = perfect(START)
    miss["top"][:] = 6303
    with pytest.raises(ValueError, match="boundary"):
        metrics.recount(miss, perfect(8208), manifest)
