"""Synthetic fixtures only. No scored development prompts."""

import json
import time
from typing import ClassVar

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from test_adapter_stage2 import setup_tiny
from test_adapter_stage2_task_search import panel

from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_compass import decode, experiment, metrics, runner
from slrn.adapter.stage2_compass.inputs import STOP
from slrn.adapter.stage2_composition.experiment import fingerprint
from slrn.adapter.stage2_task_search.experiment import collect


class Tokens:
    pieces: ClassVar = {
        STOP[0]: "<|im_end|>",
        STOP[1]: "<|endoftext|>",
        1: " northeast",
        2: " northwest",
        3: " southeast",
        4: " southwest",
        5: " N",
        6: "E",
        7: " n",
        8: "ortheast",
        9: ".",
        10: " ",
        11: " Northeast",
        12: "\n",
        13: "\u00a0",
        14: " NE",
    }

    def __len__(self):
        return 151665

    def decode(self, seq, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(self.pieces[k] for k in seq if k < len(self))


@pytest.mark.parametrize(
    "ids,word,short",
    [
        ([7, 8, STOP[0]], True, False),
        ([1, 12, STOP[1]], True, False),
        ([5, 6, STOP[0]], False, True),
        ([14, STOP[1]], False, True),
        ([11, STOP[0]], False, False),
        ([1, 9, STOP[0]], False, False),
        ([1, 13, STOP[0]], False, False),
        ([1, 10, 10, 10, 10, 10], False, False),
        ([1, 10, 10, 10, 10, STOP[0]], True, False),
        ([STOP[1]], False, False),
    ],
)
def test_exact_reply(ids, word, short):
    r = metrics.decode_row(Tokens(), ids, 0, ids[0] == 1)
    assert (r["word"], r["abbr"]) == (word, short)
    assert (r["group"] == "prefix") == (ids[0] == 7)


def test_invalid_stop():
    for seq in ([1], [1, STOP[0], STOP[1]], [1] * 7):
        with pytest.raises(ValueError):
            metrics.decode_row(Tokens(), seq, 0, False)


def test_greedy_ties_and_row_freezing(monkeypatch):
    def forward(model, rows, starts, width):
        step = width - 3
        assert rows[0]["ids"] == [20] + ([STOP[0]] if step else [])
        assert rows[1]["ids"] == [30, 40] + [2] * step
        assert starts == [10, 20]
        assert all(r["end"] == len(r["ids"]) - 1 for r in rows)
        x = torch.zeros((2, 151646), dtype=torch.bfloat16)
        x[0, STOP[0]] = 1
        x[1, [8, 2]] = 1
        return x

    monkeypatch.setattr(decode, "forward", forward)
    trace, pins, _ = decode.generate(None, [[20], [30, 40]], [10, 20], 3)
    assert trace["length"].tolist() == [1, 6] and len(pins) == 6
    assert trace["generated"][0].tolist() == [STOP[0], -1, -1, -1, -1, -1]
    assert (trace["generated"][1] == 2).all() and (trace["second_id"][1] == 8).all()
    assert (trace["tie_count"][1] == 2).all()


def test_reference_model_matches_all_steps():
    m = setup_tiny()[0]
    prompts = [[6, 7], [8, 9, 10]]
    starts = [37, 49]
    trace, _, _ = decode.generate(m, prompts, starts, 3)
    for step in range(6):
        x = torch.tensor([ids + [0] * (3 + step - len(ids)) for ids in prompts])
        pos = torch.tensor(starts)[:, None] + torch.arange(x.size(1))
        logits = m(x, position_ids=pos, use_cache=False).logits
        for j, seq in enumerate(prompts):
            seq.append(int(logits[j, len(seq) - 1].argmax()))
            assert seq[-1] == trace["generated"][j, step]


def test_two_panels_recount_and_corruption(tmp_path, monkeypatch):
    for k in ("manifest", "plan"):
        (tmp_path / f"{k}.json").write_text("{}")
    panels = [panel(1), panel(3)]
    for p, item in enumerate(panels):
        item["panel"] = p
    loaded = []

    def load(size):
        if loaded:
            assert (tmp_path / "selection-0.json").exists()
        loaded.append(size)
        model = torch.nn.Linear(1, 1).eval().requires_grad_(False)
        model.device = torch.device("cpu")
        monkeypatch.setitem(runner.STATES, size, fingerprint(model, {}, {})[1])
        return model, {}

    monkeypatch.setattr(decode, "STOP", (16, 17))
    monkeypatch.setattr(metrics, "STOP", (16, 17))

    def forward(model, rows, starts, width):
        logits = torch.zeros((64, 18))
        for k, r in enumerate(rows):
            y = r["ids"][0]
            seq = (
                [y, 16]
                if len(loaded) == 1
                else {1: [7, 8, 16], 2: [2, 9, 16], 3: [3, 17], 4: [4] * 6}[y]
            )
            logits[k, seq[min(width - 1, len(seq) - 1)]] = 1
        return logits

    monkeypatch.setattr(decode, "forward", forward)
    result = runner.run(
        panels, load, tmp_path, Progress(tmp_path), time.monotonic() + 600, Tokens()
    )
    assert result["decision"] == "stop_for_review" and loaded == ["1.5", "3"]
    a, b = result["results"]
    assert a["exact"]["passed"] and not b["exact"]["passed"]
    assert b["overall"]["word"] == 384 and b["overall"]["cap"] == 192
    assert b["recovered"] == 192 and b["lost"] == 384 and b["lost_extra"] == 192
    assert b["groups"]["prefix"]["word"] == 192
    assert len(json.loads((tmp_path / "decoded-1.json").read_text())) == 768
    x = collect(tmp_path, 1)
    x["generated"][0, 0] = 1
    with pytest.raises(ValueError, match="first step drift"):
        metrics.recount(panels[1], x, Tokens())


def test_stop_on_replay_drift(tmp_path, monkeypatch):
    pins = iter((["x"], ["y"]))
    monkeypatch.setattr(experiment, "evaluate", lambda *_: ({"x": np.ones(64)}, next(pins)))
    with pytest.raises(ValueError, match="preflight drift"):
        experiment.screen(
            None, panel(1), tmp_path, Progress(tmp_path), time.monotonic() + 600, {}, Tokens()
        )
    assert not list(tmp_path.glob("selection*"))


def test_unmapped_id_cannot_disappear_into_a_hit():
    r = metrics.decode_row(Tokens(), [1, 151900, STOP[0]], 0, True)
    assert r["unmapped"] and r["raw"] == " northeast" and not r["word"]
