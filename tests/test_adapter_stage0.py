"""Offline dev checks, including independent causal forwards with a tiny real Qwen2."""

import json
from dataclasses import replace
from itertools import combinations

import pytest
import torch

from slrn.adapter.bench import CELLS, COUNT, POOLS, Rendered, draw
from slrn.adapter.evaluate import aggregate, full_context, score
from slrn.adapter.hook import probe
from slrn.adapter.memory import Memory


def example():
    return Rendered(
        tuple(range(16)),
        (199, *range(1, 16)),
        tuple(range(16)),
        (45, 46),
        tuple((1, i, 4) + (7,) * (i % 3) for i in range(8)),
        tuple(range(8)),
        0,
        199,
    )


def test_history_contract():
    for a, b in combinations(POOLS.values(), 2):
        assert set(a).isdisjoint(b)
    for n in CELLS:
        counts = [0] * 4
        for i in range(COUNT):
            h = draw(n, i)
            assert len(set(h.keys)) == len(h.labels) == n
            assert len(set(h.queries)) == 8
            assert sorted(x // (n // 4) for x in h.queries) == [0, 0, 1, 1, 2, 2, 3, 3]
            counts[h.queries[h.change] // (n // 4)] += 1
            assert h.labels[h.queries[h.change]] != h.new
            for index in h.queries:
                name, rel = h.keys[index]
                assert sum(a == name and b != rel for a, b in h.keys) == 1
                assert sum(a != name and b == rel for a, b in h.keys) == 1
        assert counts == [128] * 4
        assert draw(n, 10) == draw(n, 10)
    with pytest.raises(ValueError):
        draw(16, 512)


def predictions(original, edited):
    result = {"top": [original, edited], "nll": [[0.0] * 8] * 2}
    return {"restricted": result, "full": result}


def test_gate_counts_both_sides_of_changed_key_only():
    h = example()
    a = list(h.targets)
    b = [h.new, *a[1:]]
    ok = predictions(a, b)
    unchanged = predictions(a, a)
    wrong_before = predictions(b, b)

    def check(records):
        return aggregate([h] * COUNT, records, list(range(512)))

    assert not check([wrong_before] * COUNT)["pass"]
    assert not check([unchanged] * COUNT)["pass"]
    assert not check([ok] * 409 + [unchanged] * 103)["pass"]
    assert check([ok] * 410 + [unchanged] * 102)["pass"]
    assert check([ok] * 410 + [unchanged] * 102)["restricted"]["strict_count"] == 410

    # 819 errors leave 3277 correct, 820 leave 3276. Every changed key still passes.
    def misses(k):
        return predictions([0] + [99] * k + a[k + 1 :], b)

    assert check([misses(7)] * 117 + [ok] * 395)["pass"]
    assert not check([misses(7)] * 117 + [misses(1)] + [ok] * 394)["pass"]
    with pytest.raises(ValueError):
        check([ok])


def test_metrics_include_full_vocab():
    h = example()
    logits = torch.zeros(2, 8, 601)
    ids = torch.arange(512) + 30
    for i in range(8):
        logits[:, i, ids[i]] = 1
    logits[1, 0, ids[h.new]] = 2
    logits[:, :, 0] = 3
    x = score(logits, h, ids)
    assert x["restricted"]["top"][1][0] == 199
    assert x["full"]["top"] == [[0] * 8] * 2
    assert x["full"]["nll"][0][0] > x["restricted"]["nll"][0][0]
    logits[0, 1, 2] = float("nan")
    with pytest.raises(ValueError):
        score(logits, h, ids)


def test_delta_changes_only_after_first_write():
    x = torch.randn(2, 2, 16)
    a = Memory("GADD", 16, 8)
    d = Memory("GDELTA", 16, 8)
    d.load_state_dict(a.state_dict())
    single = x[:, :1]
    assert torch.equal(a.scan(a.extract(single)), d.scan(d.extract(single)))
    items = d.extract(x)
    assert not torch.equal(d.scan(items), d.scan(tuple(z.flip(1) for z in items)))


@pytest.fixture
def tiny():
    hf = pytest.importorskip("transformers")
    torch.manual_seed(3883)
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


def test_shared_prefix_matches_independent_forwards(tiny):
    h = example()
    actual = full_context(tiny, h)
    for version, prefix in enumerate((h.original, h.edited)):
        for j, q in enumerate(h.suffixes):
            ids = torch.tensor([prefix + h.gap + q])
            isolated = tiny(ids, use_cache=False, logits_to_keep=1).logits
            torch.testing.assert_close(actual[version, j], isolated[0, 0], atol=2e-6, rtol=1e-5)
    changed = replace(h, suffixes=((200, 300, 400), *h.suffixes[1:]))
    other = full_context(tiny, changed)
    assert torch.equal(actual[:, 1:], other[:, 1:])
    assert not torch.equal(actual[:, 0], other[:, 0])


def test_directory_loader_and_backward_only(tiny, tmp_path):
    from slrn.adapter.stage0 import load_model

    tiny.save_pretrained(tmp_path)
    model = load_model(tmp_path).eval().requires_grad_(False)
    assert model.dtype == torch.bfloat16
    before = {n: p.clone() for n, p in model.named_parameters()}
    result = probe(model, example(), list(range(512)))
    assert [len(r["gradient_norms"]) for r in result["arms"].values()] == [5, 10, 10]
    assert all(p.grad is None and torch.equal(p, before[n]) for n, p in model.named_parameters())
    assert not any(m._forward_hooks for m in model.modules())


def test_fallback_requires_intact_complete_miss(tiny, tmp_path):
    from slrn.adapter import stage0 as s

    h = example()
    values = list(range(512))
    cells = {n: [h] * COUNT for n in CELLS}
    data = {
        "model": s.PINS["0.5"],
        "libraries": s.libraries(),
        "source": s.source_hashes(),
        "decision": "try_1.5",
        "data_sha256": s.DATA_SHA,
        "value_ids": values,
        "cells": {},
    }
    with pytest.raises(ValueError):
        s.verify_fallback(None, cells, values)
    a = list(h.targets)
    for n in CELLS:
        b = [199, *a[1:]] if n == 16 else a
        rows = [{"index": i, **predictions(a, b)} for i in range(COUNT)]
        f = tmp_path / f"dev-{n}.jsonl"
        f.write_text("".join(json.dumps(x) + "\n" for x in rows))
        data["cells"][str(n)] = {"sha256": s.sha(f), "scores": aggregate(cells[n], rows, values)}
    report = tmp_path / "report.json"
    report.write_text(json.dumps(data))
    s.verify_fallback(tmp_path, cells, values)
    old = dict(data, data_sha256="f5a22654a795926754c1922566e1befee5dd5df61f8d8bf08c81aeeb32888a59")
    report.write_text(json.dumps(old))
    with pytest.raises(ValueError, match="primary miss"):
        s.verify_fallback(tmp_path, cells, values)
    report.write_text(json.dumps(data))
    f.write_text("")
    with pytest.raises(ValueError, match="evidence"):
        s.verify_fallback(tmp_path, cells, values)
    data["decision"] = "keep_0.5"
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="miss"):
        s.verify_fallback(tmp_path, cells, values)


def test_stage0_parameter_counts():
    for arm, expected in (("ADD0", 172097), ("GADD", 230466), ("GDELTA", 230466)):
        assert sum(p.numel() for p in Memory(arm, 896, 64).parameters()) == expected


@pytest.fixture
def renderer():
    # Offline fixture with distinct whitespace-prefixed words and character offsets.
    import re
    from types import SimpleNamespace

    from slrn.adapter.bench import WORDS, Renderer

    class Tokenizer:
        def __init__(self):
            self.vocab = {" " + w: i for i, w in enumerate(WORDS)}

        def __call__(self, text, **kw):
            assert kw.get("truncation") is False
            matches = list(re.finditer(r" ?[a-zA-Z]+|.", text, re.DOTALL))
            return SimpleNamespace(
                input_ids=[self.vocab.setdefault(m[0], len(self.vocab)) for m in matches],
                offset_mapping=[m.span() for m in matches],
            )

        def encode(self, text, **kw):
            return self(text, **kw).input_ids

        def apply_chat_template(self, messages, **kw):
            return "<|im_end|>\n".join(
                "<|im_start|>" + m["role"] + "\n" + m["content"] for m in messages
            )

    return Renderer(Tokenizer())


def test_renderer_rejects_bad_boundaries(renderer):
    tok = renderer.tok
    h = draw(16, 0)
    row = renderer.render(h)
    assert len(row.gap) == 512 and len(row.writes) == 16
    with pytest.raises(ValueError, match="one value"):
        renderer.render(replace(h, new=h.labels[h.queries[h.change]]))
    with pytest.raises(ValueError, match="gap"):
        renderer.render(replace(h, gap=""))
    tok.apply_chat_template = lambda *a, **k: "wrong"
    with pytest.raises(ValueError, match="template"):
        renderer.render(h)


@pytest.mark.parametrize("n", CELLS)
def test_r6_exact_stems_and_label_independence(renderer, n):
    h = draw(n, 5)
    row = renderer.render(h)
    for q, suffix in zip(h.queries, row.suffixes, strict=True):
        name, rel = h.keys[q]
        stem = f" The {rel} code for {name} is"
        ids = renderer.encode(stem)
        assert suffix == renderer.encode(
            " Which code word completes the following record?"
            "<|im_end|>\n<|im_start|>assistant\nAnswer:" + stem
        )
        assert suffix[-len(ids) :] == ids
        mark = row.writes[q]
        for write in (row.original, row.edited):
            assert write[mark - len(ids) : mark] == ids
    other = replace(h, labels=tuple((x + 1) % 512 for x in h.labels), new=(h.new + 1) % 512)
    assert renderer.render(other).suffixes == row.suffixes
    with pytest.raises(ValueError, match="duplicate record"):
        renderer.render(replace(h, keys=(h.keys[1], *h.keys[1:])))


@pytest.mark.parametrize("where", ["fact", "answer"])
def test_r6_rejects_context_dependent_stem_ids(renderer, where):
    # Same text, different IDs only in the actual context of the key.
    h = draw(16, 3)
    call = type(renderer.tok).__call__

    def corrupt(self, text, **kw):
        enc = call(self, text, **kw)
        if (
            where == "fact"
            and text.startswith(renderer.header)
            and "<|im_start|>assistant" not in text
        ):
            at = text.index(" The ")
        elif where == "answer" and "Answer: The " in text:
            at = text.index(" The ", text.index("Answer:"))
        else:
            return enc
        index = next(i for i, (start, _) in enumerate(enc.offset_mapping) if start == at)
        enc.input_ids[index] += 5000
        return enc

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(type(renderer.tok), "__call__", corrupt)
        with pytest.raises(ValueError, match=where + " stem IDs changed"):
            renderer.render(h)


def test_r6_rejects_changed_write_or_gap_digest(renderer, monkeypatch):
    from slrn.adapter import bench

    monkeypatch.setattr(bench, "COUNT", 1)
    with pytest.raises(ValueError, match="r5 draws or write/gap IDs changed"):
        bench.prepare(renderer.tok)
