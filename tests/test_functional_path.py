"""CPU-only first-query fixtures with colliding edits and unequal query positions."""

import json
from dataclasses import replace

import pytest
import torch

from data.manifests import Case
from data.synthetic import _events
from eval import functional_path as path
from eval import screen
from slrn.functional_model import FunctionalModel


def _fixture(name="S32", n=1):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(29)
        model = FunctionalModel(name).eval()
    samples, replacements = [], []
    for i, b in enumerate((0, 255)):
        w, c = i * (n - 1), b ^ (1 + i)
        writes = {j: (j + 1, c) for j in range(n)}
        writes[w] = (w + 1, b)
        queries = {128 + w + i: w}
        if n > 1:
            queries.update({200 + j: j for j in range(1, 8)})
        sample = _events(512, writes, queries, "far")
        samples.append(sample)
        value = sample.value.clone()
        value[w] = c
        replacements.append(replace(sample, value=value))
    return model, samples, replacements


@torch.no_grad()
def _screen(model, samples):
    cases = [Case(str(i), s) for i, s in enumerate(samples)]
    return torch.stack([x[2] for x in screen._batch(model, cases, "cpu", False, None)])


def _assert_score(score, logits, label, old, new):
    values = logits.double()
    assert score["rank"] == int((values >= values[label]).sum())
    assert score["prediction"] == int(values.argmax())
    assert score["correct"] == (score["prediction"] == label)
    assert score["nll"] == pytest.approx(-float(values.log_softmax(0)[label]))
    rival = torch.cat((values[:label], values[label + 1 :])).max()
    assert score["margin"] == float(values[label] - rival)
    assert score["old_minus_new"] == float(values[old] - values[new])


@pytest.mark.parametrize("name", ["S32", "M0"])
@pytest.mark.parametrize("n", [1, 16, 32])
def test_native_scores_and_interference(name, n):
    model, samples, edited = _fixture(name, n)
    intact = _screen(model, samples)
    alternate = _screen(model, edited)
    public = {k: torch.stack([s.public()[k] for s in samples]) for k in samples[0].public()}
    index = torch.arange(2), torch.tensor([s.queries[0].position for s in samples])
    with torch.inference_mode():
        off = model(**public, memory_off=True)[0][index]
        traces = []
        model(**public, traces=traces)
        read = traces[0].reads[index] + traces[1].reads[index]
        direct = model.head(read)
    rows = path.batch(model, samples, edited, intact, lambda: None)
    json.dumps(rows, allow_nan=False)
    for i, (s, r) in enumerate(zip(samples, rows, strict=True)):
        q = s.queries[0]
        b, c = r["target"], r["replacement"]
        assert (r["query"], r["target_write"]) == (q.position, q.write_position)
        assert b == s.value[q.write_position] and c == b ^ (1 + i)
        assert tuple(r["paths"]) == (path.MASKS if n == 1 else ("00", "11"))
        _assert_score(r["direct"], direct[i], b, b, c)
        for side, label, native in (("old", b, intact), ("new", c, alternate)):
            _assert_score(r["paths"]["11"][side], native[i], label, b, c)
            _assert_score(r["paths"]["00"][side], off[i], label, b, c)
        assert len(r["interference"]) == (1 if name == "S32" else 2)
        assert r["other_writes"] == [j for j in range(n) if j != q.write_position]
        for m in r["interference"]:
            assert m["target_coefficient"] == pytest.approx(1)
            assert len(m["other_key_squared"]) == n - 1
            assert all(0 <= x <= 1 for x in m["other_key_squared"])
        total = r["summed"]
        torch.testing.assert_close(
            torch.tensor(total["target"]) + torch.tensor(total["other"]), read[i]
        )
        if n == 1:
            assert total["other_over_target"] == 0
            assert r["paths"]["01"] != r["paths"]["10"]
        else:
            assert total["other_over_target"] > 0


def test_ties_and_undefined_ratios():
    model, samples, edited = _fixture()
    with torch.no_grad():
        model.head[-1].weight.zero_()
        model.memory.W_out.weight.zero_()
    rows = path.batch(model, samples, edited, _screen(model, samples), lambda: None)
    assert rows[0]["summed"]["other_over_target"] is None
    assert rows[0]["interference"][0]["projected"]["other_over_target"] is None
    for pair in rows[0]["paths"].values():
        assert pair["old"]["correct"] and not pair["new"]["correct"]
        assert pair["old"]["rank"] == pair["new"]["rank"] == 256
        assert pair["old"]["margin"] == pair["new"]["margin"] == 0


@pytest.mark.parametrize("change", ["target", "other", "same", "key", "screen"])
def test_invalid_pairs(change):
    model, samples, edited = _fixture(n=16)
    intact = _screen(model, samples)
    if change == "target":
        samples[0].targets[128] += 1
    elif change == "other":
        edited[0].value[1] += 1
    elif change == "same":
        edited[0] = samples[0]
    elif change == "key":
        edited[0] = replace(edited[0], key=edited[0].key + 1)
    else:
        intact[0, 123] += 1
    with pytest.raises(ValueError):
        path.batch(model, samples, edited, intact, lambda: None)


@pytest.mark.parametrize("fault", ["same-byte", "off path", "memory-off", "edited logits"])
def test_replay_integrity(fault, monkeypatch):
    model, samples, edited = _fixture()
    intact = _screen(model, samples)
    module, attr, call = {
        "same-byte": (path, "_component", 2),
        "off path": (path, "_replay", 2),
        "memory-off": (screen, "_forward", 2),
        "edited logits": (path, "_replay", 8),
    }[fault]
    original = getattr(module, attr)
    count = 0

    def corrupt(*args, **kwargs):
        nonlocal count
        count += 1
        result = original(*args, **kwargs)
        if count == call:
            result[0, 123] += 1 if fault == "edited logits" else 1e-5
        return result

    monkeypatch.setattr(module, attr, corrupt)
    with pytest.raises(ValueError, match=fault):
        path.batch(model, samples, edited, intact, lambda: None)


@pytest.mark.parametrize("field", ["positions", "keys", "values"])
def test_changed_prefix(field, monkeypatch):
    model, samples, edited = _fixture()
    intact = _screen(model, samples)
    native = path._native

    def corrupt(model, inputs, index, replay):
        logits, traces, past = native(model, inputs, index, replay)
        if inputs["value"][0, 0] == 1:
            getattr(past, field).add_(1)
        return logits, traces, past

    monkeypatch.setattr(path, "_native", corrupt)
    with pytest.raises(ValueError, match=f"prefix {field}"):
        path.batch(model, samples, edited, intact, lambda: None)
