"""Synthetic CPU parity checks for first-query read replacement."""

import json
import math
from contextlib import ExitStack

import pytest
import torch

from data.manifests import Case
from data.synthetic import _events
from eval import cg_path_vectors as vectors
from eval.cg_path_replay import run_batch
from slrn.cg_k_v2 import CGModel


def _model(arm):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(73)
        return CGModel(arm).eval()


def _cases(split):
    cases = []
    for i, t in enumerate((1, 31, 32, 63) if split == "near" else (160, 202)):
        # Include future writes in near histories and a non-first target in far histories.
        w = t - 1 if split == "near" else 7
        other = [t + 1, t + 3, t + 5] if split == "near" else [0, 9, 13]
        writes = {w: (11 + i, 20 + i), **{p: (j, 101 + j) for j, p in enumerate(other)}}
        questions = {t: w, **{t + 2 * j: p for j, p in enumerate(other, 1)}}
        cases.append(Case(str(i), _events(512, writes, questions, split)))
    return cases


def _inputs(cases):
    fields = [c.sample.public() for c in cases]
    return {k: torch.stack([x[k] for x in fields]) for k in fields[0]}


def _full(model, inputs, reads):
    # W_read_b sees every query in row-major order. Replace only the first
    # projected read per history before the native residual additions.
    def substitute(read):
        def replace(module, args, output):
            edited = output.clone()
            edited[::4] = read
            return edited

        return replace

    with ExitStack() as stack:
        for block, read in zip(model.blocks, reads, strict=True):
            stack.enter_context(block.memory.W_read_b.register_forward_hook(substitute(read)))
        return model(**inputs)[0]


def _reference_score(row, logits):
    target = row["target"]
    pred = int(logits.argmax())
    other = torch.cat((logits[:target], logits[target + 1 :]))
    return {
        "prediction": pred,
        "correct": pred == target,
        "margin": float(logits[target]) - float(other.max()),
        "nll": float(-logits.double().log_softmax(0)[target]),
    }


@pytest.mark.parametrize(("arm", "split"), [("C2-0", "near"), ("Q4-0", "far"), ("D0", "far")])
@torch.inference_mode()
def test_all_logits_match_fresh_full_interventions(arm, split):
    model = _model(arm)
    cases = _cases(split)
    scales = [317.0, 509.0]
    inputs = _inputs(cases)
    samples = [c.sample for c in cases]
    index = torch.arange(len(cases)), torch.tensor([s.queries[0].position for s in samples])
    traces = []
    native = model(**inputs, traces=traces)[0][index]
    metrics, edits = vectors.analyze(model, traces, samples, scales)
    original = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state()
    outputs = []
    with model.head.register_forward_hook(lambda m, args, out: outputs.append(out)):
        rows = run_batch(model, cases, scales)
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(torch.equal(original[k], v) for k, v in model.state_dict().items())
    assert all(not m.training and not m._forward_hooks for m in model.modules())
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows
    assert len(outputs) == 6  # One full call, then unity and four query-only calls.
    assert torch.equal(outputs[0][index], native)
    torch.testing.assert_close(outputs[1], native, rtol=1e-5, atol=1e-5)
    assert [r["case_id"] for r in rows] == [c.case_id for c in cases]
    for i, row in enumerate(rows):
        q = samples[i].queries[0]
        assert row["lag"] == q.position - q.write_position
        assert (row["query"], row["target_write"], row["target"]) == (
            q.position,
            q.write_position,
            20 + i,
        )
        assert set(row["scores"]) == {"native", "S", "U", "D", "SU"}
        assert row["scores"]["native"] == _reference_score(row, native[i])
        for h, block in enumerate(row["blocks"]):
            read = float(traces[h].reads[i, q.position].double().norm()) / 16
            local = float(traces[h].local[i, q.position].double().norm()) / 16
            assert block["read_rms"] == pytest.approx(read)
            assert block["local_rms"] == pytest.approx(local)
            assert block["ratio"] == pytest.approx(read / local)
            assert metrics[i][h].items() <= block.items()

    for name, logits in zip(("S", "U", "D", "SU"), outputs[2:], strict=True):
        expected = _full(model, inputs, edits[name])[index]
        torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-5)
        for row, full in zip(rows, expected, strict=True):
            assert row["scores"][name] == pytest.approx(_reference_score(row, full), abs=1e-5)


@pytest.mark.parametrize("arm", ["C2-0", "M0"])
def test_native_only_and_strict_margin(arm):
    model = _model(arm)
    with torch.no_grad():
        model.head[-1].weight.zero_()
    cases = _cases("near")[:1]
    result = run_batch(model, cases, None)
    assert run_batch(model, cases, None) == result
    assert set(result[0]["scores"]) == {"native"}
    assert result[0]["scores"]["native"] == {
        "prediction": 0,
        "correct": False,
        "margin": 0,
        "nll": pytest.approx(math.log(256)),
    }
    assert len(result[0]["blocks"]) == 2


def test_reject_invalid_replay():
    cases = _cases("near")
    with pytest.raises(ValueError, match="vector arm"):
        run_batch(_model("M0"), cases, [1.0, 2.0])
    model = _model("Q4-0")
    for scales in ([1.0], [1.0, 0.0], [math.inf, 3.0]):
        with pytest.raises(ValueError, match="scales"):
            run_batch(model, cases, scales)
    with pytest.raises(ValueError, match="eval mode"):
        run_batch(model.train(), cases, None)


def test_native_failure_removes_only_own_hook():
    model = _model("D0")
    attention = model.blocks[1].attention
    seen = []

    def fail(module, args):
        raise RuntimeError("interrupted")

    with attention.qkv.register_forward_hook(lambda m, args, out: seen.append(1)):
        with (
            attention.out.register_forward_pre_hook(fail),
            pytest.raises(RuntimeError, match="interrupted"),
        ):
            run_batch(model, _cases("near"), [1.0, 2.0])
        assert len(attention.qkv._forward_hooks) == 1
        assert seen == [1]
    assert not attention.qkv._forward_hooks


def test_replay_disagreement_stops_before_edits():
    model = _model("Q4-0")
    calls = []

    def perturb_query_only(module, args, output):
        calls.append(output.ndim)
        return output + 0.1 if output.ndim == 2 else output

    with (
        model.head.register_forward_hook(perturb_query_only),
        pytest.raises(ValueError, match="disagrees with native logits"),
    ):
        run_batch(model, _cases("far"), [1.0, 2.0])
    assert calls == [3, 2]
    assert not model.blocks[1].attention.qkv._forward_hooks


@pytest.mark.parametrize("error", ["missing", "shape", "nan"])
def test_invalid_edits_fail_closed(monkeypatch, error):
    def invalid(model, traces, samples, scales):
        assert torch.is_inference_mode_enabled()
        edits = {
            k: [torch.zeros(len(samples), 256) for _ in range(2)] for k in ("S", "U", "D", "SU")
        }
        if error == "missing":
            del edits["S"]
        elif error == "shape":
            edits["U"][0] = torch.zeros(1, 256)
        else:
            edits["D"][1][0, 0] = torch.nan
        return [[{}, {}] for _ in samples], edits

    monkeypatch.setattr(vectors, "analyze", invalid)
    model = _model("C2-0")
    with pytest.raises((ValueError, FloatingPointError), match="interventions|replacement reads"):
        run_batch(model, _cases("far"), [1.0, 2.0])
    assert not model.blocks[1].attention.qkv._forward_hooks
