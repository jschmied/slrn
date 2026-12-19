"""Far single-write fixtures with synthetic weights and public events only."""

import json
from dataclasses import replace

import pytest
import torch

from data.synthetic import QUERY, WRITE, _events
from eval import cg_alignment_swap as swap
from eval.cg_alignment_path import forward
from eval.cg_path_replay import _native, _replay
from slrn.cg_k_v2 import CGModel


@pytest.fixture(autouse=True)
def deterministic():
    old = torch.get_deterministic_debug_mode()
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.default_generator.manual_seed(97)
        torch.use_deterministic_algorithms(True)
        try:
            yield
        finally:
            torch.set_deterministic_debug_mode(old)


def _public():
    fields = [
        _events(152, {w: (key, byte)}, {q: w}, "far").public()
        for w, key, byte, q in [(2, 0, 0, 130), (5, 23, 255, 150)]
    ]
    return {k: torch.stack([x[k] for x in fields]) for k in fields[0]}


def _fixture(arm):
    model = CGModel(arm).eval()
    inputs = _public()
    index = (inputs["kind"] == QUERY).nonzero(as_tuple=True)
    _, traces, past = _native(model, inputs, index, True)
    local = traces[0].local[index]
    reads = [tr.reads[index] for tr in traces]
    scales = None if arm == "M0" else [241.0, 419.0]
    full = {"native": forward(model, local, past, reads)}
    if scales:
        scaled = [r * s for r, s in zip(reads, scales, strict=True)]
        full["S"] = forward(model, local, past, scaled)
    off = {k: forward(model, local, past, [torch.zeros_like(local)] * 2) for k in full}
    return model, inputs, local, past, full, off, scales


@pytest.mark.parametrize("arm", ["C2-0", "Q4-0", "M0"])
def test_edit_grid_and_shared_full_reruns(arm):
    args = _fixture(arm)
    model, inputs, _, _, full, _, _ = args
    before = {k: v.clone() for k, v in inputs.items()}
    calls = []

    def observe(module, args, kwargs):
        values = {k: kwargs[k].clone() for k in inputs}
        calls.append((kwargs.get("memory_off", False), values))

    with model.register_forward_pre_hook(observe, with_kwargs=True):
        result = swap.run(*args)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result.keys() == full.keys()
    assert len(calls) == 8
    for i, mask in enumerate((1, 17, 85, 255)):
        expected = before["value"].clone()
        expected[0, 2], expected[1, 5] = mask, 255 ^ mask
        for off, fields in calls[2 * i : 2 * i + 2]:
            assert torch.equal(fields["value"], expected)
            assert all(torch.equal(fields[k], before[k]) for k in ("kind", "lag", "key"))
        assert [x[0] for x in calls[2 * i : 2 * i + 2]] == [False, True]
    assert all(torch.equal(inputs[k], before[k]) for k in inputs)
    assert not any(m._forward_hooks for m in model.modules())
    for histories in result.values():
        assert len(histories) == 2
        for history in histories:
            assert list(history) == ["1", "17", "85", "255"]
            for edit in history.values():
                assert set(edit) == {"natural", "matched"}
                for group in edit.values():
                    assert set(group) == {"0", "1", "both"}
                    for r in group.values():
                        assert r["T_minus_D"] == pytest.approx(
                            r["ff0"] + r["attention1"] + r["ff1"], abs=1e-5
                        )
                        assert r["L_minus_T"] == r["L"] - r["T"]
                        assert r["max_centered"] >= r["rms_centered"] >= 0


def test_replacements_against_independent_query_replay():
    args = _fixture("Q4-0")
    model, inputs, local, past, full, _, scales = args
    result = swap.run(*args)
    index = (inputs["kind"] == QUERY).nonzero(as_tuple=True)
    write = inputs["kind"] == WRITE
    b = inputs["value"][write]
    value = inputs["value"].clone()
    c = value[write] = b ^ 85
    traces = []
    model(**{**inputs, "value": value}, traces=traces)
    for mode, base in full.items():
        original = [base["terms"][f"read{i}"] for i in range(2)]
        for kind in ("natural", "matched"):
            for block in ("0", "1", "both"):
                reads = original.copy()
                for i in [0, 1] if block == "both" else [int(block)]:
                    v = traces[i].reads[index] * (1 if mode == "native" else scales[i])
                    if kind == "matched":
                        length = original[i].double().norm(dim=1, keepdim=True)
                        v = (v.double() * (length / v.double().norm(dim=1, keepdim=True))).float()
                    reads[i] = v
                saved = []
                with model.head.register_forward_pre_hook(
                    lambda m, args, saved=saved: saved.append(args[0])
                ):
                    logits = _replay(model, local, past, reads)
                for j, history in enumerate(result[mode]):
                    row = history["85"][kind][block]
                    h = base["H"][b[j]] - base["H"][c[j]]
                    d = base["d"][j, 0]
                    delta = base["logits"][j].double() - logits[j].double()
                    dr = sum(original[i][j].double() - reads[i][j].double() for i in range(2))
                    dz = base["z"][j].double() - saved[0][j].double()
                    assert row["D"] == pytest.approx(float(h @ dr / d), abs=1e-12)
                    assert row["T"] == pytest.approx(float(h @ dz / d), abs=1e-12)
                    assert row["L"] == float(delta[b[j]] - delta[c[j]])
                    centered = delta - delta.mean()
                    assert row["max_centered"] == float(centered.abs().max())
                    assert row["rms_centered"] == pytest.approx(float(centered.norm() / 16))
                    assert row["prediction"] == int(logits[j].argmax())
                    assert row["prediction_changed"] == int(
                        base["logits"][j].argmax() != logits[j].argmax()
                    )


def test_reject_invalid_public_history():
    with pytest.raises(ValueError, match="public"):
        swap._events({**_public(), "target": torch.tensor([0, 255])})
    for field, t, value in (
        ("kind", 1, WRITE),
        ("kind", 2, 0),
        ("kind", 130, 0),
        ("kind", 129, QUERY),
        ("key", 130, 7),
        ("lag", 130, 128),
        ("value", 2, 256),
    ):
        inputs = _public()
        inputs[field][0, t] = value
        with pytest.raises(ValueError):
            swap._events(inputs)


def test_reject_context_or_memory_off_changes():
    model, inputs, local, past, full, off, scales = _fixture("M0")
    for field in ("keys", "values", "positions"):
        wrong = replace(past, **{field: getattr(past, field) + 1})
        with pytest.raises(ValueError, match="prefix"):
            swap.run(model, inputs, local, wrong, full, off, scales)
    off["native"]["logits"].add_(1)
    with pytest.raises(ValueError, match="00 logits"):
        swap.run(model, inputs, local, past, full, off, scales)


def test_reject_local_or_full_native_disagreement():
    args = _fixture("M0")
    model = args[0]

    def corrupt(module, args, kwargs, result):
        if not kwargs.get("memory_off", False):
            return result[0] + 1, result[1]
        return result

    with (
        model.register_forward_hook(corrupt, with_kwargs=True),
        pytest.raises(ValueError, match="11 logits"),
    ):
        swap.run(*args)
    with (
        model.blocks[0].attention.register_forward_hook(corrupt, with_kwargs=True),
        pytest.raises(ValueError, match="local0"),
    ):
        swap.run(*args)


def test_reject_bad_norm_scale_or_decomposition():
    good = torch.ones(2, 256)
    for invalid in (torch.zeros_like(good), torch.full_like(good, float("inf"))):
        with pytest.raises(ValueError):
            swap._matched(invalid, good)
        with pytest.raises(ValueError):
            swap._matched(good, invalid)
    args = _fixture("C2-0")
    with pytest.raises(ValueError, match="scales"):
        swap.run(*args[:-1], [1, 0])
    args[4]["native"]["z"].add_(1)
    with pytest.raises(ValueError, match="branch sum"):
        swap.run(*args)
