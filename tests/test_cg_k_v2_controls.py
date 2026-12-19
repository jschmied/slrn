"""CPU fixtures for the v2 control gate and descriptive attention measurements."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest
import torch

from data import cg_k_v2, manifests
from data.manifests import Case, fingerprint
from data.synthetic import WRITE, _events
from eval import cg_k_v2_attention as attention
from eval import cg_k_v2_controls as controls
from slrn.attention import rope
from slrn.cg_k_v2 import CGModel


def _model(name="T0"):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(61)
        return CGModel(name)


def test_control_miss_locks_v2_validation_only(tmp_path, monkeypatch):
    # Exercise the actual v2 replay with one CPU fixture per cell.
    replay = manifests.iter_cases

    def small(name, *, seed, phase, count):
        assert (name, seed, phase, count) == ("A-K", 62, "validation", 1000)
        return replay(name, seed=seed, phase=phase, count=1)

    monkeypatch.setattr(manifests, "iter_cases", small)
    monkeypatch.setattr(controls, "_COUNT", 1)
    models = {"T0": _model(), "T1": _model("T1").eval()}
    result = controls.controls(models, tmp_path, lambda: None)
    assert models["T0"].training and not models["T1"].training
    assert not result["passed"] and not result["validation"]["T0"]["passed"]
    assert result["validation"]["T0"]["split"] == "far"
    assert result["validation"]["T1"]["split"] == "near"
    assert "controls" not in result and set(result["manifests"]) == {"validation"}
    assert result["manifests"]["validation"]["recipe"]["seed"] == 62
    folder = tmp_path / "controls"
    lock = (folder / "validation.json").read_bytes()
    assert result["validation_sha256"] == sha256(lock).hexdigest()
    for arm, report in json.loads(lock)["reports"].items():
        assert report["variant"] == f"cg-k-v2/{arm}"
    assert not list(folder.glob("*/paired.jsonl"))
    assert json.loads((folder / "decision.json").read_bytes()) == result


def test_wrong_namespace_arm_or_step_rejected_before_stream(tmp_path):
    model = _model()
    local = _model("T1")
    with pytest.raises(ValueError, match="step"):
        attention.measure(model, 977, tmp_path, lambda: None)
    model.variant = "cg-k-v1/T0"
    with pytest.raises(ValueError, match="wrong CG-K control"):
        controls.controls({"T0": model, "T1": local}, tmp_path, lambda: None)
    for wrong in (model, local):
        with pytest.raises(ValueError, match="FP32 T0"):
            attention.measure(wrong, 1220, tmp_path, lambda: None)
    assert not list(tmp_path.iterdir())


def _case(i):
    # Two equal bytes, only one of them queried. Zero is also a valid written byte.
    writes = {j: (j + i, j if j < 15 else 1) for j in range(16)}
    sample = _events(512, writes, {128 + j + i % 8: j for j in range(8)}, "far")
    return Case(f"id-{128 - i}", sample, source="A-K", phase="validation")


def _prefix(name, check):
    assert name == "validation"
    yield replace(_case(0), sample=replace(_case(0).sample, split="near"))
    for i in range(128):
        check()
        yield _case(i)
    pytest.fail("read beyond the first 128 far/16 histories")


def _full_reference(model, cases, rows):
    # Independent full 512 x 512 causal matrix, from the raw Q and K projections.
    raw = []
    fields = [case.sample.public() for case in cases]
    inputs = {k: torch.stack([x[k] for x in fields]) for k in fields[0]}
    with model.blocks[1].attention.qkv.register_forward_hook(lambda m, args, out: raw.append(out)):
        logits, _ = model(**inputs)
    q, k, _ = raw[0].view(len(cases), 512, 8, 64).transpose(1, 2).split((4, 2, 2), 1)
    pos = torch.arange(512).expand(len(cases), -1)
    keys = rope(k, pos).repeat_interleave(2, dim=1)
    full = rope(q, pos) @ keys.transpose(2, 3)
    future = torch.ones(512, 512, dtype=torch.bool).triu(1)
    weights = (full / 64**0.5).masked_fill(future, -torch.inf).softmax(-1)
    for i, case in enumerate(cases):
        sample = case.sample
        for j, query in enumerate(sample.queries):
            t, w = query.position, query.write_position
            row = rows[8 * i + j]
            pred = logits[i, t].argmax().item()
            assert (row["prediction"], row["target"]) == (pred, int(sample.targets[t]))
            assert row["correct"] == (pred == row["target"])
            visible = sample.kind[: t + 1] == WRITE
            values = sample.value[: t + 1][visible].tolist()
            assert row["any_write"] == (pred in values)
            assert row["unique"] == (values.count(row["target"]) == 1)
            scores = full[i, :, t, : t + 1]
            assert row["ranks"] == (scores[:, visible] >= scores[:, w, None]).sum(1).tolist()
            probs = weights[i, :, t, : t + 1]
            assert row["target_mass"] == pytest.approx(probs[:, w].tolist(), abs=1e-7)
            assert row["nonwrite_mass"] == pytest.approx(probs[:, ~visible].sum(1).tolist())
            visible[w] = False
            assert row["other_write_mass"] == pytest.approx(probs[:, visible].sum(1).tolist())


@torch.inference_mode()
def test_measure_prefix_reference_and_no_mutation(tmp_path, monkeypatch):
    monkeypatch.setattr(cg_k_v2, "cases", _prefix)
    model = _model()
    model.blocks[0].eval()
    modes = [m.training for m in model.modules()]
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state()
    report = attention.measure(model, 1220, tmp_path, lambda: None)
    assert torch.equal(rng, torch.get_rng_state())
    assert [m.training for m in model.modules()] == modes
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(not m._forward_hooks for m in model.modules())
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert (report["step"], report["data_seed"], report["histories"]) == (1220, 62, 128)
    path = tmp_path / report["rows_file"]
    assert path.name == "attention-1220.jsonl" and path.stat().st_mode & 0o077 == 0
    data = path.read_bytes()
    assert sha256(data).hexdigest() == report["rows_sha256"]
    rows = [json.loads(line) for line in data.splitlines()]
    cases = [_case(i) for i in range(128)]
    assert sha256(b"".join(map(fingerprint, cases))).hexdigest() == report["input_sha256"]
    assert [(r["case_id"], r["position"]) for r in rows] == [
        (c.case_id, q.position) for c in cases for q in c.sample.queries
    ]
    _full_reference(model.eval(), cases[:2], rows)
    for key, group in (("all", rows), ("unique", [r for r in rows if r["unique"]])):
        summary = report[key]
        assert summary["queries"] == len(group) == 128 * (8 if key == "all" else 7)
        assert summary["any_write"] == sum(r["any_write"] for r in group)
        assert summary["correct"] == sum(r["correct"] for r in group)
        assert len(summary["heads"]) == 4
        for i, head in enumerate(summary["heads"]):
            ranks = [r["ranks"][i] for r in group]
            assert head["rank_hist"] == [ranks.count(j) for j in range(1, 17)]
            assert head["top1"] == ranks.count(1)
            for k in ("target_mass", "other_write_mass", "nonwrite_mass"):
                assert head[k] == pytest.approx(sum(r[k][i] for r in group) / len(group))
    with pytest.raises(FileExistsError):
        attention.measure(model, 1220, tmp_path, lambda: None)
    assert path.read_bytes() == data


@torch.inference_mode()
def test_wrong_written_byte_and_duplicate_target():
    model = _model().eval()
    model.head[-1].weight.zero_()  # All predictions are byte zero.
    rows = list(attention._batch(model, [_case(0)], torch.device("cpu")))
    assert all(r["any_write"] for r in rows)
    assert [r["position"] for r in rows if r["correct"]] == [128]
    assert [r["target"] for r in rows if not r["unique"]] == [1]


def test_ties_self_and_future():
    q = torch.ones(1, 4, 64)
    keys = torch.zeros(1, 2, 4, 64)
    keys[:, :, 3] = 100
    ranks, target, others, nonwrites = attention._attention(
        q,
        keys,
        torch.tensor([[True, True, False, False]]),
        torch.tensor([[True, True, True, False]]),
        torch.tensor([0]),
    )
    assert ranks == [[2] * 4]
    for mass in (target, others, nonwrites):
        assert mass[0] == pytest.approx([1 / 3] * 4)
    keys[0, 0, 0] = torch.inf
    with pytest.raises(FloatingPointError, match="scores"):
        attention._attention(q, keys, None, None, None)


def test_descriptive_threshold_independent_of_correctness():
    rows = [
        {
            "correct": False,
            "any_write": True,
            "ranks": [1] * 4,
            "target_mass": [0.1] * 4,
            "other_write_mass": [0.7] * 4,
            "nonwrite_mass": [0.2] * 4,
        }
        for _ in range(10)
    ]
    for h in range(4):
        rows[h]["ranks"][h] = 2
    summary = attention._summary(rows)
    assert summary["correct"] == 0 and summary["queries"] == 10
    assert summary["all_heads_top1_ge_90"] is True
    assert all(h["top1"] == 9 and h["top1_rate"] == 0.9 for h in summary["heads"])
    rows[-1]["ranks"][3] = 2
    assert attention._summary(rows)["all_heads_top1_ge_90"] is False
    rows[0]["target_mass"][0] += 0.01
    rows[1]["target_mass"][0] -= 0.01
    with pytest.raises(ValueError, match="mass partition"):
        attention._summary(rows)
    empty = attention._summary([])
    assert empty["all_heads_top1_ge_90"] is None
    assert all(h["top1_rate"] is None for h in empty["heads"])


def test_bad_streams():
    case = _case(0)
    for stream, error in (
        ([case], "incomplete"),
        ([case, case], "duplicate"),
        ([replace(case, phase="screening")], "validation"),
        (
            [replace(case, sample=replace(case.sample, queries=case.sample.queries[:-1]))],
            "metadata",
        ),
    ):
        with pytest.raises(ValueError, match=error):
            attention._select(stream, lambda: None)


@pytest.mark.parametrize("step", [245, 971])
def test_forward_failure_removes_observer(tmp_path, monkeypatch, step):
    monkeypatch.setattr(cg_k_v2, "cases", _prefix)
    model = _model()
    qkv = model.blocks[1].attention.qkv

    def stop(*args):
        assert len(qkv._forward_hooks) == 1
        raise TimeoutError

    with (
        model.blocks[1].attention.out.register_forward_pre_hook(stop),
        pytest.raises(TimeoutError),
    ):
        attention.measure(model, step, tmp_path, lambda: None)
    assert model.training and not qkv._forward_hooks
    assert (tmp_path / f"attention-{step}.jsonl").read_bytes() == b""
