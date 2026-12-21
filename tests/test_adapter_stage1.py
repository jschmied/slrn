"""Small real Qwen2 blocks, no checkpoint or GPU."""

import pytest
import torch

from slrn.adapter.bench import Rendered, draw
from slrn.adapter.s1_data import BATCH, budgeted, make_case, sample
from slrn.adapter.s1_model import CANDIDATES, cache, calibrated


def examples(n=BATCH):
    result = []
    for i in range(n):
        h = sample("probe", i)
        prefix = tuple(x for k in h.labels for x in (k + 20, 7)) + (8,) * (i % 3)
        edited = list(prefix)
        edited[2 * h.queries[h.change]] = h.new + 20
        row = Rendered(
            prefix,
            tuple(edited),
            tuple(range(0, 32, 2)),
            (10, 11),
            tuple((1, j + 1, 4) + (5,) * (j % 3) for j in range(8)),
            tuple(h.labels[q] for q in h.queries),
            h.change,
            h.new,
        )
        result.append(make_case(i, h, row, 7))
    return result


@pytest.fixture
def model():
    hf = pytest.importorskip("transformers")
    torch.manual_seed(2026)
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


def test_datasets():
    with pytest.raises(ValueError):
        sample("test", 0)
    for i in range(16):
        h = sample("train", i)
        assert h == sample("train", i) and h != sample("calibration", i)
        assert {k[0] for k in h.keys}.isdisjoint(k[0] for k in draw(16, i).keys)
        for q in h.queries:
            for field in (0, 1):
                assert sum(k[field] == h.keys[q][field] for k in h.keys) == 2
    cases = examples(2 * BATCH)
    cap = sum(len(c.row.original) for c in cases) - 1
    selected, next_cost = budgeted(cases.__getitem__, cap)
    assert selected == cases[:BATCH] and next_cost == cap + 1 - sum(
        len(c.row.original) for c in selected
    )
    for c in cases:
        assert sorted(c.wrong()) == sorted(c.row.original)
        assert all(i != j for i, j in enumerate(c.permutation))
        assert [c.wrong()[2 * q] - 20 for q in c.history.queries] == c.targets("wrong")
    with pytest.raises(ValueError, match="marker"):
        make_case(0, c.history, c.row, 8)


def test_real_qwen_boundaries(model):
    from slrn.adapter.s1_check import check_arm, check_inputs

    cases = examples(3)
    values = torch.arange(512) + 20
    f = cache(model, cases, True)
    inputs = check_inputs(model, cases, f, values)
    for i, c in enumerate(cases):
        for j, s in enumerate(c.row.suffixes):
            pos = torch.arange(len(s))[None] + len(c.row.original) + len(c.row.gap)
            y = model(torch.tensor([s]), position_ids=pos, use_cache=False).logits[0, -1]
            torch.testing.assert_close(y, inputs[1][8 * i + j], atol=2e-6, rtol=1e-5)
    for diagnostic in (None, "MARK", "BLIND"):
        for candidate in CANDIDATES:
            a, r = calibrated(model, [f], candidate, diagnostic)
            check_arm(model, a, cases, f, values, inputs)
            if candidate == "GADD":
                scale = r["scale"]
            if candidate == "COMMON":
                assert r["scale"] == scale
            else:
                assert r["calibrated"] == pytest.approx(0.1)
            if diagnostic == "BLIND":
                assert not hasattr(a, "query")
                assert torch.equal(
                    a.direction(f.questions.hidden)[0, 0], a.direction(f.questions.hidden)[1, 1]
                )
    assert all(p.grad is None for p in model.parameters())


def test_paired_contrasts_and_decisions():
    from slrn.adapter.s1_metrics import bounds, records, select, summary

    cases = examples(64)
    values = torch.arange(512) + 20
    gold = torch.tensor([c.row.targets for c in cases])

    def predictions(variant):
        answers = torch.tensor([c.targets(variant) for c in cases])
        if variant in ("off", "shuffle"):
            answers = (gold + 1) % 512
        x = torch.zeros(answers.numel(), 600)
        x.scatter_(1, values[answers].reshape(-1, 1), 20)
        return records(x, cases, values, variant)

    results = {k: predictions(k) for k in ("original", "edited", "wrong", "shuffle", "off")}
    gate = bounds(cases, results)
    assert gate["passed"] and gate["limits"]["gain_wrong"]["lower"] == 1
    for space in ("restricted", "full"):
        report = summary(cases, results, values.tolist(), space)
        assert report["strict"] == len(cases) and report["flips"] == 0
        assert report["wrong"]["hits"] == len(cases) * 8
        assert report["wrong"]["original_hits"] == report["wrong"]["collisions"]
        assert gate["limits"]["gain_wrong"]["denominator"] == report["wrong"]["eligible"]
        assert sum(g["queries"] for g in report["foils"].values()) == len(cases) * 16
    reports = {k: {"gate": gate, "restricted": report, "midpoint_nll": 1} for k in CANDIDATES}
    assert select(reports) == "ADD0"
    with pytest.raises(ValueError, match="mispaired"):
        bounds(cases, {**results, "off": results["off"][::-1]})
    leak = bounds(cases, {**results, "shuffle": results["original"]})
    assert not leak["clean"] and not leak["passed"]
    assert select({k: {"gate": leak} for k in CANDIDATES}) == "stop_leakage"
    unchanged = bounds(cases, {**results, "edited": results["original"]})
    assert unchanged["clean"] and not unchanged["passed"]
    for r in reports.values():
        r["gate"] = unchanged
    assert select(reports) == "consider_2M"
    for r in reports.values():
        r["midpoint_nll"] = 0
    assert select(reports) == "consider_layers_8_16"


def test_cpu_preflight_and_receipt(model, tmp_path):
    import json

    from slrn.adapter.s1_data import counts
    from slrn.adapter.stage1 import admit, preflight, sha

    cases = examples(2 * BATCH)
    data = {k: counts(cases) for k in ("dev", "calibration", "probe", "train")}
    manifest = {"data": data, "updates": 2}
    result = preflight(
        model, {"calibration": cases, "probe": cases}, manifest, torch.arange(512) + 20, tmp_path
    )
    assert result["decision"] == "stop_for_repricing" and len(result["arms"]) == 12
    events = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    done = [e for e in events if e["event"] == "done"]
    assert len(events) == 2 * len(done) and all(e["seconds"] > 0 for e in done)
    assert sum(e["seconds"] for e in done if e["phase"] == "probe_cache") == result["lower_s"]
    for key, arm in result["arms"].items():
        rows = [e for e in done if e.get("arm") == key]
        assert [e["phase"] for e in rows] == [
            "calibrate",
            "check_arm",
            "optimizer",
            "update",
            "update",
            "evaluate",
        ]
        steps = rows[3:5]
        assert [e["step"] for e in steps] == [1, 2]
        assert sum(e["positions"] for e in steps) == data["probe"]["queries"]
        assert [e["seconds"] for e in steps] == [x["seconds"] for x in arm["steps"]]
        assert sum(e["seconds"] for e in steps) == arm["train_s"]
        assert rows[-1]["seconds"] == arm["eval_s"]
    path = tmp_path / "report.json"
    result.update(mode="preflight", metadata=manifest, frozen=True, elapsed_s=12)
    path.write_text(json.dumps(result, allow_nan=False))
    admit(path, sha(path), manifest)
    with pytest.raises(ValueError, match="hash"):
        admit(path, "wrong", manifest)
    with pytest.raises(ValueError, match="stale"):
        admit(path, sha(path), {})
    result["arms"]["COMMON-MARK"]["checks"]["gradient_relative"] = 0.002
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="invalid preflight"):
        admit(path, sha(path), manifest)
    del result["arms"]["COMMON-MARK"]
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="incomplete"):
        admit(path, sha(path), manifest)


def test_tiny_screen_and_diagnostics(model, tmp_path, monkeypatch):
    from slrn.adapter import s1_fit

    cases = examples(2 * BATCH)
    before = [p.clone() for p in model.parameters()]
    # Exercise both diagnostic fits irrespective of this random model's dev result.
    monkeypatch.setattr(s1_fit, "select", lambda reports: "COMMON")
    report = s1_fit.screen(
        model,
        {"calibration": cases, "dev": cases, "train": cases},
        torch.arange(512) + 20,
        tmp_path,
    )
    assert set(report["arms"]) == {*CANDIDATES, "BLIND", "MARK"}
    for k in report["arms"]:
        assert (tmp_path / f"{k}.safetensors").exists()
        assert len((tmp_path / f"{k}.jsonl").read_text().splitlines()) == 2
    assert all(
        torch.equal(x, y) and y.grad is None
        for x, y in zip(before, model.parameters(), strict=True)
    )


def test_deadline():
    import multiprocessing
    import time

    pytest.importorskip("transformers")
    from slrn.adapter.stage1 import bounded

    p = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(20,))
    with pytest.raises(TimeoutError):
        bounded(p, 0.1)
    assert not p.is_alive()


def test_bf16_reencoding_and_shuffle(model):
    from dataclasses import replace

    from slrn.adapter.s1_check import check_arm, check_inputs
    from slrn.adapter.s1_fit import evaluate
    from slrn.adapter.s1_metrics import records
    from slrn.adapter.s1_model import logits

    model.bfloat16()
    cases = examples()
    values = torch.arange(512) + 20
    f = cache(model, cases, True)
    wrong = [replace(c, row=replace(c.row, original=c.wrong())) for c in cases]
    assert torch.equal(f.writes["wrong"], cache(model, wrong).writes["original"])
    assert not torch.equal(f.writes["wrong"], f.writes["original"])
    adapter, _ = calibrated(model, [f], "GDELTA")
    check_arm(model, adapter, cases, f, values, check_inputs(model, cases, f, values))
    result = evaluate(model, adapter, [f], cases, values, ["shuffle"])
    state = adapter.state(f)[[i ^ 1 for i in range(len(cases))]]
    assert result["shuffle"] == records(
        logits(model, f.questions, adapter, state), cases, values, "shuffle"
    )


def test_interrupted_second_update_keeps_first_measurement(model, tmp_path, monkeypatch):
    import json

    from slrn.adapter import stage1
    from slrn.adapter.s1_data import counts

    cases = examples(2 * BATCH)
    manifest = {"data": {"probe": counts(cases)}, "updates": 2}
    original = stage1.update

    def interrupt(model, adapter, opt, features, y, i, steps):
        if i == 1:
            raise TimeoutError("second update")
        return original(model, adapter, opt, features, y, i, steps)

    monkeypatch.setattr(stage1, "update", interrupt)
    with pytest.raises(TimeoutError, match="second update"):
        stage1.preflight(
            model,
            {"calibration": cases, "probe": cases},
            manifest,
            torch.arange(512) + 20,
            tmp_path,
        )
    events = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert [(e["step"], e["event"]) for e in events[-3:]] == [
        (1, "start"),
        (1, "done"),
        (2, "start"),
    ]
    assert events[-2]["seconds"] > 0
    assert all(e["arm"] == "ADD0-VALUE" for e in events[-3:])
    assert not list(tmp_path.glob("*.json"))


def test_preflight_load_failure(tmp_path, monkeypatch):
    import json

    pytest.importorskip("transformers")
    from slrn.adapter import stage1

    # Exercise the actual worker entry point without initializing CUDA.
    def fail(_):
        raise RuntimeError("load failed")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1, 1))
    monkeypatch.setattr(stage1, "verify", lambda *args: None)
    monkeypatch.setattr(stage1, "load_model", fail)
    monkeypatch.setattr(torch, "manual_seed", lambda _: None)
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda _: None)
    with pytest.raises(RuntimeError, match="load failed"):
        stage1.probe_worker(None, tmp_path, {}, {})
    events = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert [(e["phase"], e["event"]) for e in events] == [
        ("worker", "entered"),
        ("cuda_init", "start"),
        ("cuda_init", "done"),
        ("verify_weights", "start"),
        ("verify_weights", "done"),
        ("load_model", "start"),
    ]
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize("replace_on_move", [False, True])
def test_safetensors_staging_preserves_bits_and_tied_parameters(
    model, tmp_path, monkeypatch, replace_on_move
):
    import json

    from slrn.adapter.stage1 import Progress, load_model, stage_backbone

    snapshot = tmp_path / "snapshot"
    model.bfloat16().save_pretrained(snapshot, safe_serialization=True)
    loaded = load_model(snapshot).eval().requires_grad_(False)
    assert loaded.model.embed_tokens.weight is loaded.lm_head.weight
    tensors = [*loaded.parameters(), *loaded.buffers()]
    # Hold the original mappings so allocator address reuse cannot mask a no-op.
    before = [t.detach() for t in tensors]
    ids = torch.tensor([[2, 3, 5, 7]])
    expected = loaded(ids, use_cache=False).logits
    calls = []

    def inspect_move(device):
        calls.append(device)
        current = [*loaded.parameters(), *loaded.buffers()]
        for new, old, obj in zip(current, before, tensors, strict=True):
            assert new is obj and not new.requires_grad
            assert new.data_ptr() != old.data_ptr()
            assert new.shape == old.shape and new.dtype == old.dtype
            assert torch.equal(new.view(torch.uint8), old.view(torch.uint8))
        if replace_on_move:
            loaded.lm_head.weight = torch.nn.Parameter(
                loaded.lm_head.weight.clone(), requires_grad=False
            )
        return loaded

    monkeypatch.setattr(loaded, "to", inspect_move)
    staged, receipt = stage_backbone(loaded, Progress(tmp_path))
    assert calls == ["cuda"]
    assert staged.model.embed_tokens.weight is staged.lm_head.weight
    assert receipt["tensors"] == len(tensors)
    assert receipt["bytes"] == sum(t.nbytes for t in before)
    assert torch.equal(expected, staged(ids, use_cache=False).logits)
    events = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert [(e["phase"], e["event"]) for e in events] == [
        ("materialize_cpu", "start"),
        ("materialize_cpu", "done"),
        ("to_cuda", "start"),
        ("to_cuda", "done"),
    ]
    assert events[1]["seconds"] == receipt["materialize_cpu_s"]
    assert events[2]["bytes"] == receipt["bytes"]
    assert events[3]["seconds"] == receipt["to_cuda_s"]


def test_staging_rejects_trainable_and_untied_weights(model, tmp_path, monkeypatch):
    from slrn.adapter.stage1 import Progress, stage_backbone

    monkeypatch.setattr(model, "to", lambda device: pytest.fail("unexpected transfer"))
    model.model.embed_tokens.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen CPU tensors"):
        stage_backbone(model, Progress(tmp_path))
    model.requires_grad_(False)
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.clone(), requires_grad=False)
    with pytest.raises(ValueError, match="tied embedding"):
        stage_backbone(model, Progress(tmp_path))
