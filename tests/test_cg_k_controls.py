"""Hand-built CPU histories only. No training or production streams."""

import json
from collections import Counter
from hashlib import sha256
from itertools import product

import pytest
import torch

from data.manifests import AK_CELLS, Case, fingerprint
from data.synthetic import LOADS, _events
from eval import cg_k_controls as cg
from eval import frozen
from slrn.attention import KV
from slrn.cg_k import CGModel
from slrn.model import Cache


def _cases(name):
    validation = name == "validation"
    loads, splits = (LOADS, ("near", "far")) if validation else AK_CELLS[name]
    for n, split in product(loads, splits):
        lag = {"near": 8, "boundary1": 32, "boundary2": 64, "far": 128}[split]
        writes = {i: (i, 7) for i in range(n)}
        questions = {i + lag: i for i in range(max(n - 8, 0), n)}
        yield Case(
            f"{name}/{split}/{n}",
            _events(512, writes, questions, split),
            source="A-K" if validation else name,
            phase="validation" if validation else "screening",
        )


class _Fixture(torch.nn.Module):
    """T0 predicts the fixture byte. T1 copies a byte eight positions back."""

    task = "A-K"
    permutation = "P1"

    def __init__(self, name, fault=None):
        super().__init__()
        self.name = name
        self.variant = f"cg-k-v1/{name}"
        self.fault = fault
        self.bias = torch.nn.Parameter(torch.zeros(256))
        self.examples = 0

    def forward(self, kind, key, value, lag, *, valid=None, cache=None, memory_off=False):
        assert not self.training and torch.is_inference_mode_enabled()
        assert self.variant == f"cg-k-v1/{self.name}"
        assert not memory_off and not lag.any()
        logits = self.bias.expand(*kind.shape, -1).clone()
        if valid is not None:
            assert cache is not None and not valid.any()
            if self.fault == "padding":
                logits.fill_(1)
            return logits, cache
        assert cache is None and kind.shape[1] == 512
        self.examples += len(kind)
        if self.fault != "miss":
            if self.name == "T0":
                logits[..., 7] = 5
            else:
                logits[:, 8:].scatter_(-1, value[:, :-8, None], 5)
        if self.fault == "leak":
            logits[..., 255] = value.cumsum(1) / 1024
        if self.fault == "nan":
            logits[0, 0, 0] = torch.nan
        width = 512 if self.name == "T0" else 32
        positions = torch.arange(512 - width, 512).expand(len(kind), -1)
        kv = torch.zeros(1).expand(len(kind), 2, width, 64)
        return logits, [Cache(KV(kv, kv, positions), None, False) for _ in range(2)]


def _models(**faults):
    return {name: _Fixture(name, faults.get(name)) for name in ("T0", "T1")}


@pytest.mark.parametrize("name", ["T0", "T1"])
@torch.inference_mode()
def test_native_attention_fixture(name):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(51)
        model = CGModel(name).eval()
        sample = next(_cases("A1")).sample
        inputs = {k: v[None] for k, v in sample.public().items()}
        arm = cg._Attention(model, lambda: None)
        logits, _ = arm(**inputs, memory_off=False)
        assert torch.equal(logits, model(**inputs)[0])
        assert arm.cost["padding_ok"]
        assert (
            arm.cost["kv_and_position_bytes_per_block"] == [528384 if name == "T0" else 33024] * 2
        )
        assert model.variant == f"cg-k-v1/{name}"


@pytest.mark.parametrize("failure", ["T0", "T1"])
def test_failed_validation_never_opens_screen(tmp_path, failure):
    def validation_only(name):
        assert name == "validation"
        return _cases(name)

    models = _models(**{failure: "miss"})
    result = cg._run(models, tmp_path, lambda: None, validation_only, 1)
    assert result["passed"] is False and "controls" not in result
    assert result["validation"][failure]["passed"] is False
    assert result["validation"]["T0"]["split"] == "far"
    assert result["validation"]["T1"]["split"] == "near"
    directory = tmp_path / "controls"
    assert json.loads((directory / "decision.json").read_bytes()) == result
    assert not list(directory.glob("*/paired.jsonl"))
    with pytest.raises(FileExistsError):
        cg._run(models, tmp_path, lambda: None, validation_only, 1)


@pytest.mark.parametrize("leak", [False, True])
def test_full_grid_and_verified_replays(tmp_path, leak):
    directory = tmp_path / "controls"
    streams = []

    def fixture(name):
        if name != "validation":
            assert json.loads((directory / "validation.json").read_bytes())["passed"]
        streams.append(name)
        return _cases(name)

    models = _models(T1="leak" if leak else None)
    models["T1"].eval()
    result = cg._run(models, tmp_path, lambda: None, fixture, 1)
    assert models["T0"].training and not models["T1"].training
    assert streams == ["validation"] * 2 + list(frozen.GROUPS["A-K"]) * 2
    assert [m.examples for m in models.values()] == [46, 49]
    assert result["passed"] is False  # A single fixture cannot clear the 1000-query rule.
    controls = result["controls"]
    assert controls["T0_near"] == controls["T0_far"] == controls["T1_near"] == 1
    assert controls["leakage_failures"] == (["T1"] if leak else [])
    assert "fewer than 1000 paired queries per screening bin" in controls["issues"]
    assert len(controls["T1_far"]) == 10
    assert {row["name"] for row in controls["T1_far"]} == {"A1", "A2-H2-K"}
    assert all(row["upper95"] > controls["chance_limit"] for row in controls["T1_far"])
    lock = (directory / "validation.json").read_bytes()
    assert sha256(lock).hexdigest() == result["validation_sha256"]
    assert json.loads((directory / "decision.json").read_bytes()) == result
    for name in models:
        path = directory / name
        report = (path / "report.json").read_bytes()
        assert sha256(report).hexdigest() == result["report_sha256"][name]
        report = json.loads(report)
        ev = report["evaluation"]
        assert len(ev["cells"]) == 46 and not ev["memory_off"]
        assert ev["leakage_ok"] == (name == "T0" or not leak)
        assert ev["replay_sequences"] == (3 if name == "T1" else 0)
        paired = (path / ev["paired_file"]).read_bytes()
        assert sha256(paired).hexdigest() == report["paired_sha256"]
        validation = (path / "validation.jsonl").read_bytes()
        assert paired.startswith(validation)
        assert sha256(validation).hexdigest() == json.loads(lock)["reports"][name]["paired_sha256"]
        for stream, manifest in ev["manifests"].items():
            assert manifest == result["manifests"][stream]
            assert manifest["recipe"]["seed"] == 52
            ids = b"".join(case.case_id.encode() for case in _cases(stream))
            assert sha256(ids).hexdigest() == result["ordered_ids_sha256"][stream]
            expected = sha256(b"".join(map(fingerprint, _cases(stream)))).hexdigest()
            assert manifest["sha256"] == expected
        rows = [json.loads(line) for line in paired.splitlines()]
        edits = [row for row in rows if "leakage_max_abs" in row]
        assert len(edits) == ev["replay_sequences"]
        for row in edits:
            assert row["intervened_write_position"] == row["query_metadata"][-1]["write_position"]
            assert row["leakage_max_abs"] == (1 / 1024 if leak else 0)


@pytest.mark.parametrize("fault", ["padding", "nan"])
def test_numerical_failure_restores_mode(tmp_path, fault):
    models = _models(T0=fault)
    with pytest.raises((FloatingPointError, ValueError), match="nonfinite|padded"):
        cg._run(models, tmp_path, lambda: None, _cases, 1)
    assert models["T0"].training
    assert not (tmp_path / "controls/validation.json").exists()


def test_deadline_before_edit(tmp_path):
    models = _models()

    def check():
        if models["T1"].examples == 16 + 8 + 5:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        cg._run(models, tmp_path, check, _cases, 1)
    assert models["T1"].training
    assert not (tmp_path / "controls/decision.json").exists()


def test_changed_validation_fingerprint_stops_before_screen(tmp_path):
    calls = []

    def changed(name):
        calls.append(name)
        assert name == "validation"
        for case in _cases(name):
            if len(calls) == 2:
                case.sample.key[0] += 1
            yield case

    with pytest.raises(ValueError, match="manifest mismatch"):
        cg._run(_models(), tmp_path, lambda: None, changed, 1)


def test_paired_checksum_rechecked_before_decision(tmp_path):
    def changed(name):
        if name == "A1" and (tmp_path / "controls/T0/report.json").exists():
            path = tmp_path / "controls/T0/paired.jsonl"
            path.write_bytes(b" " + path.read_bytes())  # Same rows, different checksum.
        return _cases(name)

    with pytest.raises(ValueError, match="paired file checksum mismatch"):
        cg._run(_models(), tmp_path, lambda: None, changed, 1)
    assert not (tmp_path / "controls/decision.json").exists()


def test_full_size_histogram_controls():
    near = ("A-Near", "near", 16)
    far = ("A1", "far", 16)
    cells = [(s, "far", n) for s in ("A1", "A2-H2-K") for n in AK_CELLS[s][0]]
    means = {"T0": {near: 0.90, far: 0.90}, "T1": {near: 0.90, **dict.fromkeys(cells, 0.0)}}
    hist = {key: {0: Counter({0: 1000})} for key in cells}
    assert cg._judge(means, hist, [], 1000)["issues"] == []
    assert cg._judge(means, hist, ["T1"], 1000)["issues"] == ["leakage check failed or missing"]
    means["T0"][far] = 0.899
    assert cg._judge(means, hist, [], 1000)["issues"] == ["T0_far"]
    # A low point estimate can still fail the history-level bootstrap bound.
    means["T0"][far] = 0.90
    means["T1"][far] = 0.01
    hist[far] = {0: Counter({0: 990, 8: 10})}
    assert cg._judge(means, hist, [], 1000)["issues"] == [
        "T1 far upper95 above chance + 1 pp in A1 N=16"
    ]


def test_rejects_mislabelled_stream(tmp_path):
    def wrong(name):
        return _cases("A1")

    with pytest.raises(ValueError, match="wrong stream"):
        cg._run(_models(), tmp_path, lambda: None, wrong, 1)


def test_public_entry_rejects_wrong_arm_before_streams(tmp_path):
    models = _models()
    models["T1"].variant = "T1"
    with pytest.raises(ValueError, match="wrong CG-K control"):
        cg.controls(models, tmp_path, lambda: None)
    assert not list(tmp_path.iterdir())


def test_changed_validation_lock_cannot_produce_a_decision(tmp_path):
    def changed(name):
        if name == "A1":
            (tmp_path / "controls/validation.json").write_bytes(b"{}")
        return _cases(name)

    with pytest.raises(ValueError, match="changed control receipt validation.json"):
        cg._run(_models(), tmp_path, lambda: None, changed, 1)
    assert not (tmp_path / "controls/decision.json").exists()
