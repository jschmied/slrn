"""Hand-built CPU histories and in-memory receipts only. No fit or forward."""

import json
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest
import torch

from data import at_h2t_frozen as frozen
from data.manifests import Case, fingerprint
from data.synthetic import LOADS, TIME, _events
from slrn import at_h2t_matrix as matrix
from slrn.at_h2t import H2TModel
from slrn.train import digest

_ROOT = Path("fixture")
_MODELS = {
    "D0-L": ("D0-L", "P1"),
    "D1-L-P1": ("D1-L", "P1"),
    "D1-L-P2": ("D1-L", "P2"),
    "M0": ("M0", "P1"),
}
_HEAD = "b01c72ab5bf480dea0acd89af74969435360d86f"
_OFFSETS = (128, 160, 192, 224)


def _check():
    pass


def _stop():
    raise TimeoutError


def _json(obj):
    return json.dumps(obj, allow_nan=False).encode()


@pytest.fixture
def files(monkeypatch):
    # No disk fallback, even if a test accidentally asks for another file.
    files = {}
    monkeypatch.setattr(Path, "read_bytes", lambda path: files[str(path.relative_to(_ROOT))])
    return files


def _pin(files, monkeypatch, report):
    files["report.json"] = _json(report)
    monkeypatch.setattr(frozen, "REPORT_SHA256", sha256(files["report.json"]).hexdigest())
    return json.loads(files["report.json"])


@pytest.fixture
def receipts(files, monkeypatch):
    def build(seen=None, name="D1-L-P2", state=None, **changes):
        config = {"namespace": "at-h2t-v1", "seed": 13, "models": _MODELS}
        attempt = {"costs": {name: {} for name in _MODELS}}
        files["attempt.json"] = _json(attempt)
        registry = {
            "namespace": "at-h2t-v1",
            "manifests": {"seen": seen},
            "digests": {"train": "b" * 64, "seen": seen["sha256"] if seen else None},
        }
        files["streams.json"] = _json(registry)
        report = {
            "commit": _HEAD,
            "attempt": attempt,
            "config": config,
            "config_sha256": digest(config),
            "manifest_sha256": sha256(files["streams.json"]).hexdigest(),
            "passed": True,
            "stop": "complete",
            "validation_passed": True,
            "controls": {"passed": True},
            "summary_sha256": "c" * 64,
            "lock_sha256": "d" * 64,
            "cumulative_positions": matrix.PRIOR + len(_MODELS) * matrix.POSITIONS,
            "models": {},
        }
        for model, (family, perm) in _MODELS.items():
            ident = {"namespace": "at-h2t-v1", "seed": 13, "family": family, "permutation": perm}
            binding = dict(
                ident,
                commit=_HEAD,
                config_sha256=report["config_sha256"],
                manifest_sha256=report["manifest_sha256"],
                attempt_sha256=digest(attempt),
                train_sha256="b" * 64,
            )
            final = {"updates": 977, "cursor": 7816, "positions": 4001792, "binding": binding}
            training = dict(ident, **final, train_sha256="b" * 64)
            if model == name:
                saved = dict(
                    final,
                    identity=("A-T", f"at-h2t-v1/{family}", perm),
                    model={} if state is None else state,
                    optimizer="unused",
                    scheduler="unused",
                )
                saved.update(changes)
                buf = BytesIO()
                torch.save(saved, buf)
                files[f"{model}/checkpoint.pt"] = buf.getvalue()
                training["checkpoint_sha256"] = sha256(buf.getvalue()).hexdigest()
            files[f"{model}/training.json"] = _json(training)
            report["models"][model] = {
                "training": training,
                "training_sha256": sha256(_json(training)).hexdigest(),
                "validation_sha256": "e" * 64,
                "screen": {"histories": 22000},
            }
        return _pin(files, monkeypatch, report)

    return build


def test_pins_and_scope():
    assert (
        frozen.REPORT_SHA256 == "7fc6faaf113e2987052fd216a99fa5d2f71d2fc130688080820781a16aba414e"
    )
    assert frozen.MODELS == tuple(_MODELS)
    with pytest.raises(ValueError, match="unsupported"):
        frozen.load_model(_ROOT, {}, "D1-L", _check)
    with pytest.raises(TimeoutError):
        frozen.verify_root(_ROOT, _stop)


def test_matrix_gate_and_commit(receipts, files, monkeypatch):
    report = receipts()
    assert frozen.verify_root(_ROOT, _check) == report
    files["attempt.json"] = b"{}"
    with pytest.raises(ValueError, match="attempt"):
        frozen.verify_root(_ROOT, _check)
    report = receipts()
    _pin(files, monkeypatch, dict(report, commit="0" * 40))
    with pytest.raises(ValueError, match="commit"):
        frozen.verify_root(_ROOT, _check)


@pytest.mark.parametrize(
    "path", ["report.json", "streams.json", "D1-L-P2/training.json", "D1-L-P2/checkpoint.pt"]
)
def test_raw_hashes_before_deserialization(path, receipts, files, monkeypatch):
    report = receipts()
    files[path] += b" "
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unverified load"))
    with pytest.raises(ValueError, match="SHA-256"):
        frozen.load_model(_ROOT, report, "D1-L-P2", _check)


def test_substituted_report_and_rebound_training(receipts, files, monkeypatch):
    report = receipts()
    record = report["models"]["D1-L-P2"]
    record["training"]["binding"]["train_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="report"):
        frozen.load_model(_ROOT, report, "D1-L-P2", _check)
    files["D1-L-P2/training.json"] = _json(record["training"])
    record["training_sha256"] = sha256(files["D1-L-P2/training.json"]).hexdigest()
    _pin(files, monkeypatch, report)
    with pytest.raises(ValueError, match="training"):
        frozen.load_model(_ROOT, report, "D1-L-P2", _check)


@pytest.mark.parametrize("name", _MODELS)
def test_cpu_eval_weights_only(name, receipts, monkeypatch):
    original = H2TModel(*_MODELS[name])
    report = receipts(name=name, state=original.state_dict())
    load = torch.load

    def checked_load(source, *, map_location, weights_only):
        assert map_location == "cpu" and weights_only is True
        return load(source, map_location=map_location, weights_only=weights_only)

    monkeypatch.setattr(torch, "load", checked_load)
    model = frozen.load_model(_ROOT, report, name, _check)
    assert isinstance(model, H2TModel) and not model.training
    assert (model.family, model.permutation) == _MODELS[name]
    for loaded, reference in zip(model.parameters(), original.parameters(), strict=True):
        assert loaded.device.type == "cpu" and torch.equal(loaded, reference)


@pytest.mark.parametrize(
    "change",
    [
        {"identity": ("A-T", "at-h2t-v1/D1-L", "P1")},
        {"binding": {}},
        {"updates": 976},
        {"cursor": 7815},
        {"positions": 4001791},
    ],
)
def test_checkpoint_binding(receipts, change):
    with pytest.raises(ValueError, match="checkpoint"):
        frozen.load_model(_ROOT, receipts(**change), "D1-L-P2", _check)


def test_strict_finite_state(receipts):
    state = H2TModel("M0").state_dict()
    state["key.weight"][0, 0] = torch.inf
    with pytest.raises(FloatingPointError):
        frozen.load_model(_ROOT, receipts(name="M0", state=state), "M0", _check)
    del state["key.weight"]
    with pytest.raises(RuntimeError, match="Missing key"):
        frozen.load_model(_ROOT, receipts(name="M0", state=state), "M0", _check)


def _sample(n, lag, payload=255):
    others = [d for d in _OFFSETS if d != lag][: min(n, 3) - 1]
    random = tuple(range(1, n - len(others)))
    writes = {400 - d: (TIME, i) for i, d in enumerate(others + list(random))}
    writes[400 - lag] = (TIME, payload)
    return _events(512, writes, {400: 400 - lag}, "seen", [lag, *others], random)


@pytest.fixture
def sweep(monkeypatch, request):
    cases = []
    cells = {}
    for n in LOADS:
        samples = [_sample(n, d, 0) for d in _OFFSETS]
        rows = [
            Case(f"{n}-{i}", samples[i % 4], source="seen", phase="screen")
            for i in range(getattr(request, "param", 132) if n <= 4 else 4)
        ]
        cases.extend(rows)
        cells[f"seen/{n}"] = {
            "sha256": sha256(b"".join(map(fingerprint, rows))).hexdigest(),
            "histories": len(rows),
            "offsets": {str(d): len(rows) // 4 for d in _OFFSETS},
        }
    seen = {
        "histories": len(cases),
        "cells": cells,
        "sha256": sha256(b"".join(map(fingerprint, cases))).hexdigest(),
    }

    def stream(name):
        assert name == "seen"
        yield from cases

    monkeypatch.setattr(frozen.at_h2t, "iter_cases", stream)
    return cases, seen


def test_first_32_in_order_and_verify_tail(sweep, receipts):
    cases, seen = sweep
    report = receipts(seen)
    selected = frozen.select_cases(_ROOT, report, _check)
    assert [c.case_id for c in selected] == [f"{n}-{i}" for n in (1, 2, 4) for i in range(128)]
    counts = Counter((c.sample.n_writes, c.sample.queries[0].lag) for c in selected)
    assert counts == {(n, d): 32 for n in (1, 2, 4) for d in _OFFSETS}
    cases[-2:] = reversed(cases[-2:])
    with pytest.raises(ValueError, match="ordered"):
        frozen.select_cases(_ROOT, report, _check)


def test_seen_cell(sweep, receipts):
    _, seen = sweep
    seen["cells"]["seen/2"]["offsets"]["224"] -= 1
    report = receipts(seen)
    with pytest.raises(ValueError, match="cell"):
        frozen.select_cases(_ROOT, report, _check)


@pytest.mark.parametrize("sweep", [124], indirect=True)
def test_underfilled_cells_with_matching_digest(sweep, receipts):
    _, seen = sweep
    with pytest.raises(ValueError, match="cell"):
        frozen.select_cases(_ROOT, receipts(seen), _check)


def test_deadline_during_replay(sweep, receipts):
    _, seen = sweep
    remaining = 20

    def deadline():
        nonlocal remaining
        remaining -= 1
        if not remaining:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        frozen.select_cases(_ROOT, receipts(seen), deadline)


@pytest.mark.parametrize(
    "n,lag,payload,partner,collision",
    [
        (1, 128, 255, None, False),
        (2, 128, 5, 160, False),
        (4, 224, 0, 128, True),
        (4, 128, 1, 160, False),
    ],
)
def test_edit(n, lag, payload, partner, collision):
    sample = _sample(n, lag, payload)
    before = fingerprint(Case("x", sample))
    value, other, same = frozen.edit(sample)
    assert other == partner and same is collision
    expected = sample.value.clone()
    expected[400 - lag] = 0
    if partner is not None:
        expected[400 - partner] = payload
    assert torch.equal(value, expected) and value.data_ptr() != sample.value.data_ptr()
    assert fingerprint(Case("x", sample)) == before


def test_reject_out_of_scope_edits():
    for sample in (_sample(8, 128), replace(_sample(2, 128), split="near")):
        with pytest.raises(ValueError, match="diagnostic"):
            frozen.edit(sample)
