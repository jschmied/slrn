"""One-update, fixed-clock CPU fixtures with hand-built A-K cases only."""

import sys
from dataclasses import replace
from hashlib import sha256
from itertools import count
from types import SimpleNamespace

import pytest
import torch
from test_sweep_train import SmallSpec, Tiny, _stream, check

from data import manifests
from data.synthetic import _events
from slrn import budget, functional_train, sweep_model, sweep_run
from slrn import wide_train as train
from slrn.checkpoint import ResumeState
from slrn.training import checkpoint_paths


def _specs(seed):
    ref = SmallSpec(f"M0-wide{seed}", "matrix", seed=seed, key_dim=32)
    delta = replace(
        ref,
        name=f"Delta-b10-wide{seed}",
        family="delta",
        beta=0.1,
        calibrated=True,
        reference=ref.name,
    )
    return ref, delta


def _cases(seed):
    stream = manifests._id(seed, "train", "A-K")
    cases = []
    for i in range(8):
        n = 2 ** ((seed + i % 2) % 3)
        sample = _events(
            512, {j: (j, j % 3) for j in range(n)}, {20 + j: j for j in range(n)}, "near"
        )
        cases.append(manifests.Case(manifests._id(stream, i, n, "near"), sample))
    return cases


@pytest.fixture
def streams(monkeypatch):
    cases = {s: _cases(s) for s in (125, 126, 127)}
    calls = []

    def batches(state, stop):
        assert state == ResumeState("A-K", state.seed) and stop == 1
        calls.append(state.seed)
        yield tuple(cases[state.seed])

    def prepare(seed, device):
        assert device == "cpu"
        torch.default_generator.manual_seed(seed)

    specs = tuple(s for seed in (25, 26, 27) for s in _specs(seed))
    monkeypatch.setitem(sys.modules, "slrn.wide_run", SimpleNamespace(SPECS=specs))
    monkeypatch.setattr(ResumeState, "batches", batches)
    monkeypatch.setattr(budget, "SCREENING_UPDATES", 1)
    monkeypatch.setattr(functional_train, "_STATE", ResumeState("A-K", 999, 1))
    monkeypatch.setattr(train, "_DEVICE", "cpu")
    monkeypatch.setattr(sweep_model, "make", Tiny)
    monkeypatch.setattr(train.core, "prepare", prepare)
    monkeypatch.setattr(train.core, "perf_counter", count().__next__)
    with torch.random.fork_rng(devices=[]):
        yield cases, calls


def _binding(spec, prepared):
    calibration = None
    if spec.calibrated:
        calibration = {
            "arm": spec.name,
            "family": spec.family,
            "init_seed": 11,
            "gains": [100.0, 120.0],
            "fp32_bits": ["42c80000", "42f00000"],
        }
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(spec.seed)
        model = Tiny(spec, calibration=calibration, check=check)
    arm = {
        "calibration": calibration,
        "backbone_sha256": train.sweep._backbone(model),
        "initial_state_sha256": train.core._state_hash(model),
    }
    report = {
        "commit": "a" * 40,
        "attempt": {"config_sha256": "b" * 64, "prior_sha256": "c" * 64},
        "cpu_sha256": "d" * 64,
        "previous_screen_sha256": "e" * 64,
    }
    return sweep_run.binding(report, spec, arm, train.metadata(prepared))


@pytest.mark.parametrize("seed,queries", [(25, 20), (26, 12), (27, 24)])
def test_shared_stream_and_frozen_restore(tmp_path, streams, seed, queries):
    cases, calls = streams
    data_seed = seed + 100
    prepared = train.batches(data_seed, check)
    stream = train.metadata(prepared)
    assert stream == dict(_stream(cases[data_seed]), data_seed=data_seed, train_queries=queries)
    for spec in _specs(seed):
        folder = tmp_path / spec.name
        folder.mkdir()
        binding = _binding(spec, prepared)
        record = train.fit(folder, binding, check, spec=spec, prepared=prepared)
        rng = torch.get_rng_state()
        model, verified = train.restore(folder, binding, check, spec=spec)
        assert torch.equal(rng, torch.get_rng_state())
        assert not model.training and not model.scores.requires_grad
        assert model.scores.device.type == "cpu"
        assert verified == record and record["binding"] == binding
        assert (record["seed"], record["data_seed"]) == (seed, data_seed)
        assert record["train_queries"] == record["steps"][0]["queries"] == queries
        assert record["state_bytes_per_block"] == [2048, 2048]
        assert record["state_sha256"] == train.core._state_hash(model)
        assert record["ordered_train_ids_sha256"] == stream["ordered_ids_sha256"]["train"]
        assert record["training_hashes"] == stream["train_sha256"]
        with pytest.raises(ValueError, match="fresh"):
            train.fit(folder, binding, check, spec=spec, prepared=prepared)
    assert calls == [data_seed]


@pytest.mark.parametrize("change", ["ids", "queries", "intervention", "short"])
def test_bad_stream(streams, change):
    cases = streams[0][125]
    case = cases[0]
    if change == "ids":
        cases[0] = replace(case, case_id="wrong")
    elif change == "queries":
        cases[0] = replace(case, sample=replace(case.sample, queries=()))
    elif change == "intervention":
        cases[0] = replace(case, intervention=case.sample)
    else:
        cases.pop()
    with pytest.raises(ValueError, match="IDs|intervention|incomplete"):
        train.batches(125, check)


def test_wrong_stream_rejected_before_reservation(tmp_path, streams):
    for seed in (22, 125.0, 128):
        with pytest.raises(ValueError, match="seed"):
            train.batches(seed, check)
    assert not streams[1]
    spec, _ = _specs(25)
    prepared = train.batches(125, check)
    other = train.batches(126, check)
    binding = _binding(spec, prepared)
    for fields in (
        {"data_seed": 126},
        {"data_seed": 22},
        {"train_queries": float(prepared.queries)},
        {"train_queries": prepared.queries + 1},
        {"ordered_ids_sha256": {"train": "0" * 64}},
        {"train_sha256": {"1": "0" * 64}},
        {"initial_state_sha256": "0" * 64},
    ):
        with pytest.raises(ValueError):
            train.fit(tmp_path, binding | fields, check, spec=spec, prepared=prepared)
    with pytest.raises(ValueError, match="prepared"):
        train.fit(tmp_path, binding, check, spec=spec, prepared=other)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("change", ["seed", "queries", "width", "moment", "gain"])
def test_restore_rejects_resealed_changes(tmp_path, streams, change):
    _, spec = _specs(27)
    prepared = train.batches(127, check)
    binding = _binding(spec, prepared)
    record = train.fit(tmp_path, binding, check, spec=spec, prepared=prepared)
    path, meta = checkpoint_paths(tmp_path, 1)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if change == "seed":
        saved["state"]["seed"] = 22
    elif change == "queries":
        record["train_queries"] += 1
        record["steps"][0]["queries"] += 1
        record["queries_per_s"] = record["train_queries"] / record["wall_seconds"]
    elif change == "width":
        record["state_bytes_per_block"] = [1024, 1024]
    elif change == "moment":
        saved["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1)
    else:
        saved["model"]["blocks.0.read_gain"].fill_(1)
    torch.save(saved, path)
    record["checkpoint_sha256"] = sha256(path.read_bytes()).hexdigest()
    meta.write_bytes(train.core._json(record))
    meta.with_suffix(".sha256").write_text(sha256(meta.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="identity|receipt|AdamW|gain"):
        train.restore(tmp_path, binding, check, spec=spec)


def test_changed_tensor_between_arms_rejected_before_reservation(tmp_path, streams):
    ref, delta = _specs(25)
    prepared = train.batches(125, check)
    first, second = tmp_path / ref.name, tmp_path / delta.name
    first.mkdir()
    second.mkdir()
    train.fit(first, _binding(ref, prepared), check, spec=ref, prepared=prepared)
    binding = _binding(delta, prepared)
    prepared.rows[0][0]["key"][0, 0] += 1
    with pytest.raises(ValueError, match="prepared"):
        train.fit(second, binding, check, spec=delta, prepared=prepared)
    assert not list(second.iterdir())


def test_interrupted_arm_cannot_restart_or_restore(tmp_path, streams):
    spec, _ = _specs(26)
    prepared = train.batches(126, check)
    binding = _binding(spec, prepared)
    _, meta = checkpoint_paths(tmp_path, 1)

    def interrupt():
        if meta.with_suffix(".started").exists():
            raise TimeoutError

    with pytest.raises(TimeoutError):
        train.fit(tmp_path, binding, interrupt, spec=spec, prepared=prepared)
    with pytest.raises(ValueError, match="checkpoint"):
        train.restore(tmp_path, binding, check, spec=spec)
    with pytest.raises(ValueError, match="fresh"):
        train.fit(tmp_path, binding, check, spec=spec, prepared=prepared)


def test_pilot_seed_and_legacy_prefix_remain_pinned(tmp_path, streams):
    ref, delta = _specs(25)
    prepared = train.batches(125, check)
    binding = _binding(delta, prepared)
    binding["calibration"]["init_seed"] = delta.seed
    with pytest.raises(ValueError, match="seed-11"):
        train.fit(tmp_path, binding, check, spec=delta, prepared=prepared)
    with pytest.raises(ValueError, match="seed-22"):
        train.sweep._validate(tmp_path, _binding(ref, prepared), ref)
    assert not list(tmp_path.iterdir())
