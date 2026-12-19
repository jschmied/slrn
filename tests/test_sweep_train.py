"""Fixed-clock CPU fixtures. Two miniature updates straddle a shuffled group boundary."""

import json
import random
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import count

import numpy as np
import pytest
import torch
from test_c2_train import _outputs, check
from test_c2_train import binding as c2_binding  # noqa: F401

from data import manifests
from data.synthetic import LOADS, _events
from slrn import sweep_train as train
from slrn.checkpoint import ResumeState
from slrn.sweep_config import NAMESPACE, Spec
from slrn.train import digest
from slrn.training import checkpoint_paths


@pytest.fixture
def calibration():
    return {"gains": [100.0, 120.0], "fp32_bits": ["42c80000", "42f00000"]}


@dataclass(frozen=True)
class SmallSpec(Spec):
    updates: int = 1

    def __post_init__(self):
        assert self.updates in (1, 2)


class Tiny(torch.nn.Module):
    def __init__(self, spec, *, calibration, check):
        super().__init__()
        check()
        assert torch.initial_seed() == spec.seed
        self.name, self.variant = spec.name, f"{NAMESPACE}/{spec.name}"
        self.task, self.permutation = "A-K", "P1"
        self.shape = spec.key_dim, spec.value_dim
        self.scores = torch.nn.Parameter(torch.rand(3))
        self.blocks = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
        if calibration:
            self.read_gain_record_sha256 = digest(calibration)
            for block, g in zip(self.blocks, calibration["gains"], strict=True):
                block.register_buffer("read_gain", torch.tensor(g))

    def forward(self, kind, key, value, lag, *, key_traces, check):
        assert key_traces == []
        logits, cache = _outputs(self.scores * torch.rand(()), kind, lag)
        for block in cache:
            block.state = torch.zeros(len(kind), *self.shape)
        return logits, cache


def _stream(cases):
    return {
        "train_sha256": {
            str(len(cases) // 8): sha256(b"".join(map(manifests.fingerprint, cases))).hexdigest()
        },
        "ordered_ids_sha256": {
            "train": sha256(b"".join(c.case_id.encode() for c in cases)).hexdigest()
        },
    }


@pytest.fixture
def stream(monkeypatch):
    cases = []
    stream_id = manifests._id(22, "train", "A-K")
    for n in LOADS:
        for split in ("near", "far"):
            sample = _events(
                512,
                {i: (i, i % 3) for i in range(n)},
                {200 + i: i for i in range(min(n, 8))},
                split,
            )
            cases.append(manifests.Case(manifests._id(stream_id, len(cases), n, split), sample))

    calls = []

    def batches(state, stop):
        assert state == ResumeState("A-K", 22)
        calls.append(stop)
        for i in range(stop):
            yield tuple(cases[i * 8 : i * 8 + 8])

    def prepare(seed, device):
        assert device == "cpu"
        torch.default_generator.manual_seed(seed)

    audit = _stream(cases[:8])
    monkeypatch.setattr(ResumeState, "batches", batches)
    monkeypatch.setattr(train.prefix, "_STATE", ResumeState("A-K", 22, 1))
    monkeypatch.setattr(train.prefix, "_TRAIN", audit["train_sha256"]["1"])
    monkeypatch.setattr(train.prefix, "_IDS", audit["ordered_ids_sha256"]["train"])
    monkeypatch.setattr(train.prefix, "_QUERIES", 30)
    monkeypatch.setattr(train, "_DEVICE", "cpu")
    monkeypatch.setattr(train.sweep_model, "make", Tiny)
    monkeypatch.setattr(train.core, "prepare", prepare)
    monkeypatch.setattr(train.core, "perf_counter", count().__next__)
    before = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            yield cases, audit, calls
    finally:
        random.setstate(before[0])
        np.random.set_state(before[1])


def _binding(spec, prepared, calibration=None):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(spec.seed)
        model = train.sweep_model.make(spec, calibration=calibration, check=check)
    return {
        "namespace": NAMESPACE,
        "commit": "a" * 40,
        "config_sha256": "b" * 64,
        "audit_sha256": "c" * 64,
        "spec": asdict(spec),
        "calibration": calibration,
        "backbone_sha256": train._backbone(model),
        "initial_state_sha256": train.core._state_hash(model),
        **train.metadata(prepared),
    }


def test_full_budgets():
    assert train._milestones(1954) == (977, 1954)
    assert train._queries(977) == 45923
    assert train._queries(1954) == 91838


def test_single_pass_and_exact_continuation(tmp_path, stream, monkeypatch):
    cases, audit, calls = stream
    short = SmallSpec("first", "delta", alpha=0.99)
    long = SmallSpec("twice", "matrix", updates=2, seed=23)
    prepared = train.batches((short, long), audit, check)
    assert calls == [2]
    assert train.metadata(prepared[1]) == audit
    assert train.metadata(prepared[2]) == _stream(cases)
    assert prepared[1][0][0] is prepared[2][0][0]
    binding = _binding(long, prepared[2])
    seen = []
    step = train.core._step

    def counted(*args):
        seen.append(args[3])
        return step(*args)

    monkeypatch.setattr(train.core, "_step", counted)
    folder = tmp_path / "long"
    folder.mkdir()
    record = train.fit(folder, binding, check, spec=long, prepared=prepared[2])
    assert seen == [1, 2] and calls == [2]
    rng = torch.get_rng_state()
    reads = []
    read = train.core._read_checkpoint

    def counted_read(root, identity, state, *args):
        reads.append(state.updates)
        return read(root, identity, state, *args)

    monkeypatch.setattr(train.core, "_read_checkpoint", counted_read)
    results = train.restore_all(folder, binding, check, spec=long)
    assert list(results) == reads == [1, 2]
    mid, first = results[1]
    final, last = results[2]
    assert train.restore(folder, binding, check, spec=long, updates=1)[1] == first
    assert train.restore(folder, binding, check, spec=long)[1] == last
    assert torch.equal(torch.get_rng_state(), rng)
    assert not mid.training and not final.scores.requires_grad and final.scores.device.type == "cpu"
    assert first["train_queries"] == 30 and last["train_queries"] == 94
    assert first["state_sha256"] == train.core._state_hash(mid) != last["state_sha256"]
    assert last == record and last["parent_checkpoint_sha256"] == first["checkpoint_sha256"]
    assert first["train_data_hash"] == train.prefix._TRAIN
    assert first["stream_sha256"] == last["train_data_hash"]
    assert first["binding"] == last["binding"] == binding
    assert first["steps"] == last["steps"][:1]
    direct = tmp_path / "direct"
    direct.mkdir()
    plan = replace(train._protocol(long, binding), milestones=(2,))
    _, baseline = train.core._fit(plan, long.name, direct, binding, 2, check, prepared[2])
    assert baseline["steps"] == last["steps"]
    assert baseline["state_sha256"] == train.core._state_hash(final)
    with pytest.raises(ValueError, match="fresh"):
        train.fit(folder, binding, check, spec=long, prepared=prepared[2])


@pytest.mark.parametrize("family", ["delta", "d0_l2", "d0_pair"])
def test_gain_binding(tmp_path, stream, family, calibration):
    spec = SmallSpec("scaled", family, calibrated=family == "delta")
    prepared = train.batches((spec,), stream[1], check)[1]
    binding = _binding(spec, prepared, calibration)
    for k in ("calibration", "backbone_sha256", "initial_state_sha256"):
        with pytest.raises(ValueError, match="calibration|initialization"):
            train.fit(
                tmp_path,
                binding | {k: None if k == "calibration" else "bad"},
                check,
                spec=spec,
                prepared=prepared,
            )
    assert not list(tmp_path.iterdir())
    record = train.fit(tmp_path, binding, check, spec=spec, prepared=prepared)
    model, _ = train.restore(tmp_path, binding, check, spec=spec)
    assert model.read_gain_record_sha256 == digest(calibration)
    assert record["steps"][0]["keys"] == []
    with pytest.raises(ValueError, match="binding"):
        train.restore(tmp_path, binding, check, spec=replace(spec, seed=23))


def test_long_only_checks_first_prefix(stream):
    cases, audit, calls = stream
    specs = (SmallSpec("wide", "matrix", updates=2),)
    with pytest.raises(ValueError, match="audit"):
        train.batches(specs, audit | {"train_sha256": {}}, check)
    assert not calls
    cases[0].sample.targets[200] = 2
    with pytest.raises(ValueError, match="prefix"):
        train.batches(specs, audit, check)


@pytest.mark.parametrize("change", ["step", "schedule", "parent", "prefix", "moment", "gain"])
def test_chain_rejects_resealed_changes(tmp_path, stream, change):
    spec = SmallSpec("long", "matrix", updates=2)
    prepared = train.batches((spec,), stream[1], check)[2]
    binding = _binding(spec, prepared)
    record = train.fit(tmp_path, binding, check, spec=spec, prepared=prepared)
    path, meta = checkpoint_paths(tmp_path, 2)
    saved = torch.load(path, weights_only=True)
    if change == "step":
        saved["optimizer"]["state"][0]["step"].fill_(1)
    elif change == "schedule":
        saved["scheduler"]["_step_count"] -= 1
    elif change == "moment":
        saved["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1)
    elif change == "parent":
        record["parent_checkpoint_sha256"] = "0" * 64
    elif change == "prefix":
        record["steps"][0]["loss"] += 1
    else:
        saved["read_gain_record_sha256"] = None
    torch.save(saved, path)
    record["checkpoint_sha256"] = sha256(path.read_bytes()).hexdigest()
    meta.write_bytes(train.core._json(record))
    meta.with_suffix(".sha256").write_text(sha256(meta.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="AdamW|receipt|identity"):
        train.restore(tmp_path, binding, check, spec=spec, updates=1)


def test_double_state_requires_full_receipt(tmp_path, stream):
    spec = SmallSpec("large", "matrix", key_dim=32, value_dim=16)
    prepared = train.batches((spec,), stream[1], check)[1]
    binding = _binding(spec, prepared)
    record = train.fit(tmp_path, binding, check, spec=spec, prepared=prepared)
    assert record["state_bytes_per_block"] == [2048, 2048]
    record["state_bytes_per_block"] = [1024, 1024]
    _, meta = checkpoint_paths(tmp_path, 1)
    meta.write_bytes(train.core._json(record))
    meta.with_suffix(".sha256").write_text(sha256(meta.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="receipt"):
        train.restore(tmp_path, binding, check, spec=spec)


def test_interrupted_long_fit_is_not_a_score_or_restart(tmp_path, stream):
    spec = SmallSpec("paused", "matrix", updates=2)
    prepared = train.batches((spec,), stream[1], check)[2]
    binding = _binding(spec, prepared)
    first, _ = checkpoint_paths(tmp_path, 1)
    final, meta = checkpoint_paths(tmp_path, 2)

    def interrupt():
        if meta.with_suffix(".started").exists():
            raise TimeoutError

    with pytest.raises(TimeoutError):
        train.fit(tmp_path, binding, interrupt, spec=spec, prepared=prepared)
    assert first.is_file() and not final.exists()
    with pytest.raises(ValueError, match="checkpoint"):
        train.restore(tmp_path, binding, check, spec=spec, updates=1)
    with pytest.raises(ValueError, match="fresh"):
        train.fit(tmp_path, binding, check, spec=spec, prepared=prepared)


def test_legacy_c2_receipt_defaults(tmp_path, c2_binding):  # noqa: F811
    record = train.shared.fit(tmp_path, c2_binding, check)
    _, meta = checkpoint_paths(tmp_path, 1)
    identity = json.loads(meta.with_suffix(".started").read_bytes())
    for key in ("start", "target", "reserved_positions"):
        del identity[key]
    train.shared._verify_record(record, identity)
    with pytest.raises(ValueError, match="receipt"):
        train.shared._verify_record(dict(record, state_bytes_per_block=[2048, 2048]), identity)
