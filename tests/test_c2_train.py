"""Synthetic CPU fixtures only. No calibration run, real stream or device clock."""

from hashlib import sha256
from itertools import count
from types import SimpleNamespace

import pytest
import torch

from data import manifests
from data.synthetic import QUERY, WRITE, _events
from slrn import c2_train as train
from slrn.cg_k import KeyTrace
from slrn.checkpoint import ResumeState
from slrn.model import ToyModel
from slrn.training import checkpoint_paths


def check():
    pass


@pytest.fixture
def calibration():
    return {"gains": [100.0, 120.0], "fp32_bits": ["42c80000", "42f00000"]}


def test_seed21_initialization(calibration):
    assert train.prefix._STATE == ResumeState("A-K", 22, 977)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        native = ToyModel("M0")
        backbone = train._backbone(native)
        torch.default_generator.manual_seed(21)
        binding = {"calibration": calibration, "backbone_sha256": backbone}
        model = train._initialize("C2-0", binding=binding, check=check)
        assert model.variant == "ak-c2-gain-21-22-v1/C2-0"
        assert model.read_gain_record_sha256 == train.digest(calibration)
        assert [b.read_gain.item() for b in model.blocks] == calibration["gains"]
        torch.default_generator.manual_seed(21)
        delta = train._initialize("Delta", binding=binding, check=check)
        assert delta.variant == "ak-c2-gain-21-22-v1/Delta"
        params = dict(delta.named_parameters())
        for key, value in native.named_parameters():
            assert torch.equal(params.pop(key), value)
        assert set(params) == {f"blocks.{i}.memory.W_beta.weight" for i in range(2)}
        assert all(w.shape == (1, 256) and not w.count_nonzero() for w in params.values())


class Tiny(torch.nn.Module):
    def __init__(self, name, *, calibration, check):
        super().__init__()
        check()
        assert name == "C2-0" and torch.initial_seed() == 21
        self.name, self.variant = name, f"{train.NAMESPACE}/{name}"
        self.task, self.permutation = "A-K", "P1"
        self.scores = torch.nn.Parameter(torch.rand(3))
        self.read_gain_record_sha256 = train.digest(calibration)
        self.blocks = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
        for block, gain in zip(self.blocks, calibration["gains"], strict=True):
            block.register_buffer("read_gain", torch.tensor(gain))

    def forward(self, kind, key, value, lag, *, key_traces, check):
        scores = self.scores
        for i in range(2):
            for event in (WRITE, QUERY):
                raw = self.scores.tanh()
                raw.retain_grad()
                fallback = torch.zeros(int((kind == event).sum()), 16, 8, dtype=torch.bool)
                fallback[0, 0, 0] = True
                key_traces.append(KeyTrace(i, event, raw, fallback))
                scores = scores + raw
        return _outputs(scores, kind, lag)


def _outputs(scores, kind, lag):
    kv = SimpleNamespace(
        keys=torch.zeros(8, 32, 128), values=torch.zeros(8, 32, 128), positions=lag[:, :32]
    )
    cache = [SimpleNamespace(kv=kv, state=torch.zeros(8, 16, 16)) for _ in range(2)]
    return scores.expand(*kind.shape, 3), cache


class TinyMatrix(torch.nn.Module):
    def __init__(self, name, *, check=check):
        super().__init__()
        check()
        assert name in ("M0", "Delta")
        self.name, self.variant = name, f"{train.NAMESPACE}/{name}"
        self.task, self.permutation = "A-K", "P1"
        self.scores = torch.nn.Parameter(torch.rand(3))
        self.blocks = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
        for block in self.blocks:
            block.memory = torch.nn.Module()
            block.memory.W_key = torch.nn.Linear(3, 1, bias=False)
        if name == "Delta":
            for block in self.blocks:
                block.memory.W_beta = torch.nn.Linear(256, 1, bias=False)
                torch.nn.init.zeros_(block.memory.W_beta.weight)

    def forward(self, kind, key, value, lag, *, key_traces, check):
        assert key_traces == []
        scores = self.scores
        for block in self.blocks:
            m = block.memory
            scores = scores + (m.W_key.weight.flatten() + m.W_beta.weight.mean()) * self.scores
        return _outputs(scores, kind, lag)


@pytest.fixture
def binding(monkeypatch, calibration):
    stream = manifests._id(22, "train", "A-K")
    cases = [
        manifests.Case(
            manifests._id(stream, i, 2, "near"),
            _events(512, {1: (1, i % 3), 2: (2, 0)}, {3: 1}, "near"),
        )
        for i in range(8)
    ]

    def batches(state, stop):
        assert state == ResumeState("A-K", 22) and stop == 1
        yield tuple(cases)

    def prepare(seed, device):
        assert (seed, device) == (21, "cpu")
        torch.default_generator.manual_seed(seed)

    ids = sha256(b"".join(c.case_id.encode() for c in cases)).hexdigest()
    fingerprint = sha256(b"".join(map(manifests.fingerprint, cases))).hexdigest()
    monkeypatch.setattr(ResumeState, "batches", batches)
    monkeypatch.setattr(train.prefix, "_STATE", ResumeState("A-K", 22, 1))
    monkeypatch.setattr(train.prefix, "_QUERIES", 8)
    monkeypatch.setattr(train.prefix, "_IDS", ids)
    monkeypatch.setattr(train.prefix, "_TRAIN", fingerprint)
    monkeypatch.setattr(train, "_DEVICE", "cpu")
    monkeypatch.setattr(train, "GainModel", Tiny)
    monkeypatch.setattr(train, "DeltaModel", TinyMatrix)
    monkeypatch.setattr(train, "ToyModel", TinyMatrix)
    monkeypatch.setattr(train.core, "prepare", prepare)
    monkeypatch.setattr(train.core, "perf_counter", count().__next__)
    with torch.random.fork_rng(devices=[]):
        prepare(21, "cpu")
        model = Tiny("C2-0", calibration=calibration, check=check)
        yield {
            "namespace": train.NAMESPACE,
            "commit": "a" * 40,
            "audit_sha256": "b" * 64,
            "calibration": calibration,
            "backbone_sha256": train._backbone(model),
            "train_sha256": {"1": fingerprint},
            "ordered_ids_sha256": {"train": ids},
        }


def test_round_trip(tmp_path, binding):
    record = train.fit(tmp_path, binding, check)
    rng = torch.get_rng_state()
    model, restored = train.restore(tmp_path, binding, check)
    assert torch.equal(torch.get_rng_state(), rng)
    assert record == restored and record["binding"] == binding
    assert not model.training and model.scores.device.type == "cpu"
    assert record["state_sha256"] == train.core._state_hash(model) != record["initial_state_sha256"]
    assert record["key_channels"] == 2 * (16 + 8) * 128
    assert record["fallback_count"] == 4
    assert len(record["steps"][0]["keys"]) == 4
    with pytest.raises(ValueError, match="fresh"):
        train.fit(tmp_path, binding, check)
    with pytest.raises(ValueError, match="binding"):
        train.restore(tmp_path, dict(binding, commit="c" * 40), check)
    checkpoint_paths(tmp_path, 1)[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        train.restore(tmp_path, binding, check)


def test_delta_round_trip_and_arm_isolation(tmp_path, binding):
    delta, c2 = tmp_path / "Delta", tmp_path / "C2-0"
    delta.mkdir()
    c2.mkdir()
    data = train.batches(binding, check)
    record = train.fit(delta, binding, check, name="Delta", prepared=data)
    model, restored = train.restore(delta, binding, check, name="Delta")
    assert record == restored and record["binding"] == binding
    assert record["variant"] == "ak-c2-gain-21-22-v1/Delta"
    assert record["key_channels"] == record["fallback_count"] == 0
    assert record["steps"][0]["keys"] == []
    assert not model.training and model.scores.device.type == "cpu"
    assert not hasattr(model, "read_gain_record_sha256")
    assert train.core._state_hash(model) == record["state_sha256"]
    train.fit(c2, binding, check, prepared=data)
    with pytest.raises(ValueError, match="identity"):
        train.restore(delta, binding, check)
    with pytest.raises(ValueError, match="identity"):
        train.restore(c2, binding, check, name="Delta")


@pytest.mark.parametrize("layer", ["W_key", "W_beta"])
def test_delta_private_initialization(tmp_path, binding, monkeypatch, layer):
    def changed(name, *, check):
        model = TinyMatrix(name, check=check)
        with torch.no_grad():
            getattr(model.blocks[1].memory, layer).weight.add_(1)
        return model

    monkeypatch.setattr(train, "DeltaModel", changed)
    with pytest.raises(ValueError, match="initialization"):
        train.fit(tmp_path, binding, check, name="Delta")
    assert not list(tmp_path.iterdir())


def test_checks_before_reservation(tmp_path, binding):
    with pytest.raises(ValueError, match="arm"):
        train.fit(tmp_path, binding, check, name="M0")
    for changes in (
        {"namespace": train.prefix.NAMESPACE},
        {"train_sha256": {}},
        {"backbone_sha256": "changed"},
        {"calibration": dict(binding["calibration"], gains=[120.0, 100.0])},
    ):
        with pytest.raises(ValueError, match="binding|backbone|gain"):
            train.fit(tmp_path, binding | changes, check)
    assert not list(tmp_path.iterdir())


def test_missing_live_trace_leaves_reservation(tmp_path, binding, monkeypatch):
    forward = Tiny.forward

    def incomplete(self, *args, key_traces, **kwargs):
        result = forward(self, *args, key_traces=key_traces, **kwargs)
        key_traces.pop()
        return result

    monkeypatch.setattr(Tiny, "forward", incomplete)
    with pytest.raises(ValueError, match="incomplete key traces"):
        train.fit(tmp_path, binding, check)
    path, meta = checkpoint_paths(tmp_path, 1)
    assert meta.with_suffix(".started").is_file() and not path.exists()
    with pytest.raises(ValueError, match="fresh"):
        train.fit(tmp_path, binding, check)


@pytest.mark.parametrize(
    "name, change",
    [("C2-0", k) for k in ("gain", "digest", "step", "identity", "trace", "count", "grad", "total")]
    + [("Delta", k) for k in ("digest", "step", "trace", "total")],
)
def test_resealed_corruption(tmp_path, binding, name, change):
    record = train.fit(tmp_path, binding, check, name=name)
    path, meta = checkpoint_paths(tmp_path, 1)
    saved = torch.load(path, weights_only=True)
    keys = record["steps"][0]["keys"]
    if change == "gain":
        saved["model"]["blocks.1.read_gain"].fill_(100.0)
    elif change == "digest":
        saved["read_gain_record_sha256"] = "0" * 64
    elif change == "step":
        saved["optimizer"]["state"][0]["step"].zero_()
    elif change == "identity":
        saved["identity"] = ("A-K", "C2-0", "P1")
    elif change == "trace":
        keys.append({"block": 0, "event": "query"})
    elif change == "count":
        keys[0]["channels"] += 128
    elif change == "grad":
        keys[0]["grad_norm"] = -1
    else:
        record["fallback_count"] += 1
    torch.save(saved, path)
    record["checkpoint_sha256"] = sha256(path.read_bytes()).hexdigest()
    meta.write_bytes(train.core._json(record))
    meta.with_suffix(".sha256").write_text(sha256(meta.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="read gain|AdamW|identity|key trace"):
        train.restore(tmp_path, binding, check, name=name)
