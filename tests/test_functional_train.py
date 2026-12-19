"""CPU-only fixtures with synthetic events, weights and clock."""

import json
from hashlib import sha256
from itertools import count
from types import SimpleNamespace

import pytest
import torch

from data import manifests
from data.synthetic import _events
from slrn import functional_train as train
from slrn.model import ToyModel
from slrn.training import checkpoint_paths


def check():
    pass


def test_frozen_plan_and_seed21_backbone(tmp_path):
    assert train._STATE == train.ResumeState("A-K", 22, 977)
    assert (train._STATE.cursor, train._STATE.positions, train._QUERIES) == (7816, 4001792, 45923)
    assert checkpoint_paths(tmp_path, 977)[0].name == "checkpoint-0977.pt"
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        backbone = train._backbone(train.FunctionalModel("S32"))
        for arm in ("M0", "T0", "T1"):
            torch.default_generator.manual_seed(21)
            assert train._backbone(ToyModel(arm)) == backbone


class Tiny(torch.nn.Module):
    def __init__(self, name, *, check):
        super().__init__()
        check()
        assert name == "S32"
        self.name, self.variant = name, f"{train.NAMESPACE}/{name}"
        self.task, self.permutation = "A-K", "P1"
        self.scores = torch.nn.Parameter(torch.rand(3))

    def forward(self, kind, key, value, lag, *, key_traces, check):
        kv = SimpleNamespace(
            keys=torch.zeros(8, 32, 128), values=torch.zeros(8, 32, 128), positions=lag[:, :32]
        )
        cache = [SimpleNamespace(kv=kv, state=s) for s in (torch.zeros(8, 32, 12), None)]
        return self.scores.expand(*kind.shape, 3), cache


@pytest.fixture
def stream(monkeypatch):
    cases = [
        manifests.Case(
            manifests._id(manifests._id(22, "train", "A-K"), i, 1, "near"),
            _events(512, {1: (1, i % 3)}, {3: 1}, "near"),
        )
        for i in range(8)
    ]

    def batches(state, stop):
        assert state == train.ResumeState("A-K", 22) and stop == 1
        yield tuple(cases)

    def prepare(seed, device):
        assert (seed, device) == (21, "cpu")
        torch.default_generator.manual_seed(seed)

    monkeypatch.setattr(train.ResumeState, "batches", batches)
    monkeypatch.setattr(train, "_STATE", train.ResumeState("A-K", 22, 1))
    monkeypatch.setattr(train, "_DEVICE", "cpu")
    monkeypatch.setattr(train, "_QUERIES", 8)
    monkeypatch.setattr(
        train, "_IDS", sha256(b"".join(c.case_id.encode() for c in cases)).hexdigest()
    )
    monkeypatch.setattr(
        train, "_TRAIN", sha256(b"".join(map(manifests.fingerprint, cases))).hexdigest()
    )
    monkeypatch.setattr(train, "FunctionalModel", Tiny)
    monkeypatch.setattr(train.core, "prepare", prepare)
    monkeypatch.setattr(train.core, "perf_counter", count().__next__)
    with torch.random.fork_rng(devices=[]):
        prepare(21, "cpu")
        yield (
            {
                "commit": "a" * 40,
                "audit_sha256": "b" * 64,
                "backbone_sha256": train._backbone(Tiny("S32", check=check)),
                "train_sha256": {"1": train._TRAIN},
                "ordered_ids_sha256": {"train": train._IDS},
            },
            cases,
        )


def test_fit_restore_once(tmp_path, stream):
    binding, _ = stream
    record = train.fit(tmp_path, binding, check)
    rng = torch.get_rng_state()
    model, restored = train.restore(tmp_path, binding, check)
    assert torch.equal(torch.get_rng_state(), rng)
    assert not model.training and model.scores.device.type == "cpu"
    assert record == restored == json.loads(checkpoint_paths(tmp_path, 1)[1].read_bytes())
    assert record["binding"] == binding
    assert record["variant"] == "ak-functional-21-22-v1/S32"
    assert record["state_sha256"] == train.core._state_hash(model) != record["initial_state_sha256"]
    assert record["positions"] == 4096 and len(record["steps"]) == 1
    with pytest.raises(ValueError, match="fresh"):
        train.fit(tmp_path, binding, check)
    with pytest.raises(ValueError, match="binding"):
        train.restore(tmp_path, dict(binding, commit="c" * 40), check)
    checkpoint_paths(tmp_path, 1)[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        train.restore(tmp_path, binding, check)


def test_checks_before_reservation(tmp_path, stream):
    binding, cases = stream
    for key in ("train_sha256", "ordered_ids_sha256", "audit_sha256", "backbone_sha256"):
        with pytest.raises(ValueError, match="binding|backbone"):
            train.fit(
                tmp_path, binding | {key: "changed" if key == "backbone_sha256" else {}}, check
            )
    cases.reverse()
    with pytest.raises(ValueError, match="IDs"):
        train.fit(tmp_path, binding, check)
    cases.reverse()
    cases[0].sample.targets[3] = 2
    with pytest.raises(ValueError, match="digest"):
        train.fit(tmp_path, binding, check)
    assert not list(tmp_path.iterdir())


def test_interrupted_reservation_is_final(tmp_path, stream):
    binding, _ = stream
    path, meta = checkpoint_paths(tmp_path, 1)
    marker = meta.with_suffix(".started")

    def interrupt():
        if marker.exists():
            raise TimeoutError

    with pytest.raises(TimeoutError):
        train.fit(tmp_path, binding, interrupt)
    assert json.loads(marker.read_bytes())["reserved_positions"] == 4096
    assert not path.exists()
    with pytest.raises(ValueError, match="fresh"):
        train.fit(tmp_path, binding, check)
    with pytest.raises(ValueError, match="checkpoint"):
        train.restore(tmp_path, binding, check)


@pytest.mark.parametrize(
    "change", ["weight", "step", "moment", "group", "scheduler", "progress", "receipt"]
)
def test_resealed_corruption(tmp_path, stream, change):
    binding, _ = stream
    record = train.fit(tmp_path, binding, check)
    path, meta = checkpoint_paths(tmp_path, 1)
    saved = torch.load(path, weights_only=True)
    opt = saved["optimizer"]
    if change == "weight":
        saved["model"]["scores"][0] += 1
    elif change == "step":
        opt["state"][0]["step"].zero_()
    elif change == "moment":
        opt["state"][0]["exp_avg_sq"][0] = -1
    elif change == "group":
        opt["param_groups"][0]["foreach"] = True
    elif change == "scheduler":
        saved["scheduler"]["_step_count"] += 1
    elif change == "progress":
        saved["cursor"] += 1
    else:
        record["steps"][0]["lr"] = 0
    torch.save(saved, path)
    record["checkpoint_sha256"] = sha256(path.read_bytes()).hexdigest()
    meta.write_bytes(train.core._json(record))
    meta.with_suffix(".sha256").write_text(sha256(meta.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="state mismatch|AdamW|progress|receipt"):
        train.restore(tmp_path, binding, check)
