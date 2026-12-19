"""Private stream and resume fixtures with a synthetic clock and no production inputs."""

import random
from itertools import count
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data.synthetic import _events
from slrn import shared_train as train
from slrn.cg_k_v2 import CGModel
from slrn.training import checkpoint_paths


def check():
    pass


def test_production_intervals(monkeypatch):
    def batches(start, target, check, protocol):
        assert protocol.arms == ("S32", "M0")
        assert (protocol.seed, protocol.data_seed) == (61, 62)
        assert protocol.milestones == (245, 971, 1220)
        assert protocol.namespace == "ak-shared-32x12-v1"
        assert protocol.device == "cuda" and protocol.record_hashes
        return list(range(start + 1, target + 1)), {}, "ids"

    monkeypatch.setattr(train.core, "_batches", batches)
    a = train.prepare_batches("signal", check)
    b = train.prepare_batches("final", check)
    assert list(a) == [245] and list(b) == [971, 1220]
    assert a[245][0] + b[971][0] + b[1220][0] == list(range(1, 1221))
    with pytest.raises(ValueError, match="stage"):
        train.prepare_batches("controls", check)


def test_seeded_backbone_and_m0(monkeypatch):
    # Reconstruct the reference on this CPU. Production pins the original host hashes.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(61)
        backbone = train.core._state_hash(CGModel("T1"))
        torch.manual_seed(61)
        m0 = train.core._state_hash(CGModel("M0"))
        monkeypatch.setattr(train, "BACKBONE", backbone)
        monkeypatch.setattr(train, "M0_INITIAL", m0)
        for name in train.MEMORY:
            torch.manual_seed(61)
            assert train._initialize(name, check=check).name == name
        torch.manual_seed(60)
        with pytest.raises(ValueError, match="backbone"):
            train._initialize("S32", check=check)
        monkeypatch.setattr(train, "M0_INITIAL", "changed")
        torch.manual_seed(61)
        with pytest.raises(ValueError, match="M0"):
            train._initialize("M0", check=check)


class Tiny(torch.nn.Module):
    def __init__(self, name, *, check):
        super().__init__()
        check()
        self.name, self.variant = name, f"{train.NAMESPACE}/{name}"
        self.task, self.permutation = "A-K", "P1"
        self.scores = torch.nn.Parameter(torch.rand(3))

    def forward(self, kind, key, value, lag, *, key_traces, check):
        scale = torch.rand(()) + random.random() + np.random.random()
        kv = SimpleNamespace(keys=key, values=value, positions=lag)
        return (self.scores * scale).expand(*kind.shape, 3), [SimpleNamespace(state=None, kv=kv)]


@pytest.fixture
def stream(monkeypatch):
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    debug = torch.get_deterministic_debug_mode()
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    samples = [_events(512, {1: (1, i % 3)}, {3: 1}, "near") for i in range(32)]
    monkeypatch.setattr(train, "_MILESTONES", (1, 3, 4))
    monkeypatch.setattr(train, "_DEVICE", "cpu")
    monkeypatch.setattr(train, "_initialize", Tiny)
    monkeypatch.setattr(train.data, "training_samples", lambda check: iter(samples))
    monkeypatch.setattr(train.core, "perf_counter", count().__next__)
    try:
        batches = train.prepare_batches("signal", check) | train.prepare_batches("final", check)
        _, hashes, ids = batches[1]
        yield (
            batches,
            {
                "train_sha256": {str(k): v for k, v in hashes.items()},
                "ordered_ids_sha256": {"train": ids},
            },
        )
    finally:
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        torch.set_deterministic_debug_mode(debug)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


@pytest.mark.parametrize("arm", ["S32", "M0"])
def test_split_matches_single_fit(tmp_path, stream, monkeypatch, arm):
    batches, binding = stream
    signal, final, ref = (tmp_path / k for k in ("signal", "final", "single"))
    for folder in (signal, final, ref):
        folder.mkdir()
    previous = None
    for target in (1, 3, 4):
        model, report = train.fit(
            arm,
            signal if target == 1 else final,
            binding,
            target,
            check,
            prepared=batches[target],
            signal_root=None if target == 1 else signal,
        )
        assert report.get("parent_checkpoint_sha256") == previous
        previous = report["checkpoint_sha256"]
        assert report["state_sha256"] == train.core._state_hash(model)
        assert report["positions"] == target * 4096
    all_batches = [row for part in batches.values() for row in part[0]]
    monkeypatch.setattr(train, "_MILESTONES", (4,))
    end_hash = {"4": binding["train_sha256"]["4"]}
    _, direct = train.fit(
        arm,
        ref,
        dict(binding, train_sha256=end_hash),
        4,
        check,
        prepared=(all_batches, {4: end_hash["4"]}, batches[1][2]),
    )
    for k in ("state_sha256", "steps", "stream_sha256", "train_queries"):
        assert direct[k] == report[k]


def test_reject_refit_or_wrong_stream(tmp_path, stream):
    batches, binding = stream
    for name in ("T0", "T1"):
        with pytest.raises(ValueError, match="arm"):
            train.fit(name, tmp_path, binding, 1, check, prepared=batches[1])
    with pytest.raises(ValueError, match="digest"):
        train.fit(
            "M0", tmp_path, dict(binding, train_sha256={"1": "bad"}), 1, check, prepared=batches[1]
        )
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="checkpoint"):
        train.fit("S32", tmp_path, binding, 3, check, prepared=batches[3])
    final = tmp_path / "final"
    final.mkdir()
    train.fit("S32", tmp_path, binding, 1, check, prepared=batches[1])
    checkpoint_paths(tmp_path, 1)[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        train.fit("S32", final, binding, 3, check, prepared=batches[3], signal_root=tmp_path)
    assert not list(final.iterdir())
