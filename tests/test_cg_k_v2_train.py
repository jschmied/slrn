"""Private CPU fixtures with hand-built samples, three logits and a synthetic clock."""

import json
import random
from hashlib import sha256
from itertools import count
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data import manifests
from data.synthetic import QUERY, WRITE, _events
from slrn import budget
from slrn import cg_k_train as shared
from slrn import cg_k_v2_train as train
from slrn.cg_k import KeyTrace
from slrn.training import checkpoint_paths


def _check():
    pass


def test_protocol_and_production_slices(monkeypatch):
    def batches(start, target, check, protocol):
        assert (start, protocol.seed, protocol.data_seed) == (0, 61, 62)
        assert protocol.namespace == "cg-k-v2" and protocol.device == "cuda"
        assert protocol.arms == ("C2-0", "Q4-0", "D0", "M0", "T0", "T1")
        assert protocol.milestones == (245, 971, 1220)
        return list(range(1, target + 1)), dict.fromkeys(protocol.milestones), "ids"

    monkeypatch.setattr(shared, "_batches", batches)
    signal = train.prepare_batches(245, _check)
    full = train.prepare_batches(1220, _check)
    assert list(full) == [245, 971, 1220] and signal == {245: full[245]}
    assert [len(part[0]) for part in full.values()] == [245, 726, 249]
    assert [i for part in full.values() for i in part[0]] == list(range(1, 1221))
    for target in (971, 977, 1220.0, True):
        with pytest.raises(ValueError, match="target"):
            train.prepare_batches(target, _check)


class _Tiny(torch.nn.Module):
    def __init__(self, name, *, check):
        super().__init__()
        check()
        assert torch.initial_seed() == 61
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        self.name, self.variant = name, f"cg-k-v2/{name}"
        self.task, self.permutation = "A-K", "P1"
        self.scores = torch.nn.Parameter(torch.rand(3))

    def forward(self, kind, key, value, lag, *, key_traces, check):
        assert kind.device.type == "cpu"
        scores = self.scores * (random.random() + np.random.random() + torch.rand(()))
        if self.name == "Q4-0":
            for block in (0, 1):
                for event in (WRITE, QUERY):
                    raw = self.scores.tanh()
                    raw.retain_grad()
                    key_traces.append(KeyTrace(block, event, raw, torch.tensor([False])))
                    scores = scores + raw
        kv = SimpleNamespace(keys=key, values=value, positions=lag)
        return scores.expand(*kind.shape, 3), [SimpleNamespace(state=None, kv=kv)]


@pytest.fixture
def stream(monkeypatch):
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    debug = torch.get_deterministic_debug_mode()
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    samples = [_events(512, {1: (1, i % 3)}, {3: 1}, "near") for i in range(48)]
    monkeypatch.setattr(train, "_MILESTONES", (1, 3, 6))
    monkeypatch.setattr(train, "_DEVICE", "cpu")
    monkeypatch.setattr(train, "CGModel", _Tiny)
    monkeypatch.setattr(train.data, "training_samples", lambda check: iter(samples))
    monkeypatch.setattr(shared, "perf_counter", count().__next__)
    try:
        yield samples
    finally:
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        torch.set_deterministic_debug_mode(debug)
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn


def _binding(samples):
    digest, ids, hashes = sha256(), sha256(), {}
    stream = manifests._id(62, "train", "A-K")
    for i, sample in enumerate(samples):
        case_id = manifests._id(stream, i, 1, "near")
        ids.update(case_id.encode())
        digest.update(manifests.fingerprint(manifests.Case(case_id, sample)))
        if i + 1 in (8, 24, 48):
            hashes[str((i + 1) // 8)] = digest.hexdigest()
    return {"train_sha256": hashes, "ordered_ids_sha256": {"train": ids.hexdigest()}}


@pytest.mark.parametrize("name", ["T0", "Q4-0"])
def test_resume_matches_uninterrupted(tmp_path, stream, monkeypatch, name):
    memory = name == "Q4-0"
    folder = tmp_path / "final"
    folder.mkdir()
    signal = tmp_path / "signal" if memory else None
    if memory:
        signal.mkdir()
    binding = _binding(stream)
    prepared = train.prepare_batches(1 if memory else 6, _check)
    previous = None
    for start, target in ((0, 1), (1, 3), (3, 6)):
        if memory and target == 3:
            prepared = train.prepare_batches(6, _check)
        root = signal if memory and not start else folder
        torch.use_deterministic_algorithms(False)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model, report = train.fit(
            name,
            root,
            binding,
            target,
            _check,
            prepared=prepared[target],
            signal_root=signal if start else None,
        )
        path, record = checkpoint_paths(root, target)
        assert report == json.loads(record.read_bytes())
        assert report["state_sha256"] == train._state_hash(model)
        assert report["checkpoint_sha256"] == sha256(path.read_bytes()).hexdigest()
        assert report["seed"] == 61 and report["data_seed"] == 62
        assert report["variant"] == f"cg-k-v2/{name}"
        assert report["training_hashes"] == binding["train_sha256"]
        assert report["stream_sha256"] == binding["train_sha256"]["6"]
        assert report["train_data_hash"] == binding["train_sha256"][str(target)]
        assert report["ordered_train_ids_sha256"] == binding["ordered_ids_sha256"]["train"]
        assert report["positions"] == target * 4096 and report["cursor"] == target * 8
        assert report["train_queries"] == 8 * target
        assert report["key_channels"] == (4 * target if memory else 0)
        marker = json.loads(record.with_suffix(".started").read_bytes())
        assert marker["reserved_positions"] == (target - start) * 4096
        assert marker["training_hashes"] == binding["train_sha256"]
        if previous:
            assert report["parent_checkpoint_sha256"] == previous["checkpoint_sha256"]
            assert report["steps"][:start] == previous["steps"]
        elif memory:
            original = {p: p.read_bytes() for p in signal.iterdir()}
        previous = report
        model.scores.detach().zero_()
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)

    if memory:
        assert len(original) == 4 and original == {p: p.read_bytes() for p in signal.iterdir()}
        assert not list(folder.glob("checkpoint-0001.*"))
    assert report["positions_per_s"] == 6 * 4096 / 3
    assert [r["lr"] for r in report["steps"]] == [budget.lr_for_update(i) for i in range(1, 7)]
    # Remove the two boundaries only in the CPU reference.
    ref = tmp_path / "direct"
    ref.mkdir()
    monkeypatch.setattr(train, "_MILESTONES", (6,))
    _, direct = train.fit(name, ref, {}, 6, _check)
    assert direct["steps"] == report["steps"]
    assert direct["state_sha256"] == report["state_sha256"]
    resumed, expected = [
        torch.load(checkpoint_paths(p, 6)[0], map_location="cpu", weights_only=True)
        for p in (folder, ref)
    ]
    assert resumed["state"] == {"task": "A-K", "seed": 62, "updates": 6}
    # CPU fits also snapshot any CUDA generators already initialized in the process.
    for key in ("model", "optimizer", "torch_rng", "cuda_rng"):
        torch.testing.assert_close(resumed.pop(key), expected.pop(key), rtol=0, atol=0)
    assert resumed == expected


def test_reject_wrong_protocol_or_missing_stage(tmp_path, stream):
    for name, target in (("R4-0", 1), ("M0-d", 1), ("T0", True), ("T0", 2)):
        with pytest.raises(ValueError, match="arm or update"):
            train.fit(name, tmp_path, {}, target, _check)
    for name, target in (("T0", 3), ("D0", 1)):
        with pytest.raises(ValueError, match="signal"):
            train.fit(name, tmp_path, {}, target, _check, signal_root=tmp_path)
    train.fit("T1", tmp_path, {}, 1, _check)
    for target in (1, 6):
        with pytest.raises(ValueError, match="checkpoint"):
            train.fit("T1", tmp_path, {}, target, _check)


def test_signal_pins_every_prefix_before_reservation(tmp_path, stream):
    binding = _binding(stream)
    batches, hashes, ids = train.prepare_batches(1, _check)[1]
    assert set(hashes) == {1, 3, 6}
    with pytest.raises(ValueError, match="incomplete training hash"):
        train.fit("D0", tmp_path, {}, 1, _check, prepared=(batches, {1: hashes[1]}, ids))
    hashes[3] = "changed"
    with pytest.raises(ValueError, match="audit digest"):
        train.fit("D0", tmp_path, binding, 1, _check, prepared=(batches, hashes, ids))
    stream.pop()
    with pytest.raises(ValueError, match="incomplete training batch"):
        train.prepare_batches(1, _check)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def folders(tmp_path, stream):
    signal, final = tmp_path / "signal", tmp_path / "final"
    signal.mkdir()
    final.mkdir()
    train.fit("D0", signal, {}, 1, _check)
    return signal, final


def test_resume_requires_matching_signal_only(folders):
    signal, final = folders
    for name, binding in (("M0", {}), ("D0", {"commit": "changed"})):
        with pytest.raises(ValueError, match="identity"):
            train.fit(name, final, binding, 3, _check, signal_root=signal)
    batches, hashes, ids = train.prepare_batches(6, _check)[3]
    hashes[3] = "changed"
    with pytest.raises(ValueError, match="identity"):
        train.fit("D0", final, {}, 3, _check, prepared=(batches, hashes, ids), signal_root=signal)
    assert not list(final.iterdir())
    for path in signal.iterdir():
        (final / path.name).write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="checkpoint"):
        train.fit("D0", final, {}, 3, _check, signal_root=signal)


@pytest.mark.parametrize("ancestor", [1, 3])
@pytest.mark.parametrize("suffix", [".started", ".json", ".sha256", ".pt"])
def test_final_rechecks_both_ancestors(folders, ancestor, suffix):
    signal, final = folders
    train.fit("D0", final, {}, 3, _check, signal_root=signal)
    path, _ = checkpoint_paths(signal if ancestor == 1 else final, ancestor)
    with path.with_suffix(suffix).open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        train.fit("D0", final, {}, 6, _check, signal_root=signal)
    assert not list(final.glob("checkpoint-0006.*"))


def test_final_rejects_broken_parent_link(folders):
    signal, final = folders
    train.fit("D0", final, {}, 3, _check, signal_root=signal)
    _, record = checkpoint_paths(final, 3)
    report = json.loads(record.read_bytes())
    report["parent_checkpoint_sha256"] = "0" * 64
    record.write_bytes(shared._json(report))
    record.with_suffix(".sha256").write_text(sha256(record.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="parent"):
        train.fit("D0", final, {}, 6, _check, signal_root=signal)
    assert not list(final.glob("checkpoint-0006.*"))


def test_interrupted_final_blocks_reroll(folders):
    signal, final = folders
    marker = checkpoint_paths(final, 3)[1].with_suffix(".started")

    def abort():
        if marker.exists():
            raise TimeoutError

    with pytest.raises(TimeoutError):
        train.fit("D0", final, {}, 3, abort, signal_root=signal)
    assert list(final.iterdir()) == [marker]
    assert json.loads(marker.read_bytes())["reserved_positions"] == 2 * 4096
    for target in (3, 6):
        with pytest.raises(ValueError, match="checkpoint"):
            train.fit("D0", final, {}, target, _check, signal_root=signal)
