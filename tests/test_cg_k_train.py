"""Only hand-built CPU samples, a three-logit module and a synthetic clock."""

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
from slrn import cg_k_train as train
from slrn.cg_k import CG_ARMS, KeyTrace
from slrn.training import checkpoint_paths


class _Tiny(torch.nn.Module):
    def __init__(self, name, *, check):
        super().__init__()
        check()
        assert torch.initial_seed() == 51
        self.name, self.variant = name, f"cg-k-v1/{name}"
        self.task, self.permutation = "A-K", "P1"
        self.scores = torch.nn.Parameter(torch.rand(3))
        self.register_buffer("fixed", torch.ones(1), persistent=False)

    def forward(self, kind, key, value, lag, *, key_traces, check):
        check()
        assert kind.device.type == "cpu"
        scale = random.random() + np.random.random() + torch.rand(())
        scores = self.scores * scale
        if self.name in CG_ARMS:
            for i in range(2):
                for event in (WRITE, QUERY):
                    raw = self.scores.tanh()
                    raw.retain_grad()
                    key_traces.append(KeyTrace(i, event, raw, torch.tensor([True, False])))
                    scores = scores + raw
        kv = SimpleNamespace(keys=key, values=value, positions=lag)
        return scores.expand(*kind.shape, 3), [SimpleNamespace(state=None, kv=kv)]


def _sample(i):
    writes = {1: (1, i % 3), 2: (2, (i + 1) % 3)}
    return _events(512, writes, {3: 1, 4: 2}, "near")


@pytest.fixture(autouse=True)
def stream(monkeypatch):
    before = random.getstate(), np.random.get_state(), torch.get_rng_state()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    samples = [_sample(i) for i in range(24)]
    monkeypatch.setattr(train, "_DEVICE", "cpu")
    monkeypatch.setattr(train, "_STAGE", 1)
    monkeypatch.setattr(train, "_FINAL", 3)
    monkeypatch.setattr(train, "perf_counter", count().__next__)
    monkeypatch.setattr(train, "CGModel", _Tiny)
    monkeypatch.setattr(train.data, "training_samples", lambda check: iter(samples))
    try:
        yield samples
    finally:
        random.setstate(before[0])
        np.random.set_state(before[1])
        torch.set_rng_state(before[2])
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn


def _fit(root, target=1, *, name="Q4-0", binding=None, check=lambda: None):
    return train.fit(name, root, {"tree": "fixed"} if binding is None else binding, target, check)


def _load(root, update):
    path, record = checkpoint_paths(root, update)
    report = json.loads(record.read_bytes())
    assert sha256(path.read_bytes()).hexdigest() == report["checkpoint_sha256"]
    assert sha256(record.read_bytes()).hexdigest() == record.with_suffix(".sha256").read_text()
    return torch.load(path, weights_only=True, map_location="cpu"), report


def test_resume_exact_even_after_intervening_rng_and_model_changes(tmp_path, stream, monkeypatch):
    arm, ref = tmp_path / "arm", tmp_path / "ref"
    arm.mkdir()
    ref.mkdir()
    model, stage = _fit(arm)
    saved, receipt = _load(arm, 1)
    assert receipt == stage
    assert saved["state"] == {"seed": 52, "task": "A-K", "updates": 1}
    assert saved["positions"] == 4096 and saved["cursor"] == 8
    assert stage["fallback_count"] == 4 and stage["key_channels"] == 8
    with torch.no_grad():
        model.scores.zero_()
    random.seed(18)
    np.random.seed(18)
    torch.manual_seed(18)
    model, final = _fit(arm, 3)
    assert model.scores.grad is None
    assert final["steps"][:1] == stage["steps"]
    assert final["parent_checkpoint_sha256"] == stage["checkpoint_sha256"]
    assert final["train_data_hash"] == stage["stream_sha256"]
    assert final["cursor"] == 24 and final["positions"] == 3 * 4096
    assert final["train_queries"] == 48
    assert final["wall_seconds"] == 2 and final["positions_per_s"] == 6144
    assert final["fallback_count"] == 12 and final["key_channels"] == 24
    for i, row in enumerate(final["steps"], 1):
        assert row["updates"] == i and row["lr"] == budget.lr_for_update(i)
        assert row["grad_norm"] > 0 and all(k["grad_norm"] > 0 for k in row["keys"])
    assert _load(arm, 1)[1] == stage
    resumed, receipt = _load(arm, 3)
    assert receipt == final
    # Change only the fixture boundary to get an uninterrupted three-step reference.
    monkeypatch.setattr(train, "_STAGE", 3)
    monkeypatch.setattr(train, "_FINAL", 4)
    stream.extend(_sample(i) for i in range(24, 32))
    _, direct = _fit(ref, 3)
    assert final["steps"] == direct["steps"]
    assert final["state_sha256"] == direct["state_sha256"]
    reference = _load(ref, 3)[0]
    for key in ("model", "optimizer", "torch_rng", "cuda_rng"):
        torch.testing.assert_close(resumed.pop(key), reference.pop(key), rtol=0, atol=0)
    assert resumed == reference


def test_control_and_audit_fingerprints(tmp_path, stream):
    prefix = {}
    digest = sha256()
    ids = sha256()
    for i, sample in enumerate(stream):
        case_id = manifests._id(manifests._id(52, "train", "A-K"), i, 2, "near")
        ids.update(case_id.encode())
        digest.update(manifests.fingerprint(manifests.Case(case_id, sample)))
        if i in (7, 23):
            prefix[str((i + 1) // 8)] = digest.hexdigest()
    binding = {"train_sha256": prefix, "ordered_ids_sha256": {"train": ids.hexdigest()}}
    _, report = _fit(tmp_path, name="T0", binding=binding)
    assert report["train_data_hash"] == prefix["1"]
    assert report["stream_sha256"] == prefix["3"]
    assert report["ordered_train_ids_sha256"] == ids.hexdigest()
    assert report["fallback_count"] == report["key_channels"] == 0
    assert report["steps"][0]["keys"] == []
    prefix["1"] = "changed"
    assert report["binding"] != binding
    with pytest.raises(ValueError, match="audit"):
        _fit(tmp_path, 3, name="T0", binding=binding)


@pytest.mark.parametrize("target", [True, 1.0, 0, 2, 977, 2442])
def test_bad_target(tmp_path, target):
    with pytest.raises(ValueError, match="target"):
        _fit(tmp_path, target)


def test_stages_once_in_order(tmp_path):
    with pytest.raises(ValueError, match="arm"):
        _fit(tmp_path, name="D1")
    with pytest.raises(ValueError, match="checkpoint"):
        _fit(tmp_path, 3)
    _fit(tmp_path)
    with pytest.raises(ValueError, match="checkpoint"):
        _fit(tmp_path)
    _fit(tmp_path, 3)
    with pytest.raises(ValueError, match="checkpoint"):
        _fit(tmp_path, 3)


@pytest.mark.parametrize("suffix", [".pt", ".json", ".sha256", ".started"])
def test_corrupt_checkpoint(tmp_path, suffix):
    _fit(tmp_path)
    record = checkpoint_paths(tmp_path, 1)[1]
    with record.with_suffix(suffix).open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        _fit(tmp_path, 3)
    assert not list(tmp_path.glob("checkpoint-0003.*"))


def test_resume_rejects_other_arm_or_binding(tmp_path):
    _fit(tmp_path)
    with pytest.raises(ValueError, match="identity"):
        _fit(tmp_path, 3, name="C2-0")
    with pytest.raises(ValueError, match="binding"):
        _fit(tmp_path, 3, binding={"tree": "other"})


@pytest.mark.parametrize("index", [0, 23])
def test_changed_prefix_or_suffix_stops_before_resume(tmp_path, stream, index):
    _fit(tmp_path)
    stream[index] = _sample(index + 1)
    with pytest.raises(ValueError, match="stream changed"):
        _fit(tmp_path, 3)
    assert not list(tmp_path.glob("checkpoint-0003.*"))


@pytest.mark.parametrize("extra", [True, False])
def test_wrong_stream_size(tmp_path, stream, extra):
    if extra:
        stream.append(_sample(24))
    else:
        stream.pop()
    with pytest.raises(ValueError, match="training"):
        _fit(tmp_path)
    assert not list(tmp_path.iterdir())


def test_interrupted_attempt_blocks_reroll(tmp_path):
    def abort():
        if list(tmp_path.glob("*.started")):
            raise TimeoutError

    with pytest.raises(TimeoutError):
        _fit(tmp_path, check=abort)
    assert not list(tmp_path.glob("*.pt"))
    assert json.loads(next(tmp_path.glob("*.started")).read_bytes())["reserved_positions"] == 4096
    for target in (1, 3):
        with pytest.raises(ValueError, match="checkpoint"):
            _fit(tmp_path, target)


def test_nonfinite_moments_never_commit(tmp_path, monkeypatch):
    step = torch.optim.AdamW.step

    def corrupt(optimizer, *args, **kwargs):
        step(optimizer, *args, **kwargs)
        next(iter(optimizer.state.values()))["exp_avg_sq"].fill_(float("inf"))

    monkeypatch.setattr(torch.optim.AdamW, "step", corrupt)
    with pytest.raises(FloatingPointError, match="moments"):
        _fit(tmp_path)
    assert not list(tmp_path.glob("*.pt"))


def test_reject_bad_mask_before_spending(tmp_path, stream):
    stream[0].targets[0] = 0
    with pytest.raises(ValueError, match="mask"):
        _fit(tmp_path)
    assert not list(tmp_path.iterdir())


def test_stop_after_partial_save(tmp_path):
    def abort():
        if checkpoint_paths(tmp_path, 1)[0].exists():
            raise TimeoutError

    with pytest.raises(TimeoutError):
        _fit(tmp_path, check=abort)
    assert not checkpoint_paths(tmp_path, 1)[1].exists()
    for target in (1, 3):
        with pytest.raises(ValueError, match="checkpoint"):
            _fit(tmp_path, target)


def test_nonfinite_gradient_never_steps(tmp_path, monkeypatch):
    class BadGradient(_Tiny):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.scores.register_hook(lambda grad: grad * float("inf"))

    monkeypatch.setattr(train, "CGModel", BadGradient)
    with pytest.raises(FloatingPointError, match="gradient norm"):
        _fit(tmp_path)
    assert not list(tmp_path.glob("*.pt"))


def test_matched_prepared_stream(tmp_path):
    prepared = train.prepare_batches(train._FINAL, lambda: None)
    a, b = prepared[train._STAGE], prepared[train._FINAL]
    assert len(a[0]) == 1 and len(b[0]) == 2 and a[1:] == b[1:]
    binding = {
        "train_sha256": {str(k): v for k, v in a[1].items()},
        "ordered_ids_sha256": {"train": a[2]},
    }
    for name in ("T0", "Q4-0"):
        path = tmp_path / name
        path.mkdir()
        for target in (train._STAGE, train._FINAL):
            _, result = train.fit(
                name, path, binding, target, lambda: None, prepared=prepared[target]
            )
            assert result["updates"] == target
