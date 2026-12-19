"""CPU checks on handcrafted train cases only. Never open a registry stream."""

import json
import random
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data import at_shift
from data.manifests import Case
from data.synthetic import TIME, _events
from slrn import at_shift_training as fit
from slrn import budget, checkpoint, training
from slrn.at_shift_model import ShiftModel
from slrn.model import ToyModel


class _Control(torch.nn.Module):
    """Keep the real loss, optimizer, RNG and checkpoint paths inexpensive."""

    def __init__(self, variant="T0"):
        super().__init__()
        self.task, self.variant, self.permutation = "A-T", variant, "at-shift-v2"
        self.blocks = [SimpleNamespace(query_shift=True) for _ in range(2)]
        self.scores = torch.nn.Parameter(torch.zeros(256))

    def forward(self, kind, key, value, lag):
        scale = random.random() + np.random.random() + torch.rand(())
        return (scale * self.scores).expand(*kind.shape, 256), None


def _case(i):
    lag, split = (8, "near") if i % 2 == 0 else (160, "seen")
    t = 384 + i % 128
    write = t - lag
    sample = _events(512, {write: (TIME, i % 256)}, {t: write}, split, (lag,))
    return Case(f"hand-{i}", sample, source="train", phase="train")


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    before = random.getstate(), np.random.get_state(), torch.get_rng_state()
    monkeypatch.setattr(fit, "_live", {})
    monkeypatch.setattr(at_shift, "iter_cases", lambda *a, **k: pytest.fail("unexpected stream"))
    try:
        yield
    finally:
        random.setstate(before[0])
        np.random.set_state(before[1])
        torch.set_rng_state(before[2])


@pytest.fixture
def stream(monkeypatch):
    monkeypatch.setattr(fit, "SCREENING_UPDATES", 1)
    monkeypatch.setattr(fit, "ESCALATION_UPDATES", 3)
    cases = [_case(i) for i in range(24)]

    def handcrafted(name, *, count):
        assert name == "train" and count in (8, 24)
        return iter(cases[:count])

    monkeypatch.setattr(at_shift, "iter_cases", handcrafted)
    hashes = {}
    digest = sha256()
    for i, case in enumerate(cases, 1):
        at_shift.update_digest(digest, case)
        if i in (8, 24):
            hashes["train-977" if i == 8 else "train"] = digest.hexdigest()
    return cases, hashes


def _run(model, directory, updates, hashes, config="fixed", check=lambda: None):
    return fit.train_to(model, directory, updates, config, hashes, check)


def test_native_identity_unchanged_and_shift_is_distinct():
    state = checkpoint.ResumeState("A-T", 12)
    native = ToyModel("T1", "A-T")
    shifted = ShiftModel("T1")
    assert checkpoint._identity(native, state) == ("A-T", "T1", "P1")
    assert checkpoint._identity(shifted, state) == ("A-T", "T1", "at-shift-v2")
    shifted.permutation = "at-shift-v1"
    with pytest.raises(ValueError, match="shifted"):
        fit._identity(shifted, "fixed", {})
    shifted.permutation = "at-shift-v2"
    shifted.blocks[1].query_shift = False
    with pytest.raises(ValueError, match="shifted"):
        fit._identity(shifted, "fixed", {})


@pytest.mark.parametrize("from_native", [True, False])
def test_native_and_shifted_checkpoints_cannot_cross_load(tmp_path, from_native):
    def objects(model):
        opt = torch.optim.AdamW(model.parameters(), lr=budget.PEAK_LR)
        return model, opt, budget.make_scheduler(opt)

    native = objects(ToyModel("T1", "A-T"))
    shifted = objects(ShiftModel("T1"))
    src, dst = (native, shifted) if from_native else (shifted, native)
    path = tmp_path / "source.pt"
    checkpoint.save_checkpoint(path, *src, checkpoint.ResumeState("A-T", 12))
    with pytest.raises(ValueError, match="variant or permutation"):
        checkpoint.load_checkpoint(path, *dst)


@pytest.mark.parametrize("target", [True, 0, 62, 245, 976, 978, 2443, 977.0])
def test_no_other_targets(tmp_path, target):
    with pytest.raises(ValueError, match="updates"):
        _run(_Control(), tmp_path, target, {})


def test_reject_native_precision_and_direct_escalation(tmp_path):
    hashes = {"train-977": "0" * 64, "train": "1" * 64}
    with pytest.raises(ValueError, match="shifted"):
        _run(ToyModel("T0", "A-T"), tmp_path, 977, hashes)
    with pytest.raises(ValueError, match="FP32"):
        _run(_Control().double(), tmp_path, 977, hashes)
    with pytest.raises(ValueError, match="checkpoint"):
        _run(_Control(), tmp_path, 2442, hashes)


def test_full_counters_and_smoke_logs(tmp_path, monkeypatch):
    # Exercise all schedule counters with prescribed gradients. Only step 978
    # needs a forward/backward pass on each side of the restart.
    sample = _case(0).sample
    calls = []

    def handcrafted(name, *, count):
        assert name == "train" and count in (7816, 19536)
        return (Case(str(i), sample, source=name, phase=name) for i in range(count))

    def fingerprint(hasher, case):
        hasher.update(int(case.case_id).to_bytes(4, "little"))

    def digest(count):
        return sha256(b"".join(i.to_bytes(4, "little") for i in range(count))).hexdigest()

    step = training._step

    def prescribed(batch, device, model, optimizer, scheduler):
        update = scheduler.last_epoch + 1
        assert optimizer.param_groups[0]["lr"] == budget.lr_for_update(update)
        if update == 978:
            calls.append(batch[0].case_id)
            return step(batch, device, model, optimizer, scheduler)
        model.scores.grad = torch.full_like(model.scores, 0.01)
        optimizer.step()
        scheduler.step()
        return 1.0, 0.16

    monkeypatch.setattr(at_shift, "iter_cases", handcrafted)
    monkeypatch.setattr(at_shift, "update_digest", fingerprint)
    monkeypatch.setattr(training, "_step", prescribed)
    hashes = {"train-977": digest(7816), "train": digest(19536)}
    model = _Control()
    short = _run(model, tmp_path, 977, hashes)
    assert [row["updates"] for row in short["smoke"]] == [62, 123, 245]
    assert set(tmp_path.iterdir()) == set(training.checkpoint_paths(tmp_path, 977))
    assert not calls
    final = _run(model, tmp_path, 2442, hashes)
    assert calls == ["7816", "7816"]
    assert final["restart"]["checkpoint_sha256"] == short["checkpoint_sha256"]
    assert final["restart"]["train_data_hash"] == digest(7824)
    assert final["restart"]["update"] == 978
    assert final["train_data_hash"] == hashes["train"]
    assert final["positions"] == 10_002_432


def test_interleaved_controls_exact_continuation(tmp_path, stream, monkeypatch):
    _, hashes = stream
    models = {name: _Control(name) for name in ("T0", "T1")}
    calls = {name: [] for name in models}
    step = training._step

    def trace(batch, device, model, optimizer, scheduler):
        calls[model.variant].append((scheduler.last_epoch, batch[0].case_id))
        return step(batch, device, model, optimizer, scheduler)

    monkeypatch.setattr(training, "_step", trace)
    for count in (1, 3):
        for name, model in models.items():
            directory = tmp_path / name
            model.eval()
            random.random()
            np.random.random()
            torch.rand(3)
            stats = _run(model, directory, count, hashes)
            path, record = training.checkpoint_paths(directory, count)
            assert stats == json.loads(record.read_text())
            assert stats["checkpoint_sha256"] == sha256(path.read_bytes()).hexdigest()
            assert stats["train_data_hash"] == hashes["train" if count == 3 else "train-977"]
            assert stats["step_978_parity"] is (True if count == 3 else None)
            assert stats["positions_per_s"] == count * 4096 / stats["wall_seconds"] > 0
            saved = torch.load(path, weights_only=True)
            assert saved["state"]["seed"] == stats["seed"] == 12
            assert saved["identity"] == ("A-T", name, "at-shift-v2")
            assert saved["cursor"] == stats["train_sequences"] == count * 8
            assert saved["scheduler"]["last_epoch"] == count
            assert saved["optimizer"]["state"][0]["step"].item() == count
            assert saved["optimizer"]["param_groups"][0]["lr"] == budget.lr_for_update(count + 1)
            assert model.training and torch.equal(model.scores, saved["model"]["scores"])
    for name in models:
        assert calls[name] == [(0, "hand-0"), (1, "hand-8"), (1, "hand-8"), (2, "hand-16")]
        with pytest.raises(ValueError, match="checkpoint"):
            _run(models[name], tmp_path / name, 3, hashes)


@pytest.mark.parametrize("failure", ["config", "model", "cap", "record", "payload", "restart"])
def test_mismatched_checkpoint_never_steps(tmp_path, stream, monkeypatch, failure):
    _, hashes = stream
    model = _Control()
    _run(model, tmp_path, 1, hashes)
    path, record = training.checkpoint_paths(tmp_path, 1)
    if failure == "record":
        metadata = json.loads(record.read_text())
        record.write_text(json.dumps(dict(metadata, train_sequences=0)))
    elif failure == "payload":
        path.write_bytes(b"damaged")
    elif failure == "cap":
        hashes["train"] = "0" * 64
    elif failure == "model":
        model = _Control("T1")
    elif failure == "restart":
        fit._live.clear()
    monkeypatch.setattr(training, "_step", lambda *a: pytest.fail("unexpected update"))
    with pytest.raises(ValueError, match="checkpoint|record"):
        _run(model, tmp_path, 3, hashes, config="changed" if failure == "config" else "fixed")


@pytest.mark.parametrize("failure", ["missing", "short", "prefix", "suffix", "phase"])
def test_stream_integrity(tmp_path, stream, failure):
    cases, hashes = stream
    model = _Control()
    continuing = failure in ("prefix", "suffix")
    if continuing:
        _run(model, tmp_path, 1, hashes)
    if failure == "missing":
        del cases[7:]
    elif failure == "phase":
        cases[0] = replace(cases[0], phase="validation", source="validation")
    else:
        index = -1 if failure == "suffix" else 0
        cases[index] = replace(cases[index], case_id="changed")
    target = 3 if continuing else 1
    with pytest.raises(ValueError, match="digest|batch|stream"):
        _run(model, tmp_path, target, hashes)
    assert not any(p.exists() for p in training.checkpoint_paths(tmp_path, target))


def test_restore_divergence_aborts_before_later_updates(tmp_path, stream, monkeypatch):
    _, hashes = stream
    model = _Control()
    _run(model, tmp_path, 1, hashes)
    load = fit.load_checkpoint

    def altered(payload, model, optimizer, scheduler):
        state = load(payload, model, optimizer, scheduler)
        optimizer.state[model.scores]["exp_avg"].add_(1)
        return state

    monkeypatch.setattr(fit, "load_checkpoint", altered)
    with pytest.raises(AssertionError):
        _run(model, tmp_path, 3, hashes)
    assert not any(p.exists() for p in training.checkpoint_paths(tmp_path, 3))


def test_budget_rechecked_after_batch_before_step(tmp_path, stream, monkeypatch):
    _, hashes = stream
    update = at_shift.update_digest
    consumed = 0

    def track(digest, case):
        nonlocal consumed
        update(digest, case)
        consumed += 1

    def check():
        if consumed == budget.BATCH_SEQUENCES:
            raise TimeoutError

    monkeypatch.setattr(at_shift, "update_digest", track)
    monkeypatch.setattr(training, "_step", lambda *a: pytest.fail("over-budget step"))
    with pytest.raises(TimeoutError):
        _run(_Control(), tmp_path, 1, hashes, check=check)
    assert not list(tmp_path.iterdir())


def test_budget_blocks_checkpoint_io(tmp_path, stream, monkeypatch):
    _, hashes = stream
    saved = False
    save = fit.save_checkpoint

    def serialize(*args):
        nonlocal saved
        save(*args)
        saved = True

    def check():
        if saved:
            raise TimeoutError

    monkeypatch.setattr(fit, "save_checkpoint", serialize)
    with pytest.raises(TimeoutError):
        _run(_Control(), tmp_path, 1, hashes, check=check)
    assert not list(tmp_path.iterdir())


def test_nonfinite_second_moment_not_committed(tmp_path, stream, monkeypatch):
    _, hashes = stream
    step = training._step

    def poison(batch, device, model, optimizer, scheduler):
        result = step(batch, device, model, optimizer, scheduler)
        optimizer.state[model.scores]["exp_avg_sq"].fill_(float("inf"))
        return result

    monkeypatch.setattr(training, "_step", poison)
    with pytest.raises(FloatingPointError, match="moments"):
        _run(_Control(), tmp_path, 1, hashes)
    assert not list(tmp_path.iterdir())
