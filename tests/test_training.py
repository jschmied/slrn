"""One-thread CPU training with real toy batches and AdamW updates."""

import json
import os
import random
from hashlib import sha256

import numpy as np
import pytest
import torch

from data.manifests import fingerprint, manifest
from slrn import budget, training
from slrn.checkpoint import ResumeState
from slrn.model import ToyModel
from slrn.training import checkpoint_paths, train


@pytest.fixture(autouse=True)
def seeded():
    before = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        random.seed(11)
        np.random.seed(11)
        torch.default_generator.manual_seed(11)
        yield
    finally:
        random.setstate(before[0])
        np.random.set_state(before[1])
        torch.set_rng_state(before[2])


def _run(model, directory, updates):
    return train(model, directory, seed=11, updates=updates, config_hash="fixed")


def _equal(left, right):
    torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_tiny_training_and_completed_target(tmp_path):
    model = ToyModel("T1").eval()
    before = model.key.weight.detach().clone()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        stats = _run(model, tmp_path, 2)
    assert model.training and not torch.equal(before, model.key.weight)
    assert json.loads(json.dumps(stats, allow_nan=False)) == stats
    assert stats["updates"] == stats["effective_updates"] == 2
    assert stats["positions"] == 8192
    assert stats["train_sequences"] == 16
    assert stats["train_queries"] == 94
    assert stats["peak_allocated_bytes"] is None
    assert stats["positions_per_s"] == 8192 / stats["wall_seconds"] > 0
    assert stats["queries_per_s"] == 94 / stats["wall_seconds"]
    assert stats["max_grad_norm"] > budget.GRAD_CLIP
    grad = torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None])
    assert grad.norm().item() == pytest.approx(budget.GRAD_CLIP, abs=1e-5)
    expected = manifest("A-K", seed=11, phase="train", count=1)
    assert stats["train_data_hash"] == expected["sha256"]
    assert stats["counts_per_bin"] == {
        name: {"sequences": 1, "queries": cell["queries"], "updates": 1, "effective_updates": 1 / 8}
        for name, cell in expected["cells"].items()
    }

    fresh = ToyModel("T1")
    assert _run(fresh, tmp_path, 2) == stats
    _equal(fresh.state_dict(), model.state_dict())
    with pytest.raises(ValueError, match="config_hash"):
        train(fresh, tmp_path, seed=11, updates=3, config_hash="changed")
    with pytest.raises(ValueError, match="seed"):
        train(fresh, tmp_path, seed=23, updates=3, config_hash="fixed")


def _inject_976(model, directory):
    # Populate every Adam moment with a real forward/backward. Advance the
    # counters and use the exact stream prefix without 975 more model steps.
    _run(model, directory, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=budget.PEAK_LR)
    scheduler = budget.make_scheduler(opt)
    state, stats = training._restore(
        directory, model, opt, scheduler, ResumeState("A-T", 11, 1), "fixed"
    )
    for slot in opt.state.values():
        slot["step"].fill_(976)
    opt.zero_grad(set_to_none=True)
    for _ in range(975):
        opt.step()  # No gradients, so the populated moments stay intact.
        scheduler.step()
    digest = sha256()
    for i, batch in enumerate(ResumeState("A-T", 11).batches(976)):
        for case in batch:
            digest.update(fingerprint(case))
        if i:
            training._count(batch, stats)
    boundary = ResumeState(state.task, state.seed, 976)
    stats.update(
        updates=976,
        effective_updates=976,
        positions=boundary.positions,
        train_sequences=boundary.cursor,
        train_data_hash=digest.hexdigest(),
    )
    training._save(directory, model, opt, scheduler, boundary, stats)


def test_real_update_978_matches_uninterrupted(tmp_path):
    model = ToyModel("T0", "A-T")
    if os.getenv("SLRN_FULL_RESUME") != "1":
        _inject_976(model, tmp_path)
    expected = _run(model, tmp_path, 978)
    final, record = checkpoint_paths(tmp_path, 978)
    saved = torch.load(final, weights_only=True)
    assert saved["scheduler"]["last_epoch"] == 978
    assert saved["optimizer"]["param_groups"][0]["lr"] == budget.PEAK_LR
    assert all(s["step"].item() == 978 for s in saved["optimizer"]["state"].values())
    assert expected["train_queries"] == 978 * 8
    assert sum(c["effective_updates"] for c in expected["counts_per_bin"].values()) == 978

    # Leave only the screening milestone and earlier checkpoints for auto-resume.
    final.unlink()
    record.unlink()
    assert all(p.exists() for p in checkpoint_paths(tmp_path, 977))
    random.random()
    np.random.random()
    fresh = ToyModel("T0", "A-T")
    forwards = []
    fresh.register_forward_pre_hook(lambda module, args: forwards.append(1))
    actual = _run(fresh, tmp_path, 978)
    assert len(forwards) == 1
    resumed = torch.load(final, weights_only=True)
    for key in ("model", "torch_rng", "cuda_rng"):
        _equal(resumed.pop(key), saved.pop(key))
    _equal(resumed["optimizer"].pop("state"), saved["optimizer"].pop("state"))
    assert resumed == saved
    _equal(fresh.state_dict(), model.state_dict())
    timing = {"wall_seconds", "positions_per_s", "queries_per_s"}
    assert {k: v for k, v in actual.items() if k not in timing} == {
        k: v for k, v in expected.items() if k not in timing
    }


def test_damaged_latest_replays_from_previous(tmp_path, monkeypatch):
    monkeypatch.setattr(budget, "CHECKPOINT_UPDATES", (1,))
    model = ToyModel("T1", "A-T")
    expected = _run(model, tmp_path, 2)
    path, _ = checkpoint_paths(tmp_path, 2)
    path.write_bytes(b"truncated")
    fresh = ToyModel("T1", "A-T")
    with pytest.warns(UserWarning, match="checksum"):
        actual = _run(fresh, tmp_path, 2)
    _equal(fresh.state_dict(), model.state_dict())
    assert actual["final_loss"] == expected["final_loss"]
    assert actual["train_data_hash"] == expected["train_data_hash"]


def test_interrupted_save_leaves_previous_checkpoint(tmp_path, monkeypatch):
    model = ToyModel("T1")
    previous = _run(model, tmp_path, 1)

    def interrupted(path, *args):
        path.write_bytes(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(training, "save_checkpoint", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        _run(model, tmp_path, 2)
    assert set(tmp_path.iterdir()) == set(checkpoint_paths(tmp_path, 1))
    assert _run(model, tmp_path, 1) == previous


@pytest.mark.parametrize("failure", ["loss", "gradient", "weights"])
def test_nonfinite_never_committed(tmp_path, monkeypatch, failure):
    model = ToyModel("T1")
    if failure == "loss":
        model.head.register_forward_hook(lambda m, args, output: output * float("nan"))
    elif failure == "gradient":
        model.key.weight.register_hook(lambda grad: grad.fill_(float("nan")))
    else:
        step = torch.optim.AdamW.step

        def poison(optimizer):
            step(optimizer)
            with torch.no_grad():
                model.key.weight[0, 0] = float("nan")

        monkeypatch.setattr(torch.optim.AdamW, "step", poison)
    with pytest.raises(FloatingPointError, match=failure):
        _run(model, tmp_path, 1)
    assert not list(tmp_path.iterdir())
