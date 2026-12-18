"""Shared synthetic CPU fixtures."""

from hashlib import sha256
from itertools import product

import pytest
import torch

from data import gain_audit, manifests, synthetic
from data.manifests import Case, fingerprint
from eval import decision, frozen
from slrn import budget, checkpoint, gain, train

torch.set_num_threads(1)


def _fixture(name, *, seed, phase, count):
    assert count == 1
    if phase == "train":
        for i in range(8):
            events = synthetic._events(8, {0: (i, i)}, {4: 0}, "near")
            yield Case(f"toy-train-{i}", events)
        return
    loads, splits = (
        (synthetic.LOADS, ("near", "far")) if phase == "validation" else manifests.AK_CELLS[name]
    )
    for n, split in product(loads, splits):
        lag = {"near": 8, "boundary1": 32, "boundary2": 64, "far": 128}[split]
        writes = {i: (i, i % 17) for i in range(n)}
        questions = {i + lag: i for i in range(n - min(n, 8), n)}
        events = synthetic._events(256, writes, questions, split)
        yield Case(manifests._id(seed, phase, name, n, split, 0), events)


@pytest.fixture
def tiny_screen(monkeypatch):
    """Run one update per arm and enforce separate seed roles on handcrafted data."""
    seeds = []

    def fixture(*args, **kwargs):
        assert kwargs["seed"] == seeds[1]
        return _fixture(*args, **kwargs)

    original_prepare = train.prepare

    def prepare(seed, device):
        assert seed == seeds[0]
        original_prepare(seed, device)

    monkeypatch.setattr(train, "prepare", prepare)
    monkeypatch.setattr(gain, "COUNT", 1)
    monkeypatch.setattr(budget, "SCREENING_UPDATES", 1)
    monkeypatch.setattr(decision, "SCREENING_UPDATES", 1)
    # Force the fixture past validation. No real control threshold is changed.
    monkeypatch.setattr(decision, "CONTROL_TARGET", 0.0)
    for module in (manifests, checkpoint, train):
        monkeypatch.setattr(module, "iter_cases", fixture)

    def fake_audit(seed, *, screen_audit_sha256=None):
        assert (screen_audit_sha256 is not None) == (seed == 42)
        assert seed == seeds[1]
        batch = next(checkpoint.ResumeState("A-K", seed).batches(1))
        records = {}
        for recipe in frozen.recipes("A-K", seed, 1):
            cases = list(_fixture(**recipe))
            key = "validation" if recipe["phase"] == "validation" else recipe["name"]
            records[key] = {
                "recipe": recipe,
                "histories": len(cases),
                "sha256": sha256(b"".join(map(fingerprint, cases))).hexdigest(),
            }
        return {
            "calibration_input_sha256": gain.load_record()["input_sha256"],
            "data_seed": seed,
            "manifests": records,
            "train_sha256": {"1": sha256(b"".join(map(fingerprint, batch))).hexdigest()},
        }

    monkeypatch.setattr(gain_audit, "audit", fake_audit)

    def select(init_seed, data_seed):
        seeds[:] = [init_seed, data_seed]
        return {"init_seed": init_seed, "data_seed": data_seed}

    return select
