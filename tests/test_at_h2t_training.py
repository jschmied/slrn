"""Hand-built CPU cases and simulated counters only. No forward or optimizer step."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest
import torch

from data.manifests import Case, fingerprint
from data.synthetic import TIME, _events
from slrn import at_h2t_training as trainer
from slrn import budget, training
from slrn.at_h2t import NAMESPACE, H2TModel


class _FixtureModel(H2TModel):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.task, self.family, self.permutation = "A-T", "D1-L", "P2"
        self.variant = f"{NAMESPACE}/{self.family}"
        self.weight = torch.nn.Parameter(torch.ones(()))


@pytest.fixture
def inputs(monkeypatch, tmp_path):
    monkeypatch.setattr(budget, "SCREENING_UPDATES", 2)
    monkeypatch.setattr(trainer, "_SMOKE", (1,))
    cases = []
    for i in range(16):
        sample = _events(512, {376: (TIME, i)}, {384: 376}, "near", (8,))
        cases.append(Case(f"fixture-{i}", sample, source="train", phase="train"))
    binding = {
        "train_sha256": sha256(b"".join(map(fingerprint, cases))).hexdigest(),
        "commit": "a" * 40,
        "manifest_sha256": "b" * 64,
        "config_sha256": "c" * 64,
        "attempt_sha256": "d" * 64,
        "namespace": NAMESPACE,
        "seed": 13,
        "family": "D1-L",
        "permutation": "P2",
    }
    return _FixtureModel().eval(), cases, tmp_path, binding


@pytest.fixture
def batches(monkeypatch):
    seen = []

    def simulate(batch, device, model, optimizer, scheduler):
        assert device.type == "cpu" and model.training
        assert isinstance(optimizer, torch.optim.AdamW)
        group = optimizer.param_groups[0]
        assert group["weight_decay"] == 0.1 and group["foreach"] is False
        assert group["initial_lr"] == 0.0003
        assert scheduler.last_epoch == len(seen)
        seen.append([case.case_id for case in batch])
        scheduler.last_epoch += 1
        optimizer.state[model.weight] = {
            "step": torch.tensor(float(len(seen))),
            "exp_avg": torch.zeros(()),
            "exp_avg_sq": torch.zeros(()),
        }
        return 3.0 - len(seen), 0.5 * len(seen)

    monkeypatch.setattr(training, "_step", simulate)
    return seen


def test_fixed_budget_and_smoke_boundaries():
    assert budget.SCREENING_UPDATES == 977
    assert (budget.BATCH_SEQUENCES, budget.SEQUENCE_LENGTH) == (8, 512)
    assert trainer._SMOKE == (62, 123, 245)


def test_one_final_checkpoint_and_record(inputs, batches):
    model, cases, root, binding = inputs
    record = trainer.fit(*inputs, lambda: None)
    assert batches == [[case.case_id for case in cases[i : i + 8]] for i in (0, 8)]
    assert {p.name for p in root.iterdir()} == {"checkpoint.pt", "training.json"}
    path = root / "checkpoint.pt"
    assert record == json.loads((root / "training.json").read_text())
    assert record["checkpoint_sha256"] == sha256(path.read_bytes()).hexdigest()
    saved = torch.load(path, weights_only=True, map_location="cpu")
    assert saved["identity"] == ("A-T", "at-h2t-v1/D1-L", "P2")
    assert saved["binding"] == record["binding"] == binding
    assert record["train_sha256"] == binding["train_sha256"]
    assert saved["updates"] == record["updates"] == saved["scheduler"]["last_epoch"] == 2
    assert saved["optimizer"]["state"][0]["step"].item() == 2
    assert torch.equal(saved["model"]["weight"], model.weight)
    assert saved["cursor"] == record["cursor"] == record["train_sequences"] == 16
    assert saved["positions"] == record["positions"] == 8192
    assert record["train_queries"] == 16
    assert record["positions_per_s"] == 8192 / record["seconds"] > 0
    assert record["queries_per_s"] == 16 / record["seconds"]
    assert record["peak"] == {"allocated_bytes": None, "reserved_bytes": None}
    assert record["smoke"] == [{"updates": 1, "loss": 2.0, "grad_norm": 0.5}]
    assert record["max_grad_norm"] == record["final_loss"] == 1.0
    with pytest.raises(ValueError, match="already exists"):
        trainer.fit(*inputs, lambda: None)
    assert len(batches) == 2


@pytest.mark.parametrize(
    "error",
    [
        "short",
        "extra",
        "stream",
        "manifest_sha256",
        "commit",
        "config_sha256",
        "family",
        "train_sha256",
        "seed",
        "permutation",
        "fp64",
    ],
)
def test_invalid_inputs_stop_before_step(inputs, batches, error):
    model, cases, root, binding = inputs
    if error == "short":
        cases.pop()
    elif error == "extra":
        cases.append(cases[0])
    elif error == "stream":
        cases[0] = replace(cases[0], source="validation", phase="validation")
    elif error in ("manifest_sha256", "commit", "config_sha256", "family", "train_sha256"):
        del binding[error]
    elif error == "seed":
        binding["seed"] = 12
    elif error == "permutation":
        binding["permutation"] = "P1"
    else:
        model.double()
    with pytest.raises(ValueError):
        trainer.fit(*inputs, lambda: None)
    assert not batches and not list(root.iterdir())


def test_ordered_digest_checked_before_last_step(inputs, batches):
    _, cases, root, _ = inputs
    cases[-2], cases[-1] = cases[-1], cases[-2]
    with pytest.raises(ValueError, match="digest mismatch"):
        trainer.fit(*inputs, lambda: None)
    assert len(batches) == 1 and not list(root.iterdir())


@pytest.mark.parametrize("failure", ["moments", "counter"])
def test_reject_invalid_optimizer_state(inputs, batches, monkeypatch, failure):
    simulate = training._step

    def corrupt(batch, device, model, optimizer, scheduler):
        result = simulate(batch, device, model, optimizer, scheduler)
        slot = optimizer.state[model.weight]
        if failure == "moments":
            slot["exp_avg_sq"].fill_(float("inf"))
        else:
            slot["step"].zero_()
        return result

    monkeypatch.setattr(training, "_step", corrupt)
    with pytest.raises((FloatingPointError, ValueError), match="moments|step count"):
        trainer.fit(*inputs, lambda: None)
    assert not list(inputs[2].iterdir())


def test_budget_checked_after_digest_before_step(inputs, batches, monkeypatch):
    update = trainer.at_h2t.update_digest
    consumed = 0

    def track(digest, case):
        nonlocal consumed
        update(digest, case)
        consumed += 1

    def check():
        if consumed == 8:
            raise TimeoutError

    monkeypatch.setattr(trainer.at_h2t, "update_digest", track)
    with pytest.raises(TimeoutError):
        trainer.fit(*inputs, check)
    assert not batches and not list(inputs[2].iterdir())


def test_corrupt_checkpoint_keeps_partial_evidence(inputs, batches, monkeypatch):
    monkeypatch.setattr(training, "_checksum", lambda path: "0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        trainer.fit(*inputs, lambda: None)
    assert {p.name for p in inputs[2].iterdir()} == {"checkpoint.pt"}


@pytest.mark.parametrize("end", [1.0, float("nan")])
def test_invalid_timing_stops_before_save(inputs, batches, monkeypatch, end):
    times = iter((1.0, end))
    monkeypatch.setattr(trainer, "perf_counter", lambda: next(times))
    with pytest.raises(ValueError, match="training time"):
        trainer.fit(*inputs, lambda: None)
    assert not list(inputs[2].iterdir())


def test_overrun_during_serialization_stops_before_write(inputs, batches, monkeypatch):
    save = torch.save
    serialized = False

    def serialize(payload, buffer):
        nonlocal serialized
        save(payload, buffer)
        serialized = True

    def check():
        if serialized:
            raise TimeoutError

    monkeypatch.setattr(torch, "save", serialize)
    with pytest.raises(TimeoutError):
        trainer.fit(*inputs, check)
    assert not list(inputs[2].iterdir())
