"""CPU checks for the fixed fixture, device probe and one-shot dispatcher."""

import json
from types import SimpleNamespace

import pytest
import torch

from data import at_shift, manifests, synthetic
from eval import at_h2t_probe as probe
from slrn import at_h2t_preflight as runner
from slrn.at_h2t import CONFIGURATIONS


def test_synthetic_charge_and_offsets():
    fields = probe.parity_inputs()
    assert fields["kind"].shape == (12, 512)
    lags = fields["lag"][fields["kind"] == synthetic.QUERY]
    assert set(lags.tolist()) == set(probe.NEAR + probe.SEEN)
    batches = [probe.synthetic_batch(i) for i in range(10)]
    for batch in batches:
        assert tuple(c.sample.n_writes for c in batch) == synthetic.LOADS
        for c in batch:
            s = c.sample
            (q,) = s.queries
            assert s.split == "probe" and s.kind.shape == (512,)
            assert q.lag in probe.NEAR + probe.SEEN
            assert s.targets[q.position] == s.value[q.write_position]
            assert (s.targets != -100).sum() == 1
    config = probe.configuration(fields, batches)
    assert config["charged_train_positions"] == runner.CHARGE == 409600
    assert config["warm_updates"] == config["timed_updates"] == 5
    assert probe.configuration(fields, batches) == config
    fields["value"][0, 3] += 1
    assert probe.configuration(fields, batches)["inputs_sha256"] != config["inputs_sha256"]
    with pytest.raises(ValueError):
        probe.configuration(fields, batches[1:])


def test_compare_every_logit_and_query_winner():
    mask = torch.tensor([[False, True]])
    ref = torch.zeros(1, 2, 2)
    assert probe.compare(ref, ref, mask)["matched_queries"] == 1
    for pos, change in [(0, 1.01e-4), (0, float("nan")), (1, 1e-7)]:
        other = ref.clone()
        other[0, pos, 1] = change
        with pytest.raises(ValueError, match="parity"):
            probe.compare(ref, other, mask)
    with pytest.raises(ValueError):
        probe.compare(ref, ref.half(), mask)
    with pytest.raises(ValueError):
        probe.compare(ref, ref, ~torch.ones_like(mask))


def test_measure_splits_warmup_and_eval(monkeypatch):
    # Exercise the real model forward on CPU with mocked clocks and CUDA counters.
    batches = [probe.synthetic_batch(i) for i in range(10)]
    steps = []
    resets = []
    times = iter([1, 6, 7, 9, 10, 11])
    monkeypatch.setattr(probe, "time", SimpleNamespace(monotonic=lambda: next(times)))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: resets.append(len(steps)))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 10 * len(resets))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 30)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)

    def fake_step(objects, batch, device, check):
        assert objects[0].training and device.type == "cuda"
        assert isinstance(objects[1], torch.optim.AdamW)
        steps.append(batch)

    monkeypatch.setattr(probe.at_shift_training, "_step", fake_step)
    result = probe.measure(("T1", "P1"), batches, lambda: None)
    assert steps == batches and resets == [0, 10]
    train = result["training"]
    assert train["warm_seconds"] == 5 and train["seconds"] == 2
    assert train["positions_per_s"] == 5 * 4096 / 2
    assert train["peak"] == {"allocated_bytes": 10, "reserved_bytes": 30}
    forward = result["eval_forward"]
    assert forward["sequences_per_s"] == 32
    assert forward["kv_position_bytes_per_block"] == [33024, 33024]
    assert forward["peak"] == {"allocated_bytes": 20, "reserved_bytes": 30}


@pytest.fixture
def simulated(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected data stream")

    for module, name in [
        (synthetic, "generate_at"),
        (synthetic, "generate_spacing"),
        (manifests, "iter_cases"),
        (at_shift, "iter_cases"),
    ]:
        monkeypatch.setattr(module, name, forbidden)
    monkeypatch.setattr(probe, "source", lambda: "a" * 40)
    monkeypatch.setattr(probe, "prepare", lambda *args: None)
    monkeypatch.setattr(probe.gc, "collect", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    calls = []

    def parity(identity, fields, check):
        calls.append(("parity", identity))
        return {"matched_queries": 12, "max_abs": 0.0}

    def measure(identity, batches, check):
        calls.append(("measure", identity))
        peak = {"allocated_bytes": 1, "reserved_bytes": 2}
        return {
            "training": {"peak": peak, "positions_per_s": 10, "seconds": 1},
            "eval_forward": {"peak": peak, "sequences_per_s": 5, "seconds": 1},
        }

    monkeypatch.setattr(probe, "parity", parity)
    monkeypatch.setattr(probe, "measure", measure)
    return calls


def test_worker_stops_before_training_on_last_miss(simulated, monkeypatch, tmp_path):
    original = probe.parity

    def miss(identity, fields, check):
        if identity == CONFIGURATIONS[-1]:
            raise ValueError("parity miss")
        return original(identity, fields, check)

    monkeypatch.setattr(probe, "parity", miss)
    with pytest.raises(ValueError, match="parity miss"):
        probe.probe(tmp_path, float("inf"), {"charged_train_positions": runner.CHARGE})
    assert len(simulated) == 9 and all(k == "parity" for k, _ in simulated)
    assert not (tmp_path / "candidate.json").exists()
    assert len(json.loads((tmp_path / "progress.json").read_text())["rows"]) == 9


@pytest.mark.parametrize("mode", ["ok", "hang", "exit", "short", "late"])
def test_dispatch(simulated, monkeypatch, tmp_path, mode):
    root = tmp_path / "run"
    args = SimpleNamespace(root=root, dispatcher_id="test", remaining_seconds=200)
    clock = [100]
    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    class Process:
        exitcode = None

        def __init__(self, target, args):
            self.target, self.args = target, args

        def start(self):
            assert (root / "attempt.json").exists()
            if mode == "hang":
                return
            if mode == "exit":
                self.exitcode = 1
                return
            # The mock parent clock has a different origin than the worker clock.
            output, deadline, attempt = self.args
            assert deadline == 208
            self.target(output, float("inf"), attempt)
            if mode == "short":
                path = root / "candidate.json"
                doc = json.loads(path.read_text())
                doc["rows"].pop()
                path.write_text(json.dumps(doc))
            if mode == "late":
                clock[0] = 211
            self.exitcode = 0

        def join(self, timeout):
            assert 0 <= timeout <= 109

        def is_alive(self):
            return self.exitcode is None

        def kill(self):
            self.exitcode = -9

    monkeypatch.setattr(
        runner.multiprocessing, "get_context", lambda _: SimpleNamespace(Process=Process)
    )
    if mode == "ok":
        runner.dispatch(args)
        result = json.loads((root / "report.json").read_bytes())
        assert result["commit"] == "a" * 40 and result["passed"] is True
        assert simulated == [
            (stage, key) for stage in ("parity", "measure") for key in CONFIGURATIONS
        ]
        result["config"]["seed"] += 1
        with pytest.raises(ValueError):
            runner.verify(result, result["attempt"])
    else:
        exc = {
            "hang": TimeoutError,
            "late": TimeoutError,
            "exit": RuntimeError,
            "short": ValueError,
        }
        with pytest.raises(exc[mode]):
            runner.dispatch(args)
        assert not (root / "report.json").exists()
        interrupted = json.loads((root / "interrupted.json").read_bytes())
        if mode == "hang":
            assert interrupted["exit"] == -9
    with pytest.raises(FileExistsError):
        runner.dispatch(args)


def test_fixed_cap():
    for value in (float("nan"), float("inf"), -1, 0, 10, 12):
        with pytest.raises(ValueError):
            runner.allowance(value)
    assert runner.allowance(999) == runner.allowance(120) == 110
    assert runner.allowance(45) == 35
