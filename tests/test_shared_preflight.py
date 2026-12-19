"""CPU checks only. Replace both device measurement and optimizer updates."""

import json

import pytest
import torch

from slrn import shared_preflight as probe

v2 = probe.v2


def check():
    pass


@pytest.fixture
def cpu(monkeypatch):
    def measure(fn):
        return fn(), {"seconds": 0.5, "peak_allocated_bytes": 100, "peak_reserved_bytes": 128}

    def fixture_step(objects, batch, device, update, check):
        # Exercise the real in-memory checkpoint and RNG replay without a training step.
        model, opt, scheduler = objects
        assert device.type == "cpu" and scheduler.last_epoch == update - 1
        scheduler.last_epoch = update
        opt.param_groups[0]["lr"] = probe.budget.lr_for_update(update + 1)
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        return {"updates": update, "keys": [], "draw": torch.rand(1).item()}, None

    monkeypatch.setattr(v2, "_DEVICE", "cpu")
    monkeypatch.setattr(v2, "_measure", measure)
    monkeypatch.setattr(v2.cg_k_train, "_step", fixture_step)
    monkeypatch.setattr(v2.cg_k_train, "_batches", lambda *_: pytest.fail("training stream"))


def test_disposable_probe_and_accounting(tmp_path, cpu):
    report = probe.preflight(tmp_path, check)
    assert report["passed"], report.get("error")
    json.dumps(report, allow_nan=False)
    assert not list(tmp_path.iterdir())
    assert tuple(report["arms"]) == ("S32", "M0", "T0", "T1")
    assert (report["init_seed"], report["data_seed"]) == (61, 62)
    assert report["reserved_positions"] == 81920
    assert report["fitting_positions"] == 2 * 1220 * 4096
    assert report["max_total_positions"] == 10_076_160
    for name, row in report["arms"].items():
        assert row["variant"] == f"ak-shared-32x12-v1/{name}"
        assert 4 * 4096 + 1024 < row["fixture_positions"] <= 5 * 4096
        assert row["parity"]["gradients"] and row["parity"]["cache"]
        assert row["training"]["exact_resume"]
        assert row["training"]["seconds"] == row["eval_forward"]["seconds"] == 0.5
        for n in (245, 971, 1220):
            assert row["training"][f"projected_{n}_seconds"] == n / 2
    s, m = (report["arms"][name] for name in ("S32", "M0"))
    assert s["parity"]["recomputed_gradients"]
    assert s["eval_forward"]["state_bytes_per_block"] == [1536, 0]
    assert m["eval_forward"]["state_bytes_per_block"] == [1024, 1024]
    for row, weights, macs in ((s, 14336, 11648), (m, 24576, 16896)):
        parity = row["parity"]
        assert parity["explicit_sum"] and parity["isolated_identity"] and parity["causal_suffix"]
        assert parity["memory_weights"] == weights
        assert parity["write_macs"] == parity["query_macs"] == macs
        assert row["eval_forward"]["kv_and_position_bytes_per_block"] == [32 * 1032] * 2


def test_resume_divergence_stops_before_next_arm(tmp_path, cpu, monkeypatch):
    load = v2.load_checkpoint

    def corrupt(stream, model, opt, scheduler):
        result = load(stream, model, opt, scheduler)
        with torch.no_grad():
            model.memory.W_out.weight[0, 0].add_(0.001)
        return result

    monkeypatch.setattr(v2, "load_checkpoint", corrupt)
    report = probe.preflight(tmp_path, check)
    assert not report["passed"] and report["failed_arm"] == "S32" and report["error"]
    assert not report["arms"]


def test_rejects_repeated_projection(cpu, monkeypatch):
    model = probe.SharedModel("S32").eval()
    read = model.memory.read

    def twice(*args, **kwargs):
        read(*args, **kwargs)
        return read(*args, **kwargs)

    monkeypatch.setattr(model.memory, "read", twice)
    with pytest.raises(ValueError, match="projection work"):
        probe._matrix_checks(model, v2._Work(check))


def test_rejects_hidden_cache_storage(cpu):
    model = probe.SharedModel("S32").eval()
    fields, _ = v2._batch(0)
    with torch.no_grad():
        _, cache = model(**{k: v[:1, :40] for k, v in fields.items()})
    cache[0].state = torch.zeros(1, 2, 32, 12)[:, 0]
    with pytest.raises(ValueError, match="backing storage"):
        probe._resources(cache, 1, True)


def test_wrong_arm_order_rejected(tmp_path, cpu, monkeypatch):
    monkeypatch.setattr(probe, "ARMS", probe.ARMS[::-1])
    with pytest.raises(ValueError, match="budget"):
        probe.preflight(tmp_path, check)


def test_recomputed_reference_detects_one_detached_use(tmp_path, cpu, monkeypatch):
    original = probe.SharedModel

    def detached(name, check):
        model = original(name, check=check)

        def drop_gradient(module, args):
            shared = args[-2]
            writes, states, reads = shared
            return (*args[:-2], (writes, states, reads.detach()), args[-1])

        model.blocks[1].register_forward_pre_hook(drop_gradient)
        return model

    monkeypatch.setattr(probe, "SharedModel", detached)
    report = probe.preflight(tmp_path, check)
    assert not report["passed"] and report["failed_arm"] == "S32"
    assert "gradient mismatch" in report["error"]


def test_scan_work_counts_packed_padding_and_dense_levels():
    fields, _ = v2._batch(0)
    s, m = (probe._matrix_work(name, fields["kind"]) for name in ("S32", "M0"))
    assert s["scan_slots_per_sequence"] == 129
    assert s["scan_adds"] == 8 * 384 * (128 + 63 + 31 + 15 + 7 + 3 + 1)
    assert s["scan_multiplies"] == 0
    assert m["scan_slots_per_sequence"] == 512
    assert m["scan_adds"] == m["scan_multiplies"] == 8 * 512 * 1023
