"""Synthetic CPU parity and calibration fixtures. No study histories or clocks."""

from functools import partial

import pytest
import torch

from data.synthetic import _events
from slrn import cg_k_preflight as probe
from slrn import sweep_d0 as d0
from slrn.cg_k import CGMemory
from slrn.matrix_state import rmsnorm_fixed
from slrn.model import ToyModel
from slrn.sweep_config import NAMESPACE, SPECTRAL, Spec
from slrn.sweep_model import make
from slrn.train import digest

GAINS = {"gains": [128.0, 256.0], "fp32_bits": ["43000000", "43800000"]}


@pytest.fixture(autouse=True)
def cpu():
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        yield


@pytest.mark.parametrize("family", SPECTRAL)
def test_native_parameters_dense_serial_parity_and_cache(family):
    spec = Spec("Custom-D0", family)
    model = make(spec, calibration=GAINS)
    torch.default_generator.manual_seed(spec.seed)
    native = ToyModel("D0")
    probe._close(dict(model.named_parameters()), dict(native.named_parameters()))
    assert all(p.dtype == torch.float32 and p.requires_grad for p in model.parameters())
    assert (model.name, model.variant, model.task, model.permutation) == (
        spec.name,
        f"{NAMESPACE}/{spec.name}",
        "A-K",
        "P1",
    )
    assert model.read_gain_record_sha256 == digest(GAINS)
    cpu = d0.oracle(spec, calibration=GAINS)
    cpu.load_state_dict(model.state_dict(), strict=True)
    parity = probe._parity(model, cpu, probe._Work(lambda: None))
    assert parity["gradients"] and parity["memory_off"] and parity["cache"]


@pytest.mark.parametrize("family", SPECTRAL)
def test_tied_post_tanh_keys_hadamard_binding_and_gain(family):
    model = d0.normalized(Spec("Fixture", family), calibration=GAINS)
    sample = _events(9, {1: (32, 13)}, {8: 1}, "fixture")
    traces, keys = [], []
    model(**{k: v[None] for k, v in sample.public().items()}, traces=traces, key_traces=keys)
    assert not keys
    for i, block in enumerate(model.blocks):
        m, trace = block.memory, traces[i]
        k = rmsnorm_fixed(model.key.weight[32:33])
        v = rmsnorm_fixed(model.value.weight[13:14])
        if family == "d0_pair":
            c2 = CGMemory("C2-0")
            c2.load_state_dict(m.state_dict())
            unit = c2._key_factor(k)
        else:
            unit = torch.nn.functional.normalize(m.U_k2(m.U_k1(k)).tanh(), dim=-1)
        payload = m.U_v2(m.U_v1(v)).tanh() / 16
        probe._close(trace.writes[:, 1].flatten(1), unit * payload)
        matched = trace.states[:, 8].flatten(1) * unit
        gate = m.W_gate(torch.cat((k, k.new_zeros(1, 3)), -1)).softmax(-1)
        weighted = matched * gate.repeat_interleave(16, dim=-1)
        read = m.W_read_b(m.W_read_a(weighted)) * GAINS["gains"][i]
        probe._close(trace.reads[:, 8], read)
        assert not block.read_gain.requires_grad


@pytest.mark.parametrize("family,width", [("d0_l2", 256), ("d0_pair", 2)])
def test_zero_keys_have_constant_fallback(family, width):
    for build in (d0.normalized, d0.oracle):
        m = build(Spec("Zero", family), calibration=GAINS).blocks[0].memory
        k = torch.zeros(1, 256, requires_grad=True)
        unit = m._key_factor(k)
        expected = torch.zeros_like(k)
        expected[:, ::width] = 1
        probe._close(unit, expected)
        unit.sum().backward()
        probe._close(k.grad, torch.zeros_like(k))


@pytest.fixture
def synthetic(monkeypatch):
    # Present the public batch contract, but exercise ratios on one tiny fixture only.
    public = _events(512, {1: (3, 5)}, {10: 1}, "fixture").public()
    batches = [{k: v.expand(8, -1) for k, v in public.items()}] * 8
    original = d0.gain.load_record()
    monkeypatch.setattr(d0.pilot, "calibration_inputs", lambda: (batches, original["input_sha256"]))
    ratios = d0.pilot._ratios
    passes = []

    def fixture_ratios(model, inputs):
        assert inputs is batches and isinstance(model.head, torch.nn.Identity)
        assert not model.training and not torch.is_grad_enabled()
        assert torch.initial_seed() == 11
        passes.append([block.read_gain.item() for block in model.blocks])
        return ratios(model, [{k: v[:1, :12] for k, v in inputs[0].items()}])

    monkeypatch.setattr(d0.pilot, "_ratios", fixture_ratios)
    return passes


@pytest.mark.parametrize("family", [*SPECTRAL, "delta"])
def test_three_pass_calibration(synthetic, family):
    factory = None
    if family == "delta":
        factory = partial(make, Spec("Calibrated", family, beta=0.03, calibrated=True))
    elif family == "d0_pair":
        factory = partial(make, Spec("Pairs", family))
    before = torch.get_rng_state()
    record = d0.calibrate(lambda: None, family=family, factory=factory)
    assert torch.equal(before, torch.get_rng_state())
    assert record["family"] == family and record["positions"] == 3 * 64 * 512
    assert record["arm"] == {"delta": "Calibrated", "d0_pair": "Pairs"}.get(family, family)
    assert record["pilot_sha256"] == d0.gain.RECORD_SHA256
    assert record["m0"] == d0.gain.load_record()["m0"]
    first, second = record["gains"]
    assert synthetic == [[1, 1], [first, 1], [first, second]]
    assert record["fp32_bits"] == [d0.pilot.fp32_bits(x) for x in record["gains"]]
    assert record["replay"] == pytest.approx(record["m0"], rel=2e-5, abs=1e-8)


def test_rejects_bad_calibration(synthetic, monkeypatch):
    spec = Spec("Fixture", "d0_l2")
    with pytest.raises(ValueError, match="bits"):
        d0.normalized(spec, calibration=dict(GAINS, gains=[1.0, 1.0]))
    with pytest.raises(ValueError, match="calibration"):
        d0.normalized(spec, calibration=dict(GAINS, family="d0_pair"))
    monkeypatch.setattr(d0.pilot, "calibration_inputs", lambda: ([], "changed"))
    with pytest.raises(ValueError, match="inputs"):
        d0.calibrate()
    assert not synthetic


def test_rejects_changed_seed_and_failed_replay(synthetic, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(d0.pilot, "INIT_SEED", 21)
        with pytest.raises(ValueError, match="seeds"):
            d0.calibrate()
    assert not synthetic
    monkeypatch.setattr(d0.pilot, "_ratios", lambda *_: [1.0, 1.0])
    with pytest.raises(ValueError, match="replay"):
        d0.calibrate()


def test_calibration_reference_and_guard(synthetic):
    record = d0.calibrate()
    spec = Spec("Repeat", "d0_l2", seed=23)
    model = d0.normalized(spec, calibration=record)
    assert model.read_gain_record_sha256 == digest(record)
    with pytest.raises(ValueError, match="reference"):
        d0.oracle(spec, calibration=dict(record, m0=[1.0, 1.0]))

    def stop():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        d0.calibrate(stop)
    assert len(synthetic) == 3
