"""Fixed CPU events and in-memory restart for calibrated 32x16 Delta."""

from types import SimpleNamespace

import pytest
import torch
from test_cg_k_preflight import cpu as cpu_fixture  # noqa: F401
from test_delta_model import _batch

from data.synthetic import WRITE, _events
from eval.state_memory import cache_bytes
from slrn import cg_k_preflight as probe
from slrn import sweep_preflight
from slrn.matrix_state import rmsnorm_fixed
from slrn.sweep_config import Spec
from slrn.sweep_model import make
from slrn.train import digest

SPEC = Spec("Delta-wide", "delta", key_dim=32, value_dim=16, beta=0.1, calibrated=True)
GAINS = {"family": "delta", "gains": [8.0, 16.0], "fp32_bits": ["41000000", "41800000"]}


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(SPEC.seed)
        yield


@torch.no_grad()
def test_native_wide_projections_and_corrected_read():
    model = make(SPEC, calibration=GAINS)
    rng = torch.get_rng_state()
    torch.default_generator.manual_seed(SPEC.seed)
    native = make(Spec("M0-32x16", "matrix", key_dim=32, value_dim=16))
    assert torch.equal(rng, torch.get_rng_state())
    weights = {k: v for k, v in model.named_parameters() if ".W_beta." not in k}
    probe._close(weights, dict(native.named_parameters()))
    sample = _events(6, {0: (9, 7), 3: (9, 42)}, {2: 0, 5: 3}, "fixture")
    traces = []
    _, cache = model(**{k: v[None] for k, v in sample.public().items()}, traces=traces)
    assert cache_bytes(cache, 1)[0] == [2048, 2048]
    for block, tr, gain in zip(model.blocks, traces, GAINS["gains"], strict=True):
        m = block.memory
        assert tr.writes.shape == tr.states.shape == (1, 6, 32, 16)
        assert not m.W_beta.weight.count_nonzero()
        assert m.W_beta.bias.sigmoid().item() == pytest.approx(0.1)
        v, w = m.W_value(rmsnorm_fixed(model.value.weight[[7, 42]])).tanh() / 4
        first = 0.1 * v
        second = first + 0.1 * (w - first)
        expected = m.W_out(torch.stack([first, second])) * gain
        torch.testing.assert_close(tr.reads[0, [2, 5]], expected)


@torch.no_grad()
def test_ragged_writes_and_serial_continuation():
    model = make(SPEC, calibration=GAINS)
    oracle = sweep_preflight._oracle(SPEC, GAINS)
    assert oracle.read_gain_record_sha256 == model.read_gain_record_sha256 == digest(GAINS)
    oracle.load_state_dict(model.state_dict(), strict=True)
    fields = _batch()
    valid = torch.ones_like(fields["kind"], dtype=torch.bool)
    reset = torch.zeros_like(valid)
    valid[0, 1] = False
    reset[0, [1, 7]] = True
    reset[1, 8] = True
    fields.update(valid=valid, reset=reset)
    projected = []
    for block in model.blocks:
        block.memory.W_beta.register_forward_hook(lambda m, args, out: projected.append(out.shape))
    traces = []
    full = model(**fields, traces=traces)
    count = int((valid & (fields["kind"] == WRITE)).sum())
    assert projected == [(count, 1)] * 2
    for trace in traces:
        assert torch.equal(trace.states[0, 7], trace.writes[0, 7])
        assert not trace.states[1, 8:].count_nonzero()
    probe._compare(full, oracle(**fields))
    for net in (oracle, model):
        parts, cache = [], None
        for span in (slice(2), slice(2, 7), slice(7, None)):
            output, cache = net(**{k: v[:, span] for k, v in fields.items()}, cache=cache)
            parts.append(output)
        probe._compare((torch.cat(parts, 1), cache), full)


@pytest.mark.usefixtures("cpu_fixture")
def test_wide_preflight_parity_and_exact_restart():
    def factory(name, *, check):
        assert name == SPEC.name
        return make(SPEC, calibration=GAINS, check=check)

    def batch(offset):
        samples = [
            _events(32, {0: (i, 1), 2: (i + 1, 7)}, {4: 2, 31: 0}, "fixture")
            for i in range(offset, offset + 8)
        ]
        fields = {k: torch.stack([x.public()[k] for x in samples]) for k in samples[0].public()}
        return fields, torch.stack([x.targets for x in samples])

    plan = SimpleNamespace(model=factory, data_seed=22, milestones=(SPEC.updates,))
    report = sweep_preflight._arm(
        SPEC.name,
        torch.device("cpu"),
        (batch(1), batch(20)),
        lambda: None,
        plan,
        spec=SPEC,
        calibration=GAINS,
    )
    assert report["parameters_trainable"] == 2_919_682
    assert report["eval_forward"]["state_bytes_per_block"] == [2048, 2048]
    assert report["parity"]["gradients"] and report["parity"]["memory_off"]
    assert report["training"]["exact_resume"]
