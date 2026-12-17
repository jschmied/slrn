import pytest
import torch

from data.synthetic import QUERY, TIME, WRITE
from slrn.model import ToyModel
from slrn.scan_ref import scan
from slrn.spectral_state import make_memory


def event_batch(task):
    kind, key, value, lag = torch.zeros(4, 1, 512, dtype=torch.long)
    key[:, [224, 256, 384]] = TIME if task == "A-T" else 9
    kind[:, [224, 256]] = WRITE
    kind[:, 384] = QUERY
    value[:, 224], value[:, 256] = 45, 196
    if task == "A-T":
        lag[:, 384] = 128
    else:
        key[:, 224] = 7
    return kind, key, value, lag


@pytest.mark.parametrize("task", ["A-K", "A-T"])
@torch.no_grad()
def test_two_local_layers_have_radius_62(task):
    torch.manual_seed(11)
    model = ToyModel("T1", task).eval()
    kind, key, value, lag = event_batch(task)

    def query():
        return model(kind, key, value, lag)[0][0, 384]

    initial = query()
    value[0, 256] += 1
    kind[0, 385:] = WRITE
    torch.testing.assert_close(initial, query(), atol=1e-5, rtol=0)
    # A one-position change at the exact edge of the receptive field.
    kind[0, 321], value[0, 321] = WRITE, 12
    torch.testing.assert_close(initial, query(), atol=1e-5, rtol=0)
    kind[0, 322], value[0, 322] = WRITE, 12
    assert (initial - query()).abs().max() > 1e-5


@pytest.mark.parametrize("variant", ["T0", "D1-L", "M0", "L16-L"])
@torch.no_grad()
def test_future_and_query_value_cannot_leak(variant):
    torch.manual_seed(11)
    m = ToyModel(variant, "A-T").eval()
    kind, key, value, lag = event_batch("A-T")
    before, _ = m(kind, key, value, lag)
    kind[:, 385:] = WRITE
    value[:, 384:] = 222
    after, _ = m(kind, key, value, lag)
    torch.testing.assert_close(before[:, :385], after[:, :385], atol=1e-5, rtol=0)


@torch.no_grad()
def test_m0_far_swap_changes_answer_but_not_logits():
    torch.manual_seed(11)
    m = ToyModel("M0", "A-T").eval()
    kind, key, value, lag = event_batch("A-T")
    first = value[0, 384 - 128].item()
    logits, _ = m(kind, key, value, lag)
    value[:, [224, 256]] = value[:, [256, 224]]
    assert first != value[0, 384 - 128]
    swapped, _ = m(kind, key, value, lag)
    assert torch.equal(logits[0, 384], swapped[0, 384])


@torch.no_grad()
@pytest.mark.parametrize("variant,expected", [("M0", 0.0), ("M0-d", -0.007335919)])
def test_v011_coordinate_swap(variant, expected):
    m = make_memory(variant)
    writes = torch.zeros(2, 385, 16, 16)
    writes[:, 224, 9, 0] = torch.tensor([0.125, -0.125])
    writes[:, 256] = -writes[:, 224]
    valid = torch.ones(2, 385, dtype=torch.bool)
    states = scan(m.advance, m.initial(2), writes, valid, ~valid)
    if variant == "M0-d":
        assert m.a_row[9].item() == 0.9972960352897644
    torch.testing.assert_close(
        states[:, 384, 9, 0], torch.tensor([expected, -expected]), atol=1e-8, rtol=0
    )


@torch.no_grad()
def test_ak_cannot_use_an_oracle_lag():
    torch.manual_seed(11)
    model = ToyModel("D1", "A-K").eval()
    kind, key, value, lag = event_batch("A-K")
    initial, _ = model(kind, key, value, lag)
    lag[:, 384] = 128
    oracle, _ = model(kind, key, value, lag)
    assert torch.equal(oracle, initial)


@pytest.mark.parametrize(
    "task,variant",
    [("A-K", v) for v in ("A0", "D0", "D1", "M0", "M0-d")]
    + [("A-T", v) for v in ("D0-L", "D1-L", "L16-L")],
)
@torch.no_grad()
def test_memory_off_replays_both_blocks_from_start(task, variant):
    torch.manual_seed(11)
    model = ToyModel(variant, task).eval()
    kind, key, value, lag = event_batch(task)
    if task == "A-K":
        # The previous query could carry a memory read into block two's KV.
        kind[0, 380], key[0, 380] = QUERY, key[0, 224]
    fields = kind, key, value, lag
    traces = []
    off, cache = model(*fields, memory_off=True, traces=traces)
    active = []
    _, normal = model(*fields, traces=active)
    assert len(traces) == len(active) == 2
    for masked, original in zip(traces, active, strict=True):
        assert not masked.reads.any()
        assert original.reads[0, 384].any()
        assert torch.equal(masked.states, original.states)
    # Changing a far value must not affect the control, even through the earlier query.
    value[0, 256] += 1
    altered, _ = model(*fields, memory_off=True)
    torch.testing.assert_close(off[0, 384], altered[0, 384], atol=1e-5, rtol=0)
    # Local attention remains active.
    kind[0, 383], value[0, 383] = WRITE, 21
    local, _ = model(*fields, memory_off=True)
    assert (local[0, 384] - altered[0, 384]).abs().max() > 1e-5
    with pytest.raises(ValueError, match="fresh replay"):
        model(*fields, cache=normal, memory_off=True)
    with pytest.raises(ValueError, match="fresh replay"):
        model(*fields, cache=cache)
