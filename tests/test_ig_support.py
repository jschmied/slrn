import numpy as np
import pytest
import torch

from slrn import ig_blind as blind
from slrn import ig_support as study
from slrn import ig_support_data as data


@pytest.fixture(scope="module")
def panels():
    return study.fixture(True, torch.device("cpu"))


def test_nested_queries_exactly_match_original_smoke(panels):
    training, nested, raw, digest = panels
    original, _ = blind.fixture(True, torch.device("cpu"))
    assert len(digest) == 64 and raw.shape == (4, 2, 4, 128, 4)
    assert torch.equal(training[1], original[1])
    assert torch.equal(training[2], original[2])
    assert torch.equal(nested["32"][0], original[0][-4:])
    for n in data.SIZES:
        batch = training if n == 128 else nested[str(n)]
        assert batch[2] is training[2]
        np.testing.assert_array_equal(batch[0][-4:].numpy(), data.augment(raw[:, :, :, :n]))
        np.testing.assert_array_equal(batch[0][-4:, :, :, :32].numpy(), raw[:, :, :, :32])


def test_only_generic_estimator_sees_tail(panels):
    _, _, raw, _ = panels
    changed = raw.copy()
    changed[0, 0, 1, 80:, 2] += 0.3
    for n in data.SIZES:
        a, b = [data.augment(rows[:, :, :, :n]) for rows in (raw, changed)]
        different = np.argwhere(np.any(a != b, axis=(3, 4)))
        assert different.tolist() == ([[0, 0, 1]] if n == 128 else [])
        assert np.array_equal(a[:, :, :, :32], b[:, :, :, :32])


def test_unpacked_and_degree_controls(panels):
    training, _, raw, _ = panels
    dev = training[2].numpy()
    assert study.unpacked_control(raw[:, :, :, :32], dev) == blind.unpacked_control(raw, dev)
    with pytest.raises(ValueError):
        data.regress(raw[0, 0, 0, :64], 10)
    assert data.regress(raw[0, 0, 0], 10).shape == (66, 2)
    assert study.unpacked_control(raw, dev, 10)["identity"]["shallow"] == [16, 16]


@pytest.mark.parametrize("name", study.cells.ARMS)
def test_frozen_interventions_preserve_writer_and_weights(panels, name):
    training, nested, _, _ = panels
    model = study.Model(name)
    snapshot = study.array_hash(model)
    base = model.bank(training[0][-4:, 0])
    for batch in nested.values():
        small = model.bank(batch[0][:, 0])
        assert torch.equal(base[:, :, 21:], small[:, :, 21:])
        assert not torch.equal(base[:, :, :21], small[:, :, :21])
        final = study.evaluate(model, batch, True)
        goal = study.public_goal_report(final, batch[2].numpy())
        assert all(final[v]["diagnostics"] == goal[v]["diagnostics"] for v in study.VIEWS)
        assert study.array_hash(model) == snapshot
