"""CPU replay fixtures with prescribed gradients. No forward pass or loss."""

import random
from copy import deepcopy
from io import BytesIO

import numpy as np
import pytest
import torch

from slrn import budget
from slrn.checkpoint import ResumeState, load_checkpoint, save_checkpoint


def test_full_update_budgets():
    assert (budget.BATCH_SEQUENCES, budget.SEQUENCE_LENGTH, budget.BATCH_POSITIONS) == (
        8,
        512,
        4096,
    )
    assert budget.CHECKPOINT_UPDATES == (62, 123, 245, 977, 2442)
    assert (budget.SMOKE_UPDATES, budget.SCREENING_UPDATES, budget.ESCALATION_UPDATES) == (
        245,
        977,
        2442,
    )
    assert (budget.SMOKE_POSITIONS, budget.SCREENING_POSITIONS, budget.ESCALATION_POSITIONS) == (
        1_003_520,
        4_001_792,
        10_002_432,
    )
    points = [ResumeState("A-T", 11, n) for n in budget.CHECKPOINT_UPDATES]
    assert [s.positions for s in points] == [253_952, 503_808, 1_003_520, 4_001_792, 10_002_432]
    assert [s.cursor for s in points] == [496, 984, 1960, 7816, 19536]
    assert [s.positions * (7 + 10) for s in points[-2:]] == [68_030_464, 170_041_344]


def test_fixed_schedule():
    assert budget.WARMUP_UPDATES == 122
    for update in range(1, 2443):
        assert budget.lr_for_update(update) == 0.0003 * (min(update, 122) / 122)
    for invalid in (0, 1.5, 2443):
        with pytest.raises(ValueError):
            budget.lr_for_update(invalid)


def test_manifest_batches_end_on_full_updates():
    first = ResumeState("A-K", 11)
    batches = list(first.batches(3))
    assert [len(batch) for batch in batches] == [8, 8, 8]
    (resumed,) = ResumeState("A-K", 11, 2).batches(3)
    assert [c.case_id for c in resumed] == [c.case_id for c in batches[-1]]
    assert not list(ResumeState("A-T", 11, 2442).batches(2442))
    for invalid in (-1, 0.5, 2443):
        with pytest.raises(ValueError):
            first.batches(invalid)


@pytest.fixture
def seeded_rng():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    try:
        random.seed(11)
        np.random.seed(11)
        torch.default_generator.manual_seed(11)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)


def _objects():
    params = torch.nn.ParameterList([torch.tensor([0.75, -0.5, 0.25])])
    opt = torch.optim.AdamW(params, lr=budget.PEAK_LR, weight_decay=budget.WEIGHT_DECAY)
    return params, opt, budget.make_scheduler(opt)


def _step(params, opt, scheduler, update):
    lr = opt.param_groups[0]["lr"]
    assert scheduler.last_epoch == update - 1
    assert lr == budget.lr_for_update(update)
    params[0].grad = torch.tensor([0.125, -0.25, 0.5])
    if update == 978:
        params[0].grad.mul_(4)  # exercise clipping at the resume boundary
    norm = torch.nn.utils.clip_grad_norm_(params, budget.GRAD_CLIP, error_if_nonfinite=True)
    if update == 978:
        assert norm > budget.GRAD_CLIP
        assert params[0].grad.norm().item() == pytest.approx(budget.GRAD_CLIP, abs=1e-6)
    opt.step()
    scheduler.step()
    opt.zero_grad(set_to_none=True)
    return lr


def _draw():
    return random.random(), np.random.random(), torch.rand(3)


def _assert_equal(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_resume_update_978(seeded_rng):
    params, opt, scheduler = _objects()
    stream = ResumeState("A-T", 11).batches(978)
    for update in range(1, 978):
        assert len(next(stream)) == 8
        _step(params, opt, scheduler, update)

    # Advance all three streams before saving, so reseeding cannot pass.
    _draw()
    boundary = ResumeState("A-T", 11, 977)
    checkpoint = BytesIO()
    save_checkpoint(checkpoint, params, opt, scheduler, boundary)
    before = deepcopy((params.state_dict(), opt.state_dict(), scheduler.state_dict()))

    expected_ids = [case.case_id for case in next(stream)]
    expected_draw = _draw()
    expected_lr = _step(params, opt, scheduler, 978)

    fresh, restored_opt, restored_scheduler = _objects()
    _draw()
    checkpoint.seek(0)
    state = load_checkpoint(checkpoint, fresh, restored_opt, restored_scheduler)
    assert state == boundary and state.cursor == 7816
    _assert_equal(fresh.state_dict(), before[0])
    _assert_equal(restored_opt.state_dict(), before[1])
    assert restored_scheduler.state_dict() == before[2]

    (batch,) = state.batches(978)
    assert [case.case_id for case in batch] == expected_ids
    _assert_equal(_draw(), expected_draw)
    assert _step(fresh, restored_opt, restored_scheduler, 978) == expected_lr == 3e-4
    assert restored_scheduler.last_epoch == 978
    assert restored_scheduler.state_dict() == scheduler.state_dict()
    assert restored_opt.state[fresh[0]]["step"].item() == 978
    for key in ("exp_avg", "exp_avg_sq"):
        _assert_equal(restored_opt.state[fresh[0]][key], opt.state[params[0]][key])
    _assert_equal(fresh[0], params[0])


def test_checkpoint_rejects_mismatched_progress():
    with pytest.raises(ValueError, match="scheduler"):
        save_checkpoint(BytesIO(), *_objects(), ResumeState("A-K", 11, 1))


def test_reject_partial_batch_cursor():
    checkpoint = BytesIO()
    save_checkpoint(checkpoint, *_objects(), ResumeState("A-K", 11))
    checkpoint.seek(0)
    saved = torch.load(checkpoint, weights_only=True)
    saved["cursor"] += 1
    damaged = BytesIO()
    torch.save(saved, damaged)
    damaged.seek(0)
    with pytest.raises(ValueError, match="cursor"):
        load_checkpoint(damaged, *_objects())


def test_direct_resume_rejects_different_fixed_basis():
    from slrn.model import ToyModel

    def objects(permutation):
        model = ToyModel("D1-L", "A-T", permutation)
        opt = torch.optim.AdamW(model.parameters(), lr=budget.PEAK_LR)
        return model, opt, budget.make_scheduler(opt)

    checkpoint = BytesIO()
    save_checkpoint(checkpoint, *objects("P1"), ResumeState("A-T", 11))
    checkpoint.seek(0)
    with pytest.raises(ValueError, match="permutation"):
        load_checkpoint(checkpoint, *objects("P2"))


def test_cuda_rng_roundtrip_and_device_count_on_cpu(monkeypatch):
    objects = _objects()
    checkpoint = BytesIO()
    states = [torch.tensor([i, 42], dtype=torch.uint8) for i in range(2)]
    restored = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: states)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", restored.extend)
    save_checkpoint(checkpoint, *objects, ResumeState("A-T", 11))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    checkpoint.seek(0)
    with pytest.raises(ValueError, match="device count"):
        load_checkpoint(checkpoint, *objects)
    assert not restored
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    checkpoint.seek(0)
    load_checkpoint(checkpoint, *objects)
    _assert_equal(restored, states)


def test_cpu_checkpoint_does_not_initialize_cuda(monkeypatch):
    objects = _objects()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: pytest.fail("unexpected CUDA"))
    checkpoint = BytesIO()
    save_checkpoint(checkpoint, *objects, ResumeState("A-K", 11))
    checkpoint.seek(0)
    assert torch.load(checkpoint, weights_only=True)["cuda_rng"] is None
