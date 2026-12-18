"""Device checks on a disposable D0 with handcrafted inputs, before real training."""

from io import BytesIO

import torch

from data.manifests import Case
from data.synthetic import QUERY, _events
from eval.state_memory import cache_bytes

from . import budget, gain
from .checkpoint import ResumeState, load_checkpoint, save_checkpoint
from .model import ToyModel
from .train import prepare
from .training import _step


def check_device(device, init_seed, data_seed):
    prepare(init_seed, device)
    sample = _events(8, {0: (1, 3), 2: (2, 5)}, {6: 0, 7: 2}, "near")
    inputs = {k: v[None].to(device) for k, v in sample.public().items()}
    options = gain.settings("D0", init_seed=init_seed, data_seed=data_seed)

    with torch.no_grad():
        unit = ToyModel("D0").to(device).eval()
        logits, cache = unit(**inputs)
        # Compare with v0.11's implicit identity on exactly the same weights.
        for block in unit.blocks:
            del block.read_gain
        if not torch.equal(unit(**inputs)[0], logits):
            raise ValueError("unit gain parity failed")
        model = ToyModel("D0").to(device)
        gain.install(model, options)
        traces = []
        _, scaled = model(**inputs, traces=traces)
        if (
            cache_bytes(cache, 1) != cache_bytes(scaled, 1)
            or cache_bytes(scaled, 1)[0] != [1024] * 2
        ):
            raise ValueError("gain changed dynamic state size")
        if any(t.reads[inputs["kind"] != QUERY].count_nonzero() for t in traces):
            raise ValueError("nonzero off-query gain read")

    check_restart(device, data_seed, sample, model, options)
    return {
        "device": device,
        "fixture": "D0",
        "unit_parity": True,
        "nonquery_reads_zero": True,
        "exact_restart": True,
        "state_bytes_per_block": cache_bytes(scaled, 1)[0],
    }


def check_restart(device, data_seed, sample, model, options):
    """Exercise the real update and resume paths on a disposable model and fixed fixture."""
    batch = (Case("fixture", sample),) * budget.BATCH_SEQUENCES

    def initialize(model):
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=budget.PEAK_LR, weight_decay=budget.WEIGHT_DECAY, foreach=False
        )
        return model, optimizer, budget.make_scheduler(optimizer)

    # Resume in fresh objects and compare the next update, including Adam moments.
    objects = initialize(model)
    dev = torch.device(device)
    _step(batch, dev, *objects)
    state = ResumeState("A-K", data_seed, 1)
    stream = BytesIO()
    save_checkpoint(stream, *objects, state)
    expected = _step(batch, dev, *objects)
    restored = ToyModel(model.variant, model.task, model.permutation).to(device)
    gain.install(restored, options)
    fresh = initialize(restored)
    stream.seek(0)
    if load_checkpoint(stream, *fresh) != state or _step(batch, dev, *fresh) != expected:
        raise ValueError("gain restart diverged")
    for left, right in zip(objects, fresh, strict=True):
        torch.testing.assert_close(left.state_dict(), right.state_dict(), rtol=0, atol=0)
