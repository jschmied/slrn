"""Compact, indexed logit receipts. Calibration has no target or development argument."""

import numpy as np
import torch

from ..bench import require
from ..lm_read.model import chunks, forward
from ..s1_data import BATCH, batches
from ..s1_metrics import records
from ..s1_model import logits


def offset(x):
    require(
        x.ndim == 3
        and x.shape[1:] == (8, 512)
        and x.dtype == np.float32
        and len(x) > 0
        and np.isfinite(x).all(),
        "invalid calibration logits",
    )
    return x.mean((0, 1), dtype=np.float64)


@torch.no_grad()
def calibrate(model, questions, bridge, signal, values):
    parts = [
        forward(model, q, bridge, x).index_select(1, values).cpu()
        for q, x in chunks(questions, signal)
    ]
    raw = torch.cat(parts).reshape(-1, 8, 512).numpy()
    return raw, offset(raw)


def full_rank(score, targets):
    """Match argmax tie order in the full vocabulary, independent of the word-list order."""
    t = targets.reshape(-1, 1)
    target = score.gather(1, t)
    earlier = torch.arange(score.shape[1], device=score.device)[None, :] < t
    equal = score == target
    rank = 1 + ((score > target) | (earlier & equal)).sum(1)
    # topk tie indices are arbitrary, but its two values are sufficient for the rival.
    pair = score.topk(2, dim=1).values
    rival = torch.where(target[:, 0] == pair[:, 0], pair[:, 1], pair[:, 0])
    return {"rank": rank, "ties": equal.sum(1) - 1, "rival": rival}


@torch.no_grad()
def collect(model, bank, cases, values, side, bridge=None, signal=None):
    require((side == "off") == (bridge is None and signal is None), "incorrect bypass")
    rows = []
    arrays = {}
    for i, (q, group) in enumerate(zip(bank.questions, batches(cases), strict=True)):
        if side == "off":
            score = logits(model, q)
        else:
            score = forward(model, q, bridge, signal[i * BATCH : (i + 1) * BATCH])
        # Only the scorer gets the assignments, after the complete forward pass.
        rows.extend(records(score, group, values, side))
        target = torch.tensor([c.targets(side) for c in group], device=score.device)
        part = full_rank(score, values[target])
        part["logits"] = score.index_select(1, values)
        part["log_z"] = score.logsumexp(1)
        part["top"] = score.argmax(1)
        require(
            torch.equal(part["rank"] == 1, part["top"] == values[target].flatten()), "rank drift"
        )
        for key, x in part.items():
            arrays.setdefault(key, []).append(x.cpu())
    return rows, {
        k: torch.cat(v).reshape(len(cases), 8, *v[0].shape[1:]).numpy() for k, v in arrays.items()
    }


def store(path, data):
    with path.open("xb") as f:
        np.savez_compressed(f, **data)
    with np.load(path, allow_pickle=False) as archive:
        saved = dict(archive)
    require(
        saved.keys() == data.keys()
        and all(
            v.dtype == data[k].dtype and np.array_equal(v, data[k]) and np.isfinite(v).all()
            for k, v in saved.items()
        ),
        "archive drift",
    )
    return saved
