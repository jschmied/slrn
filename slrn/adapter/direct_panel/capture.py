"""Keep contextual value writes at M, even when the injection moves."""

from dataclasses import dataclass

import numpy as np
import torch

from ..addressing.inputs import indices
from ..bench import require
from ..direct_fit.experiment import direct_reads
from ..lm_ranks.capture import full_rank
from ..s1_data import BATCH, batches
from ..s1_model import cache
from .sites import forward


@dataclass(frozen=True)
class Bank:
    questions: list
    values: dict
    slots: torch.Tensor

    def signals(self, head, mean):
        return direct_reads(self, head, mean, self.slots)

    def nbytes(self):
        return (
            self.slots.nbytes
            + sum(t.nbytes for t in self.values.values())
            + sum(q.hidden.nbytes + q.positions.nbytes + q.ends.nbytes for q in self.questions)
        )


@torch.no_grad()
def encode(model, cases, controls, log):
    slots = torch.tensor([c.history.queries for c in cases], device=model.device)
    questions, values = [], {}
    for i, group in enumerate(batches(cases)):
        features = cache(model, group, controls)
        questions.append(features.questions)
        for side, writes in features.writes.items():
            values.setdefault(side, []).append(writes[:, 0].contiguous())
        if i % 16 == 0:
            log.event("features", "progress", batches=i + 1)
    values = {s: torch.cat(rows) for s, rows in values.items()}
    if controls:
        changed = torch.tensor(
            [c.history.queries[c.row.change] for c in cases], device=model.device
        )
        before = torch.arange(16, device=model.device)[None, :] < changed[:, None]
        require(
            torch.equal(values["original"][before], values["edited"][before]), "noncausal writes"
        )
    return Bank(questions, values, slots)


def metadata(cases, values):
    return {
        **indices(cases),
        "values": values.cpu().numpy(),
        "edited": np.asarray([c.targets("edited") for c in cases]),
        "change": np.asarray([c.row.change for c in cases]),
    }


@torch.no_grad()
def collect(model, questions, site, bridge, signal, values, cases, key):
    require((key == "off") == (bridge is None and signal is None), "incorrect bypass")
    arrays = {}
    for i, (q, group) in enumerate(zip(questions, batches(cases), strict=True)):
        x = None if signal is None else signal[i * BATCH : (i + 1) * BATCH]
        score = forward(model, q, site, bridge, x)
        side = key if key in ("wrong", "edited") else "original"
        target = torch.tensor([c.targets(side) for c in group], device=values.device)
        part = full_rank(score, values[target])
        part.update(
            logits=score.index_select(1, values), log_z=score.logsumexp(1), top=score.argmax(1)
        )
        require(
            torch.equal(part["rank"] == 1, part["top"] == values[target].flatten()), "rank drift"
        )
        for field, t in part.items():
            arrays.setdefault(key + "/" + field, []).append(t.cpu())
    return {
        k: torch.cat(v).reshape(len(cases), 8, *v[0].shape[1:]).numpy() for k, v in arrays.items()
    }
