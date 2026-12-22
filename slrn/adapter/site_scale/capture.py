"""Replay checks and compact frozen training readouts for both score spaces."""

import hashlib

import numpy as np
import torch

from ..bench import require
from ..direct_panel.sites import forward, prefixes
from ..lm_ranks.capture import full_rank
from ..s1_data import BATCH


def at_head(model, questions):
    # Discard intermediate L and N tensors after each batch.
    return [prefixes(model, [q])["H"][0] for q in questions]


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def replay(actual, expected):
    digests = {}
    for k, x in actual.items():
        ref = expected[k]
        require(
            x.dtype == ref.dtype and x.shape == ref.shape and x.tobytes() == ref.tobytes(),
            f"baseline replay drift {k}",
        )
        digests[k] = hashlib.sha256(x.tobytes()).hexdigest()
    return digests


@torch.no_grad()
def training(model, questions, site, bridge, signal, values, meta):
    require(
        not bridge.training and all(not p.requires_grad for p in bridge.parameters()),
        "training readout requires frozen projection",
    )
    n = len(questions) * BATCH
    require(len(meta["index"]) == len(signal) == n, "train history drift")
    arrays = {}
    for i, q in enumerate(questions):
        sl = slice(i * BATCH, (i + 1) * BATCH)
        logits = forward(model, q, site, bridge, signal[sl])
        y = torch.as_tensor(meta["y"][sl], device=values.device).flatten()
        ids = values[y]
        part = {"target_logit": logits.gather(1, ids[:, None]).flatten()}
        for space, x, t in (
            ("full", logits, ids),
            ("restricted", logits.index_select(1, values), y),
        ):
            rank = full_rank(x, t)["rank"]
            top = x.argmax(1)
            require(torch.equal(rank == 1, top == t), "training top/rank drift")
            part[space + "/rank"] = rank
            # Keep token IDs in both spaces. Rank ties in list order when restricted.
            part[space + "/top"] = top if space == "full" else values[top]
            part[space + "/log_z"] = x.logsumexp(1)
        for k, v in part.items():
            arrays.setdefault(k, []).append(v.cpu())
    return {
        "index": meta["index"],
        **{k: torch.cat(v).reshape(n, 8).numpy() for k, v in arrays.items()},
    }
