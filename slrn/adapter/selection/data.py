"""Rebuild the registered 500k prefix, storing only scored and written positions."""

import torch

from ..bench import require
from ..s1_data import CAP, batches, plan
from ..s1_model import blocks, gather, norm, padded, question_inputs, tap
from ..stage0 import DATA_SHA
from ..stage1 import check_manifest

SIDES = ("original", "wrong", "edited")


def datasets(tok, extended):
    sets, m = plan(tok, DATA_SHA, CAP)
    check_manifest(m, CAP)
    require(
        all(m[k] == extended[k] for k in ("values", "seeds", "dev_sha256", "donor_order", "batch"))
        and m["data"]["dev"] == extended["data"]["dev"],
        "screen mismatch",
    )
    train, dev = sets["train"], sets["dev"]
    # The unchanged train generator and longest whole-batch rule fix the 2M prefix.
    require(len(train) == 1888 and len(dev) == 512 and m["updates"] == 118, "wrong budget")
    for cases in (train, dev):
        for c in cases:
            row = c.row
            for side, seq in (
                ("original", row.original),
                ("wrong", c.wrong()),
                ("edited", row.edited),
            ):
                require(
                    len(seq) == len(row.original)
                    and all(
                        seq[row.writes[q]] == m["values"][label]
                        for q, label in zip(c.history.queries, c.targets(side), strict=True)
                    ),
                    "label alignment",
                )
    return train, dev, m


@torch.no_grad()
def extract(model, group, sides):
    base = model.model
    layers = base.layers[: tap(model)]
    ids, pos, ends = question_inputs(group, model.device)
    q = blocks(base, layers, base.embed_tokens(ids), pos)
    output = {"query": norm(model)(gather(q, ends)).reshape(len(group), 8, -1)}
    slots = torch.tensor([c.row.writes for c in group], device=model.device)
    loc = torch.stack([slots - 1, slots], dim=1)
    require((loc >= 0).all().item(), "invalid pre-value position")
    for side in sides:
        ids = padded(
            [c.wrong() if side == "wrong" else getattr(c.row, side) for c in group], model.device
        )
        h = blocks(
            base,
            layers,
            base.embed_tokens(ids),
            torch.arange(ids.size(1), device=model.device)[None],
            suffix=False,
        )
        output[side] = norm(model)(
            h[torch.arange(len(group), device=model.device)[:, None, None], loc]
        )
    return output


def cache(model, cases, sides, log):
    # Allocate only the retained BF16 rows. The suffix never consumes the prefix KV.
    result = {}
    offset = 0
    for i, group in enumerate(batches(cases)):
        batch = extract(model, group, sides)
        for k, x in batch.items():
            if i == 0:
                result[k] = x.new_empty((len(cases), *x.shape[1:]))
            result[k][offset : offset + len(group)] = x
        offset += len(group)
        if i % 16 == 0:
            log.event("features", "progress", histories=offset, total=len(cases))
    require(
        all(torch.isfinite(x).all().item() and not x.requires_grad for x in result.values()),
        "invalid cache",
    )
    return result
