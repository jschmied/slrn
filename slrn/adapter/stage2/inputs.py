"""Fresh development stream. Only the original training prefix can reach the teacher."""

import json
from hashlib import sha256
from random import Random

import torch

from ..bench import COUNT, Renderer, _draw, draw, require
from ..p3_load.inputs import COUNT as LOAD_COUNT
from ..p3_load.inputs import draw as anchor
from ..s1_data import BATCH, batches, counts, make_case, sample
from ..s1_model import gather, padded
from ..stable_address.inputs import prepare

SIZES = {"train": 512, "calibration": 64, "dev": 256}
DATA = "62a5390e4bb3af474220a101d9ae8a14896e12589c9ddb656f83fa53d239e5de"


def histories():
    old = {draw(16, i).keys for i in range(COUNT)}
    old.update(anchor(16, i).keys for i in range(LOAD_COUNT))
    data = {
        split: [
            _draw(16, i, "dev", Random(f"slrn-s2/85/dev/{i}"))
            if split == "dev"
            else sample(split, i)
            for i in range(n)
        ]
        for split, n in SIZES.items()
    }
    keys = [h.keys for group in data.values() for h in group]
    require(len(keys) == len(set(keys)) and old.isdisjoint(keys), "history overlap")
    return data


def plan(tok):
    renderer = Renderer(tok)
    (period,) = renderer.encode(".")
    sets, stats = {}, {}
    for split, draws in histories().items():
        cases = [make_case(i, h, renderer.render(h), period) for i, h in enumerate(draws)]
        if split == "dev":
            Random(86).shuffle(cases)
        writers, info = prepare(tok, cases)
        sets[split] = cases, writers
        stats[split] = dict(counts(cases), writer=info)
    stats["teacher_positions"] = 8 * stats["train"]["writes"] + stats["train"]["queries"]
    stats["teacher_padded"] = sum(
        8 * BATCH * max(len(c.row.original) + len(s) for c in group for s in c.row.suffixes)
        for group in batches(sets["train"][0])
    )
    digest = sha256(json.dumps(stats, sort_keys=True).encode()).hexdigest()
    require(digest == DATA, f"case or writer drift {digest}")
    return sets, renderer.values, stats


def teacher_inputs(train, device):
    rows, jumps = [], []
    for c in train:
        require(
            0 <= c.index < SIZES["train"] and c.history == sample("train", c.index),
            "teacher needs original training histories",
        )
        for suffix in c.row.suffixes:
            rows.append(c.row.original + suffix)
            jumps.append((len(c.row.original), len(c.row.gap)))
    ids = padded(rows, device)
    prefix, gap = torch.tensor(jumps, device=device).T
    pos = torch.arange(ids.size(1), device=device)[None]
    pos = pos + (pos >= prefix[:, None]) * gap[:, None]
    ends = torch.tensor([len(row) - 1 for row in rows], device=device)
    return ids, pos, ends


@torch.no_grad()
def teacher(model, train):
    ids, pos, ends = teacher_inputs(train, model.device)
    # Independent causal rows, no input after the delimiter except right padding.
    # Without a mask Transformers 4.57 treats the jump in position IDs
    # as a packed sequence boundary. Allow the suffix to see the records.
    keep = torch.ones(ids.size(1), ids.size(1), dtype=torch.bool, device=ids.device).tril()
    targets = []
    for x, p, e in zip(ids.split(BATCH), pos.split(BATCH), ends.split(BATCH), strict=True):
        h = model.model(
            x, position_ids=p, attention_mask={"full_attention": keep[None, None]}, use_cache=False
        ).last_hidden_state
        targets.append(gather(h, e))
    result = torch.cat(targets)
    require(
        torch.isfinite(result).all() and (result.float().norm(dim=-1) > 0).all(), "invalid teacher"
    )
    return result
