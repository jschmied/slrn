"""One lookup shared across two contextual writes and a fact-by-fact bank."""

from time import monotonic

import numpy as np
import torch

from ..bench import require
from ..p3_kv.reads import kv
from ..p3_load.memory import isolated
from ..s1_model import blocks, norm, tap
from ..stage2_single_fact.inference import bits, fence, store
from ..stage2_value_position.inference import digest_arrays, prefix_hash, score
from ..stage2_writer_position import inference as wp

CELLS = ("A", "D", "I")
SITES = wp.SITES


def isolated_layout(meta, device):
    width = max(len(x["long"]) for x in meta)
    ids = [[list(row) + [0] * (width - len(row)) for row in x["independent"]] for x in meta]
    slots = [[len(row) - 2 for row in x["independent"]] for x in meta]
    pos = torch.arange(width, device=device)[None].repeat(len(meta), 1)
    return torch.tensor(ids, device=device), pos, torch.tensor(slots, device=device)


def write_alone(model, head, mean, ids, pos, slots, *, reverse=False):
    """Gather before projecting so the projection has the same shape as for A and D."""
    base = model.model
    require(
        ids.shape[:2] == slots.shape == (len(pos), 16) and ids.shape[2] == pos.size(1),
        "isolated layout",
    )
    rows = torch.arange(len(ids), device=ids.device)
    features = [None] * 16
    for j in reversed(range(16)) if reverse else range(16):
        tokens = ids[:, j].contiguous()
        hidden = blocks(
            base, base.layers[: tap(model)], base.embed_tokens(tokens), pos, suffix=False
        )
        features[j] = hidden[rows, slots[:, j]]
        del hidden
    projected = head.value(norm(model)(torch.stack(features, dim=1)).float())
    return (projected - mean).bfloat16().contiguous()


@torch.no_grad()
def evaluate(model, head, probes, readers, group, values, meta):
    device = model.device
    n = len(group)
    keys = isolated(model, probes["address"], [x.writer for x in group], 16).bfloat16().contiguous()
    paths, query, ids, pos, ends = wp.questions(model, probes["address"], group)
    dots = query @ keys.float().mT
    chosen = dots.argmax(2)
    gold = values[torch.tensor([x.case.row.targets for x in group], device=device)]
    out = {
        "y": store(gold),
        "keys": bits(keys),
        "query": store(query),
        "dots": store(dots),
        "selected": store(chosen),
        "index": np.array([x.case.index for x in group]),
        "target": np.array([x.case.history.queries for x in group]),
        "question/ids": store(ids).reshape(n, 8, -1),
        "question/positions": store(pos).reshape(n, 8, -1),
        "end": store(ends).reshape(n, 8),
    }
    for site, q in paths.items():
        out[site + "/clean"] = prefix_hash(q)
    for cell in CELLS:
        tokens, positions, slots = (
            isolated_layout(meta, device) if cell == "I" else wp.layout(meta, cell, device)
        )
        encode = write_alone if cell == "I" else wp.write
        fence(device)
        start = monotonic()
        bank = encode(model, head, probes["COMMON"]["v_mean"], tokens, positions, slots)
        fence(device)
        out[cell + "/write_s"] = np.array([monotonic() - start])
        require(
            bank.shape == keys.shape == (n, 16, head.value.out_features)
            and all(
                x.is_contiguous() and x.untyped_storage().nbytes() == x.nbytes for x in (keys, bank)
            ),
            "bank drift",
        )
        signal = kv("hard", chosen, bank.float())
        for field, x in (
            ("ids", tokens),
            ("positions", positions),
            ("slots", slots),
            ("signal", signal),
        ):
            out[cell + "/" + field] = store(x)
        out[cell + "/bank"] = bits(bank)
        for arm, site in SITES.items():
            score(
                out, cell + "/" + arm, model, site, paths[site], readers[arm], signal, gold, values
            )
    for site, q in paths.items():
        require(np.array_equal(out[site + "/clean"], prefix_hash(q)), "mutated prefix")
    return out


@torch.no_grad()
def controls(model, head, probes, readers, group, row):
    checks = wp.controls(model, head, probes, readers, group, row)
    args = [
        torch.as_tensor(row["I/" + k], device=model.device) for k in ("ids", "positions", "slots")
    ]
    bank = write_alone(model, head, probes["COMMON"]["v_mean"], *args, reverse=True)
    require(np.array_equal(bits(bank), row["I/bank"]), "independent order drift")
    checks["I"] = digest_arrays(bits(bank)).tobytes().hex()
    return checks
