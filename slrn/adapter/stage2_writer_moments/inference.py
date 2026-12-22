"""One lookup shared across two contextual writes and a fact-by-fact bank."""

from time import monotonic

import numpy as np
import torch

from ..bench import require
from ..p3_kv.reads import kv
from ..p3_load.memory import isolated
from ..stage2_independent_writer.inference import isolated_layout, write_alone
from ..stage2_single_fact.inference import bits, fence, store
from ..stage2_value_position.inference import prefix_hash, score
from ..stage2_writer_position import inference as wp
from .moments import transform

CELLS = ("A", "D", "I", "M", "S")
SITES = wp.SITES


def encode_context(model, head, mean, meta, cell, out):
    device = model.device
    tokens, positions, slots = (
        isolated_layout(meta, device) if cell == "I" else wp.layout(meta, cell, device)
    )
    encode = write_alone if cell == "I" else wp.write
    fence(device)
    start = monotonic()
    bank = encode(model, head, mean, tokens, positions, slots)
    fence(device)
    out[cell + "/write_s"] = np.array([monotonic() - start])
    for name, x in (("ids", tokens), ("positions", positions), ("slots", slots)):
        out[cell + "/" + name] = store(x)
    return bank


@torch.no_grad()
def calibration_batch(model, head, mean, meta):
    out = {"index": np.array([x["index"] for x in meta])}
    for c in ("A", "I"):
        out[c + "/bank"] = bits(encode_context(model, head, mean, meta, c, out))
    require(np.array_equal(out["A/bank"][:, 0], out["I/bank"][:, 0]), "calibration first row")
    return out


@torch.no_grad()
def evaluate(model, head, probes, readers, group, values, meta, stats):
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
        if cell in ("M", "S"):
            fence(device)
            start = monotonic()
            bank = transform(out["I/bank"], stats, cell).to(device)
            fence(device)
            out[cell + "/transform_s"] = np.array([monotonic() - start])
        else:
            bank = encode_context(model, head, probes["COMMON"]["v_mean"], meta, cell, out)
        require(
            bank.shape == keys.shape == (n, 16, head.value.out_features)
            and all(
                x.is_contiguous() and x.untyped_storage().nbytes() == x.nbytes for x in (keys, bank)
            ),
            "bank drift",
        )
        signal = kv("hard", chosen, bank.float())
        out[cell + "/signal"] = store(signal)
        out[cell + "/bank"] = bits(bank)
        for arm, site in SITES.items():
            score(
                out, cell + "/" + arm, model, site, paths[site], readers[arm], signal, gold, values
            )
    for site, q in paths.items():
        require(np.array_equal(out[site + "/clean"], prefix_hash(q)), "mutated prefix")
    return out
