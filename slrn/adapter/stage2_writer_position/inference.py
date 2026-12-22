"""Only the causal write changes. Compute one query and one first maximum."""

import numpy as np
import torch

from ..bench import require
from ..direct_panel.sites import prefixes
from ..p3_kv.reads import kv
from ..p3_load.memory import isolated
from ..s1_model import blocks, gather, norm, question_inputs, tap
from ..stage2.bridge import read
from ..stage2_single_fact.inference import bits, rewrite, store, suffix
from ..stage2_value_position.inference import digest_arrays, prefix_hash, score

CELLS = ("A", "B", "C", "D")
SITES = {"L": "L", "H": "H", "KV": "H"}


def layout(meta, cell, device):
    require(cell in CELLS, "unknown cell")
    width = max(len(x["long"]) for x in meta)
    ids = []
    pos = []
    slots = []
    for x in meta:
        row = x["long" if cell == "D" else "short"]
        ids.append(list(row) + [0] * (width - len(row)))
        slots.append(x["slots64" if cell == "D" else "slots16"])
        if cell == "C":
            positions = list(x["positions"])
            pos.append(
                positions + list(range(positions[-1] + 1, positions[-1] + 1 + width - len(row)))
            )
        else:
            offset = len(x["long"]) - len(x["short"]) if cell == "B" else 0
            pos.append(list(range(offset, offset + width)))
    return tuple(torch.tensor(t, device=device) for t in (ids, pos, slots))


def write(model, head, mean, ids, pos, slots):
    base = model.model
    hidden = blocks(base, base.layers[: tap(model)], base.embed_tokens(ids), pos, suffix=False)
    features = norm(model)(hidden[torch.arange(len(ids), device=ids.device)[:, None], slots])
    return (head.value(features.float()) - mean).bfloat16().contiguous()


def questions(model, address, group):
    ids, pos, ends = question_inputs([item.case for item in group], model.device)
    q, query = suffix(model, address, ids, pos, ends)
    paths = prefixes(model, [q])
    return {s: paths[s][0] for s in ("L", "H")}, query.reshape(len(group), 8, -1), ids, pos, ends


@torch.no_grad()
def evaluate(model, head, probes, readers, group, values, meta):
    device = model.device
    n = len(group)
    keys = isolated(model, probes["address"], [x.writer for x in group], 16).bfloat16().contiguous()
    paths, query, ids, pos, ends = questions(model, probes["address"], group)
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
        tokens, positions, slots = layout(meta, cell, device)
        bank = write(model, head, probes["COMMON"]["v_mean"], tokens, positions, slots)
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
    checks = {}
    for cell in ("A", "D"):
        ids, slots = (
            torch.as_tensor(row[cell + "/" + name], device=model.device)
            for name in ("ids", "slots")
        )
        old = rewrite(model, head, probes["COMMON"]["v_mean"], ids, slots)
        require(np.array_equal(bits(old), row[cell + "/bank"]), "original writer drift")
        checks[cell] = digest_arrays(bits(old)).tobytes().hex()
    paths, *_ = questions(model, probes["address"], group)
    true = model.lm_head(gather(paths["H"].hidden, paths["H"].ends)).float()
    zero = torch.zeros_like(torch.as_tensor(row["A/signal"], device=model.device))
    for arm, site in SITES.items():
        q = paths[site]
        actual, _ = read(model, q, site, readers[arm], zero)
        require(
            torch.isfinite(actual).all()
            and torch.equal(actual, true)
            and np.array_equal(prefix_hash(q), row[site + "/clean"]),
            "bypass drift",
        )
        checks[arm] = digest_arrays(store(actual)).tobytes().hex()
    return checks
