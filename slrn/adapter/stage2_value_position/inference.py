"""Only the post-lookup pairing changes between cells."""

from hashlib import sha256

import numpy as np
import torch

from ..bench import require
from ..direct_panel.sites import prefixes
from ..p3_load.memory import isolated
from ..s1_model import cache, gather, norm, padded, question_inputs
from ..selection.probes import unit
from ..stage2.bridge import read
from ..stage2_intermediate.trace import relative
from ..stage2_single_fact.inference import SITES, bits, lookup, rewrite, store, suffix
from ..stage2_trace.capture import project
from .inputs import LOADS

# (natural retrieved vector, clean suffix position)
CELLS = {"a": (16, 16), "b": (64, 16), "c": (16, 64), "d": (64, 64)}


def digest_arrays(*xs):
    h = sha256()
    for x in xs:
        h.update(np.ascontiguousarray(x))
    return np.frombuffer(h.digest(), dtype=np.uint8)[None]


def prefix_hash(q):
    return digest_arrays(bits(q.hidden), store(q.positions), store(q.ends))


def natural(model, head, probes, items, n, out):
    device = model.device
    cases = [x.case for x in items]
    address = probes["address"]
    keys = isolated(model, address, [x.writer for x in items], n).bfloat16().contiguous()
    ids = padded([c.row.original for c in cases], device)
    slots = torch.tensor([c.row.writes for c in cases], device=device)
    bank = rewrite(model, head, probes["COMMON"]["v_mean"], ids, slots)
    require(
        bank.shape == keys.shape == (len(items), n, head.value.out_features)
        and all(
            x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.untyped_storage().nbytes() == x.nbytes
            for x in (keys, bank)
        ),
        "payload drift",
    )
    ids, pos, ends = question_inputs(cases, device)
    require(
        torch.equal(pos, pos[:, :1] + torch.arange(ids.size(1), device=device)),
        "position jump drift",
    )
    q, query = suffix(model, address, ids, pos, ends)
    query = query.reshape(len(items), 8, -1)
    dots, selected, signal = lookup(keys, query, bank)
    fields = {
        "keys": bits(keys),
        "bank": bits(bank),
        "query": store(query),
        "dots": store(dots),
        "selected": store(selected),
        "signal": store(signal),
        "ids": store(ids).reshape(len(items), 8, -1),
        "start": store(pos[:, 0]).reshape(len(items), 8),
        "ends": store(ends).reshape(len(items), 8),
        "target": np.array([c.history.queries for c in cases]),
        "index": np.array([c.index for c in cases]),
    }
    out.update({f"{n}/{k}": x for k, x in fields.items()})
    paths = prefixes(model, [q])
    sites = {arm: paths[site][0] for arm, site in SITES.items()}
    for arm, path in sites.items():
        out[f"{n}/{arm}/prefix"] = prefix_hash(path)
    return signal, sites


def score(out, key, model, site, q, bridge, signal, gold, values):
    # Bind the actual pair at the injection boundary, including the complete clean path.
    out[key + "/prefix"] = prefix_hash(q)
    out[key + "/input"] = digest_arrays(store(signal))
    logits, _ = read(model, q, site, bridge, signal)
    row = project(logits, gold.flatten(), values)
    changed = bridge(q.hidden, None, (signal, q.ends))
    row["relative"] = relative(gather(changed, q.ends), gather(q.hidden, q.ends))
    out[key + "/logits"] = digest_arrays(store(logits))
    for k, x in row.items():
        out[key + "/" + k] = store(x.reshape_as(gold))


@torch.no_grad()
def evaluate(model, head, probes, readers, batch, values):
    gold = values[torch.tensor([x.case.row.targets for x, _ in batch], device=model.device)]
    out = {"y": store(gold)}
    inputs = {}
    for n, items in zip(LOADS, zip(*batch, strict=True), strict=True):
        inputs[n] = natural(model, head, probes, items, n, out)
    for cell, (v, p) in CELLS.items():
        signal = inputs[v][0]
        for arm, site in SITES.items():
            score(
                out,
                cell + "/" + arm,
                model,
                site,
                inputs[p][1][arm],
                readers[arm],
                signal,
                gold,
                values,
            )
    return out


@torch.no_grad()
def controls(model, head, probes, readers, batch, out):
    # Reassemble the two original paths independently using the unedited Stage 1 cache.
    evidence = {}
    for n, cell, items in zip(LOADS, ("a", "d"), zip(*batch, strict=True), strict=True):
        address = probes["address"]
        features = cache(model, [x.case for x in items], False)
        q = features.questions
        u = norm(model)(q.delimiters().flatten(0, 1))
        query = unit(u, address["query_mean"], address["query"]).reshape(len(items), 8, -1)
        keys = isolated(model, address, [x.writer for x in items], n).bfloat16()
        rows = features.writes["original"][:, 0].contiguous()
        values = (head.value(rows.float()) - probes["COMMON"]["v_mean"]).bfloat16()
        _, slots, signal = lookup(keys, query, values)
        require(
            np.array_equal(store(slots), out[f"{n}/selected"])
            and np.array_equal(store(signal), out[f"{n}/signal"])
            and np.array_equal(bits(values), out[f"{n}/bank"])
            and np.array_equal(bits(keys), out[f"{n}/keys"]),
            "original lookup mismatch",
        )
        paths = prefixes(model, [q])
        bypass = model.lm_head(paths["H"][0].delimiters().flatten(0, 1)).float()
        require(torch.isfinite(bypass).all(), "invalid bypass")
        for arm, site in SITES.items():
            h = paths[site][0]
            key = f"{cell}/{arm}"
            zero, _ = read(model, h, site, readers[arm], torch.zeros_like(signal))
            require(torch.equal(zero, bypass), "zero drift")
            logits, _ = read(model, h, site, readers[arm], signal)
            digest = digest_arrays(store(logits))
            require(
                np.array_equal(digest, out[key + "/logits"])
                and np.array_equal(prefix_hash(h), out[key + "/prefix"]),
                "diagonal mismatch",
            )
            evidence[key] = {
                "logits": digest.tobytes().hex(),
                "zero": digest_arrays(store(zero)).tobytes().hex(),
                "slots": True,
                "signal": True,
                "bypass": True,
            }
    return evidence
