"""Shared explicit storage. Only the intervention depends on the reader."""

from hashlib import sha256
from time import monotonic

import numpy as np
import torch

from ..bench import require
from ..direct_panel.sites import prefixes
from ..p3_kv.reads import kv
from ..p3_load.memory import isolated
from ..s1_model import Questions, blocks, gather, norm, padded, question_inputs, tap
from ..selection.probes import unit
from ..stage2.bridge import panel, read
from ..stage2_intermediate.trace import relative
from ..stage2_trace.capture import project
from .inputs import STEPS, sequence

SITES = {"L": "L", "KV": "H"}


def lookup(keys, query, bank):
    dots = query @ keys.float().mT
    selected = dots.argmax(-1)
    return dots, selected, kv("hard", selected, bank.float())


def suffix(model, projection, ids, pos, ends):
    base = model.model
    h = blocks(base, base.layers[: tap(model)], base.embed_tokens(ids), pos)
    q = unit(norm(model)(gather(h, ends)), projection["query_mean"], projection["query"])
    return Questions(h, pos, ends), q


def rewrite(model, head, mean, ids, slots):
    base = model.model
    positions = torch.arange(ids.size(1), device=ids.device)[None]
    h = blocks(base, base.layers[: tap(model)], base.embed_tokens(ids), positions, suffix=False)
    features = norm(model)(h[torch.arange(len(ids), device=ids.device)[:, None], slots])
    return (head.value(features.float()) - mean).bfloat16().contiguous()


def fence(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def store(x):
    return x.detach().contiguous().cpu().numpy()


def bits(x):
    return store(x.view(torch.int16))


def checks(model, head, probes, readers, group, log, sites, n, record):
    # Replay only the first retained batch. No access to historical predictions.
    baseline = model.lm_head(gather(sites["H"].hidden, sites["H"].ends)).float()
    require(torch.isfinite(baseline).all(), "nonfinite bypass")
    zero = torch.zeros_like(torch.as_tensor(record["A/signal"], device=model.device))
    for arm, bridge in readers.items():
        site = SITES[arm]
        actual, _ = read(model, sites[site], site, bridge, zero)
        require(torch.equal(actual, baseline), "zero differs from bypass")
    if n == 16:
        old = panel(
            model, head, probes, [x.case for x in group], [x.writer for x in group], True, log
        )
        for t, side in (("A", "original"), ("B", "edited")):
            require(
                np.array_equal(store(old.selected["own"]), record[t + "/selected"])
                and np.array_equal(store(old.signals[side]), record[t + "/signal"]),
                "panel retrieval drift",
            )
            for arm, bridge in readers.items():
                site = SITES[arm]
                logits, _ = read(model, old.questions[site][0], site, bridge, old.signals[side])
                require(logit_hash(logits) == record[f"{t}/{arm}/sha"].item(), "panel logits drift")


def logit_hash(logits):
    return sha256(store(logits)).hexdigest()


def emit(record, key, model, site, q, bridge, signal, gold, previous, values):
    logits, _ = read(model, q, site, bridge, signal)
    row = project(logits, gold.flatten(), values)
    if previous is not None:
        row["previous"] = logits.gather(1, previous.reshape(-1, 1)).flatten()
    changed = bridge(q.hidden, None, (signal, q.ends))
    row["relative"] = relative(gather(changed, q.ends), gather(q.hidden, q.ends))
    for field, x in row.items():
        record[key + "/" + field] = store(x.reshape_as(gold))
    # Hash only the rollback endpoints and the additional 16-row parity state.
    if not key.startswith("C/") and (not key.startswith("B/") or record["keys"].shape[1] == 16):
        record[key + "/sha"] = np.array(logit_hash(logits))


@torch.no_grad()
def evaluate(model, head, probes, readers, group, values, n):
    device = model.device
    cases = [x.case for x in group]
    address = probes["address"]
    keys = isolated(model, address, [x.writer for x in group], n).bfloat16().contiguous()
    q, query = suffix(model, address, *question_inputs(cases, device))
    query = query.reshape(len(cases), 8, -1)
    require((query.norm(dim=-1) - 1).abs().max() <= 1e-5, "query norm")
    sites = {k: v[0] for k, v in prefixes(model, [q]).items() if k in ("L", "H")}
    slots = torch.tensor([c.row.writes for c in cases], device=device)
    change = torch.tensor([c.row.change for c in cases], device=device)
    targets = torch.tensor([c.history.queries for c in cases], device=device)
    rows = torch.arange(len(group), device=device)
    edited = targets[rows, change]
    gold = values[torch.tensor([c.row.targets for c in cases], device=device)]
    record = {
        "index": np.array([c.index for c in cases]),
        "keys": bits(keys),
        "query": store(query),
        "change": store(change),
        "target": store(targets),
        "base": np.array([x.original_slots for x in group]),
    }
    previous = None
    costs = []
    for j, (step, write) in enumerate(
        zip(STEPS, zip(*(sequence(x) for x in group), strict=True), strict=True)
    ):
        ids = padded(write, device)
        fence(device)
        start = monotonic()
        bank = rewrite(model, head, probes["COMMON"]["v_mean"], ids, slots)
        fence(device)
        seconds = monotonic() - start
        costs.append(
            {
                "step": step,
                "seconds": seconds,
                "per_history_s": seconds / len(group),
                "tokens": sum(map(len, write)),
                "padded": ids.numel(),
            }
        )
        require(
            bank.shape == keys.shape == (len(group), n, head.value.out_features)
            and all(
                x.is_contiguous()
                and x.dtype == torch.bfloat16
                and x.untyped_storage().nbytes()
                == x.nbytes
                == len(group) * n * 2 * head.value.out_features
                and x.isfinite().all()
                for x in (keys, bank)
            ),
            "payload drift",
        )
        dots, selected, signal = lookup(keys, query, bank)
        gold = gold.clone()
        gold[rows, change] = ids[rows, slots[rows, edited]]
        for k, x in {
            "bank": bits(bank),
            "dots": store(dots),
            "selected": store(selected),
            "signal": store(signal),
            "y": store(gold),
        }.items():
            record[step + "/" + k] = x
        if j == 0:
            timing_bank = bank
        for arm, bridge in readers.items():
            site = SITES[arm]
            emit(
                record,
                step + "/" + arm,
                model,
                site,
                sites[site],
                bridge,
                signal,
                gold,
                previous,
                values,
            )
        previous = gold
    cached = (
        sum(s.hidden.nbytes for s in sites.values())
        + q.hidden.nbytes
        + q.positions.nbytes
        + q.ends.nbytes
        + query.nbytes
    )
    return (
        record,
        {
            "rewrites": costs,
            "payload": (keys.nbytes + bank.nbytes) // len(group),
            "decode_bytes": (keys.nbytes + bank.nbytes) * 2 // len(group),
            "cached_batch_bytes": cached,
            "audit_bytes": sum(x.nbytes for x in record.values()),
        },
        (sites, keys, timing_bank),
    )
