"""Trace true inference states. Lens projections never enter the residual stream."""

import numpy as np
import torch
from torch.nn import functional as F

from ..bench import require
from ..direct_panel.sites import prefixes
from ..lm_read.model import encode
from ..s1_model import blocks, gather
from ..stage2.bridge import SITES, retrieve
from ..stage2.metrics import ARMS
from .protocol import SPACE


@torch.no_grad()
def cache(model, head, probes, cases, writers, old, log):
    bank = encode(model, probes["address"], cases, writers, False, log)
    original = head.value(bank.values["original"].float()) - probes["COMMON"]["v_mean"]
    stored, selected, size = retrieve(bank.keys, bank.query, {"original": original})
    require(size == 2 * 16 * 2 * original.size(-1), "KV layout")
    signals, fidelity = compare(
        bank.keys, bank.query, original, stored["original"], selected["own"], old
    )
    qs = prefixes(model, bank.questions)
    return qs["L"], signals, fidelity


def compare(keys, query, original, received, slots, old):
    # The answer slot is used solely for an independent audit after lookup.
    target = torch.as_tensor(old["target"], device=slots.device)
    require(
        torch.equal(slots, target) and np.array_equal(slots.cpu().numpy(), old["selected"]),
        "hard slot drift",
    )
    source = original.gather(1, target[..., None].expand(-1, -1, original.size(-1)))
    require(torch.equal(received, source.bfloat16().float()), "stored value mismatch")
    error = (received - source).double()
    denom = source.double().norm(dim=-1)
    require((denom > 0).all() and (received.norm(dim=-1) > 0).all(), "empty value")
    audit = {
        "slot": slots,
        "fp32_slot": (query @ keys.mT).argmax(-1),
        "relative_l2": error.norm(dim=-1) / denom,
        "cosine": F.cosine_similarity(source.double(), received.double(), dim=-1),
        "max_abs": error.abs().amax(dim=-1),
    }
    require(all(torch.isfinite(x).all() for x in audit.values()), "invalid fidelity")
    return {"stored": received, "source": source}, {k: x.cpu().numpy() for k, x in audit.items()}


def project(logits, gold, values):
    """Argmax over the entire vocabulary, stable first rival in list order."""
    logits = logits.float()
    require(torch.isfinite(logits).all(), "nonfinite projection")
    listed = logits.index_select(1, values)
    match = values[None] == gold[:, None]
    require((match.sum(1) == 1).all() and not (values == SPACE).any(), "invalid gold or space")
    rival, idx = listed.masked_fill(match, -torch.inf).max(dim=1)
    target = logits.gather(1, gold[:, None]).squeeze(1)
    space = logits[:, SPACE]
    return {
        "gold": target,
        "space": space,
        "rival": rival,
        "rival_id": values[idx].int(),
        "top": logits.argmax(1).int(),
        "ce": F.cross_entropy(logits, gold, reduction="none"),
        "vs_space": target - space,
        "vs_rival": target - rival,
    }


@torch.no_grad()
def trace(model, q, bridges, signals, gold, values):
    base = model.model
    out = {}

    def emit(key, x):
        for field, y in project(model.lm_head(x), gold, values).items():
            out[key + "/" + field] = y.reshape(-1, 8)

    def residual(key, h):
        x = gather(h, q.ends)
        emit(key + "/raw", x)
        emit(key + "/lens", base.norm(x))

    residual("clean/26", q.hidden)

    def finish(key, h):
        for i, layer in enumerate(base.layers[-2:], 27):
            h = blocks(base, [layer], h, q.positions)
            residual(key + "/" + str(i), h)
        return h

    clean = base.norm(finish("clean", q.hidden))
    # KV and A inject after the final norm. Their earlier states equal clean.
    for variant, signal in signals.items():
        for arm in ARMS:
            key = variant + "/" + arm
            bridge = bridges[arm]
            if SITES[arm] == "L":
                h = bridge(q.hidden, None, (signal, q.ends))
                residual(key + "/26", h)
                h = finish(key, h)
                final = base.norm(gather(h, q.ends))
            else:
                h = bridge(clean, None, (signal, q.ends))
                final = gather(h, q.ends)
            emit(key + "/output", final)
    return {k: x.cpu().numpy() for k, x in out.items()}


def replay(data, old, sl):
    for arm in ARMS:
        for field in ("top", "ce"):
            for key, condition in (("clean/28/lens", "zero"), ("stored/" + arm + "/output", "64")):
                require(
                    np.array_equal(
                        data[key + "/" + field], old[arm + "/" + condition + "/" + field][sl]
                    ),
                    f"replay drift {arm} {condition} {field}",
                )
    for arm in ("B", "C"):
        for variant in ("stored", "source"):
            key = variant + "/" + arm
            for field in ("top", "ce", "gold", "space", "rival", "rival_id"):
                require(
                    np.array_equal(data[key + "/28/lens/" + field], data[key + "/output/" + field]),
                    "late norm/output mismatch",
                )
