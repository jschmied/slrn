"""One fixed lookup. Clean and rotated vectors have separate directions and norms."""

import numpy as np
import torch

from ..bench import require
from ..direct_panel.sites import forward, prefixes
from ..lm_read.model import encode
from ..s1_model import blocks, gather
from ..stage2.bridge import SITES, read, retrieve
from ..stage2.metrics import ARMS
from ..stage2_trace.capture import project
from .protocol import CELLS, LOCATIONS, PROBES, SIDES


@torch.no_grad()
def cache(model, head, probes, cases, writers, old, log):
    bank = encode(model, probes["address"], cases, writers, False, log)
    v = head.value(bank.values["original"].float()) - probes["COMMON"]["v_mean"]
    signals, selected, size = retrieve(
        bank.keys, bank.query, {"original": v, "shuffled": v.roll(1, 1)}
    )
    slots = selected["own"]
    require(size == 2 * 16 * 2 * v.size(-1), "KV layout")
    require(
        all(np.array_equal(slots.cpu().numpy(), old[k]) for k in ("target", "selected")),
        "slot drift",
    )
    data = {}
    for offset, side in enumerate(SIDES):
        idx = (slots - offset) % 16
        expected = v.gather(1, idx[..., None].expand(-1, -1, v.size(-1))).bfloat16().float()
        require(torch.equal(signals[side], expected), "rotated gather drift")
        data[side + "/slot"] = idx.cpu().numpy()
    qs = prefixes(model, bank.questions)
    return {s: qs[s] for s in LOCATIONS}, signals, data


def length(x):
    norm = x.float().norm(dim=-1)
    require(torch.isfinite(norm).all() and (norm > 0).all(), "invalid vector norm")
    return norm


def swap_delta(deltas, norms, direction, strength, site):
    d = deltas[direction]
    ratio = length(deltas[strength]) / norms["H"]
    if site == "H" and direction == strength:
        change = d
    else:
        change = d * ((ratio * norms[site]) / length(d))[:, None]
    require(
        torch.allclose(length(change) / norms[site], ratio, atol=0, rtol=1e-5),
        "requested ratio drift",
    )
    return change, ratio


def inject(model, q, site, change):
    h = q.hidden.clone()
    row = torch.arange(h.size(0), device=h.device)
    h[row, q.ends] += change.bfloat16()
    realized = gather(h, q.ends).float() - gather(q.hidden, q.ends).float()
    if site == "L":
        base = model.model
        h = blocks(base, base.layers[-2:], h, q.positions)
        final = base.norm(gather(h, q.ends))
    else:
        final = gather(h, q.ends)
    return model.lm_head(final), realized


@torch.no_grad()
def batch(model, questions, bridges, signals, gold, values):
    data = {}

    def emit(key, logits):
        for k, val in project(logits, gold, values).items():
            data[key + "/" + k] = val.reshape(-1, 8)

    norms = {s: length(gather(q.hidden, q.ends)) for s, q in questions.items()}
    for site, q in questions.items():
        data["norm/" + site] = norms[site].reshape(-1, 8)
        emit("bypass/" + site, forward(model, q, site))
    for side in SIDES:
        signal = signals[side]
        deltas = {}
        for arm in ARMS:
            site = SITES[arm]
            q = questions[site]
            logits, _ = read(model, q, site, bridges[arm], signal)
            key = side + "/native/" + arm
            emit(key, logits)
            deltas[arm] = bridges[arm].delta(signal).flatten(0, 1)
            data[key + "/delta_norm"] = length(deltas[arm]).reshape(-1, 8)
        for direction, strength, site in CELLS:
            key = f"{side}/{direction}/{strength}/{site}"
            change, ratio = swap_delta(deltas, norms, direction, strength, site)
            logits, actual = inject(model, questions[site], site, change)
            emit(key, logits)
            data[key + "/requested"] = ratio.reshape(-1, 8)
            data[key + "/realized"] = (actual.norm(dim=-1) / norms[site]).reshape(-1, 8)
    return {k: x.cpu().numpy() for k, x in data.items()}


def replay(data, old, sl):
    def check(key, prev, f):
        require(
            np.array_equal(data[key + "/" + f], old[prev + "/" + f][sl]), f"replay drift {key} {f}"
        )

    for arm in ARMS:
        for f in ("top", "ce"):
            for site in LOCATIONS:
                check("bypass/" + site, arm + "/zero", f)
            check("original/native/" + arm, arm + "/64", f)
            check("shuffled/native/" + arm, arm + "/shuffled", f)
        for f in PROBES:
            check("original/native/" + arm, arm + "/trace", f)
            if SITES[arm] == "H":
                for side in SIDES:
                    require(
                        np.array_equal(
                            data[f"{side}/{arm}/{arm}/H/{f}"], data[f"{side}/native/{arm}/{f}"]
                        ),
                        "native diagonal drift",
                    )
