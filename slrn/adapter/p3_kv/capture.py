"""Replay only the score paths used here. Store BF16 logits without rounding."""

import numpy as np
import torch

from ..bench import require
from ..h2_assignment.capture import rename
from ..h2_interference.experiment import arrays, verify_parent
from ..h2_interference.protocol import CONDITIONS
from ..selection.probes import oracle, swap
from ..site_scale.capture import read, replay
from .reads import ridge


def pack(data):
    out = {}
    for k, x in data.items():
        if k.endswith("/logits"):
            require(x.dtype == np.float32 and np.isfinite(x).all(), "logit dtype")
            bits = x.view(np.uint32)
            require(not (bits & 65535).any(), "lossy BF16 conversion")
            x = (bits >> 16).astype(np.uint16)
        out[k] = x
    return out


def unpack(data):
    out = {}
    for k, x in data.items():
        if k.endswith("/logits"):
            require(x.dtype == np.uint16, "packed logit dtype")
            x = (x.astype(np.uint32) << 16).view(np.float32)
            require(np.isfinite(x).all(), "nonfinite logits")
        out[k] = x
    return out


def score(ctx, name, b, signals):
    raw = {}
    for key in CONDITIONS:
        if key == "row":
            raw.update(rename(ctx.score(name + "-row", "edited", b, signals[key]), "row"))
        else:
            raw.update(ctx.score(name, key, b, signals[key]))
    return raw


def zero(ctx, name, b, signal):
    require(not signal.any(), "nonzero reset")
    actual = ctx.score(name, "zero", b, signal)
    ctx.verified[name + "-zero"] = replay(rename(actual, "off"), ctx.shared)


def verify(ctx, arm, bank, b, rows, state, target, roots):
    site, assignment, interference, sensitivity = roots
    u = rows["original"]
    verify_parent(ctx, assignment, arm + "-reads", arrays({"U": u}))
    ctx.verified[arm + "-U"] = ctx.verified.pop(arm + "-reads")
    verify_parent(
        ctx,
        interference,
        arm + "-reads",
        arrays({"U_edited": rows["edited"], "U_wrong": rows["wrong"]}),
    )
    direct = {"index": ctx.shared["index"]}
    name = arm + "-DD"
    for key in ("236", "shuffle", "wrong", "edited"):
        v = swap(u) if key == "shuffle" else u if key == "236" else rows[key]
        direct.update(ctx.score(name, key, b, oracle(v, target)))
    ctx.verified[name] = replay(direct, read(site / (arm + "-H2.npz")))
    signals, errors = ridge(bank.keys, bank.query, rows, state)
    reference = read(sensitivity / (arm + "-reads.npz"))
    ctx.verified[arm + "-T-reads"] = replay(
        {"index": ctx.shared["index"], **arrays(signals)}, reference
    )
    name = arm + "-TDR"
    zero(ctx, name, b, bank.query @ torch.zeros_like(state["original"]))
    actual = {"index": ctx.shared["index"], **score(ctx, name, b, signals)}
    archived = read(sensitivity / (name + ".npz"))
    ctx.verified[name] = replay(actual, archived)
    return archived, errors
