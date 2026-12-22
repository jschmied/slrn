"""Recount archived payloads and lookup decisions independently on CPU."""

import numpy as np

from ..bench import require
from .inputs import STEPS


def decode(x):
    require(x.dtype == np.int16, "bank precision")
    y = (x.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    require(np.isfinite(y).all(), "nonfinite bank")
    return y


def validate(a, meta, n):
    b = len(meta)
    rows = np.arange(b)

    def field(name):
        return np.array([x[name] for x in meta])

    for k in ("index", "target", "change", "slots"):
        require(np.array_equal(a["base" if k == "slots" else k], field(k)), "manifest alignment")
    for k, v in a.items():
        if k.endswith("/sha"):
            require(v.ndim == 0 and len(bytes.fromhex(v.item())) == 32, "logit hash")
        else:
            require(np.isfinite(v).all(), "nonfinite evidence")
    keys = decode(a["keys"])
    query = a["query"]
    require(
        keys.shape[:2] == (b, n)
        and query.shape == (b, 8, keys.shape[-1])
        and query.dtype == np.float32
        and np.allclose(np.linalg.norm(query, axis=-1), 1, atol=1e-5),
        "key/query shape",
    )
    target = a["target"]
    gold = field("gold")
    change = a["change"]
    before = np.arange(n) < target[rows, change, None]
    dots = a["A/dots"]
    require(
        dots.shape == (b, 8, n)
        and np.allclose(dots, query @ keys.swapaxes(-1, -2), rtol=1e-5, atol=2e-6),
        "dot drift",
    )
    chosen = dots.argmax(2)
    for j, t in enumerate(STEPS):
        gold[rows, change] = field("answers")[:, j]
        bank = decode(a[t + "/bank"])
        require(
            bank.shape == keys.shape
            and np.array_equal(a[t + "/bank"][before], a["A/bank"][before]),
            "noncausal write",
        )
        require(
            np.array_equal(a[t + "/y"], gold)
            and np.array_equal(a[t + "/dots"], dots)
            and np.array_equal(a[t + "/selected"], chosen)
            and np.array_equal(a[t + "/signal"], bank[rows[:, None], chosen]),
            "read recount drift",
        )
        for arm in ("L", "KV"):
            prefix = t + "/" + arm + "/"
            if t in ("A", "restore") or (t == "B" and n == 16):
                require(prefix + "sha" in a, "logit hash missing")
            for name in (
                "gold",
                "top",
                "ce",
                "relative",
                "vs_rival",
                "rival",
                "rival_id",
                "vs_space",
                "space",
            ):
                require(a[prefix + name].shape == (b, 8), "missing scores")
            require(
                (a[prefix + "relative"] > 0).all()
                and (a[prefix + "ce"] >= 0).all()
                and np.array_equal(
                    a[prefix + "gold"] - a[prefix + "rival"], a[prefix + "vs_rival"]
                ),
                "invalid scores",
            )
            if j:
                prev = a[prefix + "previous"]
                same = gold == a[STEPS[j - 1] + "/y"]
                require(
                    np.array_equal(prev[same], a[prefix + "gold"][same]), "previous logit drift"
                )
    for k in a:
        if k.startswith("A/"):
            require(np.array_equal(a[k], a["restore/" + k[2:]]), "rollback mismatch")


def address(a):
    dots = a["A/dots"]
    target = a["target"]
    actual = a["A/selected"]
    score = np.take_along_axis(dots, target[:, :, None], 2)
    index = np.arange(dots.shape[2])
    rank = 1 + ((dots > score) | ((dots == score) & (index < target[:, :, None]))).sum(2)
    margin = score[:, :, 0] - np.where(index == target[:, :, None], -np.inf, dots).max(2)
    other = np.take_along_axis(dots, a["base"][:, None, :], axis=2).argmax(2)
    restricted = np.take_along_axis(a["base"], other, axis=1)
    ties = (dots == dots.max(2, keepdims=True)).sum(2)
    return {
        "rank": rank,
        "margin": margin,
        "top_ties": ties,
        "restricted": restricted,
        "rescued": (actual != target) & (restricted == target),
    }
