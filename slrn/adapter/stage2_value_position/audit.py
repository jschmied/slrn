"""Verify every paired archive without consulting the model."""

import numpy as np

from ..bench import require
from ..stage2_single_fact.audit import decode
from .inference import CELLS, SITES, digest_arrays
from .inputs import LOADS


def address(a, n):
    dots = a[f"{n}/dots"]
    target = a[f"{n}/target"][:, :, None]
    index = np.arange(n)
    score = np.take_along_axis(dots, target, 2)
    rank = 1 + ((dots > score) | ((dots == score) & (index < target))).sum(2)
    margin = score[:, :, 0] - np.where(index == target, -np.inf, dots).max(2)
    ties = (dots == dots.max(2, keepdims=True)).sum(2)
    return {f"{n}/rank": rank, f"{n}/margin": margin, f"{n}/ties": ties}


def validate(a, meta):
    require(all(np.isfinite(v).all() for v in a.values()), "nonfinite archive")
    b = len(meta)
    shape = (b, 8)
    gold = np.array([x["gold"] for x in meta])
    require(gold.shape == shape and np.array_equal(a["y"], gold), "gold alignment")
    width = max(len(s) for x in meta for s in x["suffixes"])
    ids = np.array([[list(s) + [0] * (width - len(s)) for s in x["suffixes"]] for x in meta])
    ends = np.array([[len(s) - 1 for s in x["suffixes"]] for x in meta])
    for n in LOADS:

        def get(name, n=n):
            return a[f"{n}/{name}"]

        targets = np.array([x[str(n)]["target"] for x in meta])
        starts = np.array([x[str(n)]["start"] for x in meta])
        require(
            np.array_equal(get("index"), [x["index"] for x in meta])
            and np.array_equal(get("target"), targets)
            and np.array_equal(get("ids"), ids)
            and np.array_equal(get("ends"), ends)
            and get("start").shape == shape
            and (get("start") == starts[:, None]).all(),
            "question alignment",
        )
        keys, bank = decode(get("keys")), decode(get("bank"))
        query = get("query")
        require(
            keys.shape == bank.shape
            and keys.shape[:2] == (b, n)
            and query.shape == (b, 8, keys.shape[-1])
            and query.dtype == np.float32
            and np.allclose(np.linalg.norm(query, axis=2), 1, atol=1.0e-5),
            "payload shape",
        )
        dots = get("dots")
        chosen = dots.argmax(2)
        require(
            dots.shape == (b, 8, n)
            and np.allclose(dots, query @ keys.swapaxes(-1, -2), rtol=1e-5, atol=2e-6)
            and np.array_equal(chosen, get("selected"))
            and np.array_equal(bank[np.arange(b)[:, None], chosen], get("signal")),
            "lookup drift",
        )
        require(all(np.array_equal(a[k], v) for k, v in address(a, n).items()), "address metrics")
    mapping = np.array([x["slots"] for x in meta])
    require(
        np.array_equal(np.take_along_axis(mapping, a["16/target"], axis=1), a["64/target"]),
        "slot mapping drift",
    )
    require(
        (a["16/start"] < a["64/start"]).all()
        and np.array_equal(a["16/target"] // 4, a["64/target"] // 16),
        "cross alignment",
    )
    # Independent row and column checks. Do not infer the assignment from the scoring loop.
    for cell in CELLS:
        v = 16 if cell in "ac" else 64
        p = 16 if cell in "ab" else 64
        for arm in SITES:
            key = cell + "/" + arm + "/"
            require(
                np.array_equal(a[key + "input"], digest_arrays(a[f"{v}/signal"]))
                and np.array_equal(a[key + "prefix"], a[f"{p}/{arm}/prefix"]),
                "swapped injection input",
            )
            for field in ("input", "prefix", "logits"):
                x = a[key + field]
                require(x.dtype == np.uint8 and x.shape == (1, 32), "digest layout")
            for field in (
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
                require(a[key + field].shape == shape, "score layout")
            require(
                (a[key + "ce"] >= 0).all()
                and (a[key + "relative"] > 0).all()
                and (a[key + "rival_id"] != gold).all()
                and np.array_equal(a[key + "gold"] - a[key + "rival"], a[key + "vs_rival"])
                and np.array_equal(a[key + "gold"] - a[key + "space"], a[key + "vs_space"]),
                "score drift",
            )
