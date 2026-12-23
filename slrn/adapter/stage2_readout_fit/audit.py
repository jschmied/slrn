"""Recheck immutable inputs, hard retrieval, shifts and projection bindings."""

import numpy as np
import torch

from ..bench import require
from ..stage2_single_fact.audit import decode
from ..stage2_single_fact.inference import bits, store
from ..stage2_value_position.inference import digest_arrays, prefix_hash
from ..stage2_writer_moments.audit import validate_calibration
from .inputs import short_only


def means(a):
    return {v: decode(a[v + "/bank"]).astype(np.float64).mean(axis=(0, 1)) for v in "AI"}


def shift(raw, stats):
    x = decode(raw).astype(np.float64)
    require(
        set(stats) == set("AI")
        and all(
            v.dtype == np.float64 and v.shape == (x.shape[-1],) and np.isfinite(v).all()
            for v in stats.values()
        ),
        "mean drift",
    )
    bank = (
        torch.from_numpy(((x - stats["I"]) + stats["A"]).astype(np.float32)).bfloat16().contiguous()
    )
    require(torch.isfinite(bank).all(), "invalid shift")
    return bank


def verify_cache(batch, row):
    require(
        np.array_equal(store(batch.gold), row["y"])
        and all(
            np.array_equal(store(t), row[v + "/signal"]) and not t.requires_grad
            for v, t in batch.signals.items()
        )
        and all(
            not q.hidden.requires_grad and np.array_equal(prefix_hash(q), row[site + "/clean"])
            for site, q in batch.paths.items()
        ),
        "training cache drift",
    )


def validate(row, meta, stats=None, pins=None):
    validate_calibration(row, [short_only(x) for x in meta])
    n = len(meta)
    width = max(len(s) for x in meta for s in x["suffixes"])
    for j, x in enumerate(meta):
        require(
            np.array_equal(row["target"][j], x["target"])
            and np.array_equal(row["y"][j], x["gold"]),
            "target drift",
        )
        for k, seq in enumerate(x["suffixes"]):
            require(
                np.array_equal(row["question/ids"][j, k], list(seq) + [0] * (width - len(seq)))
                and row["end"][j, k] == len(seq) - 1
                and np.array_equal(
                    row["question/positions"][j, k], np.arange(width) + len(x["short"]) + 512
                ),
                "question drift",
            )
    keys = decode(row["keys"])
    query = row["query"]
    selected = row["dots"].argmax(2)
    require(
        query.dtype == np.float32
        and keys.shape == (n, 16, query.shape[-1])
        and query.shape[:2] == (n, 8)
        and np.allclose(np.linalg.norm(query, axis=2), 1, atol=1e-5)
        and np.allclose(query @ keys.swapaxes(-1, -2), row["dots"], rtol=1e-5, atol=2e-6)
        and np.array_equal(row["selected"], selected),
        "address drift",
    )
    for v in "AI" if stats is None else "AIM":
        bank = decode(row[v + "/bank"])
        require(
            bank.shape == keys.shape
            and np.array_equal(bank[np.arange(n)[:, None], selected], row[v + "/signal"]),
            "gather drift",
        )
    if stats is None:
        require(pins is None and "M/bank" not in row, "unexpected training input")
        return
    require(
        np.array_equal(bits(shift(row["I/bank"], stats)), row["M/bank"]), "corrected bank drift"
    )
    require(
        set(pins) == {f"{arm}/{fit}" for arm in ("L", "H", "KV") for fit in "FAI"}, "reader set"
    )
    for name, pin in pins.items():
        site = "L" if name.startswith("L/") else "H"
        for v in "AIM":
            k = f"{name}/{v}/"
            require(
                np.array_equal(row[k + "input"], digest_arrays(row[v + "/signal"]))
                and np.array_equal(row[k + "prefix"], row[site + "/clean"])
                and row[k + "weight"].tobytes().hex() == pin,
                "reader drift",
            )
            for h in ("input", "prefix", "logits", "weight"):
                require(row[k + h].shape == (1, 32) and row[k + h].dtype == np.uint8, "hash layout")
            score = {
                key[len(k) :]: val
                for key, val in row.items()
                if key.startswith(k)
                and key[len(k) :] not in ("input", "prefix", "logits", "weight")
            }
            require(all(val.shape == (n, 8) for val in score.values()), "score layout")
            y = row["y"]
            rival = score["other_id"]
            margin = score["gold"] - score["other"]
            expected = np.where(margin > 0, y, np.where(margin < 0, rival, np.minimum(y, rival)))
            require(
                (score["relative"] > 0).all()
                and (score["ce"] >= 0).all()
                and (rival != y).all()
                and (score["ties"] >= 1).all()
                and np.array_equal(score["top"], expected)
                and np.array_equal(score["top_logit"], np.maximum(score["gold"], score["other"]))
                and np.array_equal(score["margin"], margin)
                and (score["rival_id"] != y).all()
                and np.array_equal(score["gold"] - score["rival"], score["vs_rival"])
                and np.array_equal(score["gold"] - score["space"], score["vs_space"]),
                "score drift",
            )
