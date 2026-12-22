"""Reconstruct retained records, addressing and reader bindings from saved arrays."""

import numpy as np

from ..bench import require
from ..stage2_single_fact.audit import decode
from ..stage2_value_position.inference import digest_arrays
from .inference import CELLS, SITES
from .inputs import extract


def validate(a, meta):
    require(all(np.isfinite(v).all() for v in a.values()), "nonfinite evidence")
    n = len(meta)
    width = max(len(x["long"]) for x in meta)
    qw = max(len(s) for x in meta for s in x["suffixes"])
    for j, x in enumerate(meta):
        require(
            a["index"][j] == x["index"]
            and np.array_equal(a["y"][j], x["gold"])
            and np.array_equal(a["target"][j], x["16"]["target"])
            and np.array_equal(np.array(x["slots"])[a["target"][j]], x["64"]["target"]),
            "background drift",
        )
        for k, seq in enumerate(x["suffixes"]):
            require(
                np.array_equal(a["question/ids"][j, k], list(seq) + [0] * (qw - len(seq)))
                and a["end"][j, k] == len(seq) - 1
                and np.array_equal(
                    a["question/positions"][j, k], np.arange(qw) + len(x["short"]) + 512
                ),
                "question drift",
            )
        short, long = x["short"], x["long"]
        mapping = np.array(x["positions"])
        src, dst = np.array(x["slots16"]), np.array(x["slots64"])
        require(
            len(mapping) == len(short)
            and (np.diff(mapping) > 0).all()
            and np.array_equal(mapping[: x["header"]], np.arange(x["header"]))
            and np.array_equal(mapping[src], dst)
            and np.array_equal(np.array(long)[mapping], short),
            "map drift",
        )
        start = x["header"]
        for u, v in zip(src, dst, strict=True):
            require(
                np.array_equal(mapping[start : u + 2], np.arange(start, u + 2) + v - u),
                "misplaced piece",
            )
            start = u + 2
        for c in CELLS:
            require(np.array_equal(a[c + "/positions"][j], np.arange(width)), "position drift")
            if c == "I":
                require(len(x["independent"]) == len(x["stem_lengths"]) == 16, "record count")
                for k, row in enumerate(x["independent"]):
                    require(
                        tuple(row) == extract(x, k, x["stem_lengths"][k])
                        and np.array_equal(a["I/ids"][j, k], list(row) + [0] * (width - len(row)))
                        and a["I/slots"][j, k] == len(row) - 2,
                        "isolated input drift",
                    )
            else:
                tokens = long if c == "D" else short
                require(
                    np.array_equal(a[c + "/ids"][j], list(tokens) + [0] * (width - len(tokens)))
                    and np.array_equal(a[c + "/slots"][j], dst if c == "D" else src),
                    "contextual layout",
                )
    first = a["selected"] == 0
    require(
        np.array_equal(a["A/bank"][:, 0], a["I/bank"][:, 0])
        and np.array_equal(a["A/signal"][first], a["I/signal"][first]),
        "first-row drift",
    )
    require(
        all(a[c + "/write_s"].shape == (1,) and a[c + "/write_s"][0] > 0 for c in CELLS),
        "invalid writer cost",
    )
    keys = decode(a["keys"])
    query = a["query"]
    dots = a["dots"]
    selected = dots.argmax(2)
    require(
        query.dtype == np.float32
        and keys.shape == (n, 16, query.shape[-1])
        and np.allclose(np.linalg.norm(query, axis=2), 1, atol=1e-5)
        and np.allclose(query @ keys.swapaxes(-1, -2), dots, rtol=1e-5, atol=2e-6)
        and np.array_equal(selected, a["selected"]),
        "address drift",
    )
    for cell in CELLS:
        bank = decode(a[cell + "/bank"])
        signal = a[cell + "/signal"]
        require(
            bank.shape == keys.shape
            and np.array_equal(bank[np.arange(n)[:, None], selected], signal),
            "gather drift",
        )
        for arm, site in SITES.items():
            key = cell + "/" + arm + "/"
            require(
                np.array_equal(a[key + "input"], digest_arrays(signal))
                and np.array_equal(a[key + "prefix"], a[site + "/clean"]),
                "reader binding drift",
            )
            for name in ("input", "prefix", "logits"):
                h = a[key + name]
                require(h.shape == (1, 32) and h.dtype == np.uint8, "hash layout")
            for name in (
                "top",
                "ce",
                "relative",
                "gold",
                "space",
                "rival",
                "rival_id",
                "vs_rival",
                "vs_space",
            ):
                require(a[key + name].shape == (n, 8), "score layout")
            require(
                (a[key + "ce"] >= 0).all()
                and (a[key + "relative"] > 0).all()
                and (a[key + "rival_id"] != a["y"]).all()
                and np.array_equal(a[key + "gold"] - a[key + "rival"], a[key + "vs_rival"])
                and np.array_equal(a[key + "gold"] - a[key + "space"], a[key + "vs_space"]),
                "score drift",
            )
