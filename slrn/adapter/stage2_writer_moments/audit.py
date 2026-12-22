"""Reconstruct retained records, addressing and reader bindings from saved arrays."""

import numpy as np

from ..bench import require
from ..stage2_independent_writer.audit import validate as validate_original
from ..stage2_independent_writer.inputs import extract
from ..stage2_single_fact.audit import decode
from ..stage2_single_fact.inference import bits
from ..stage2_value_position.inference import digest_arrays
from .inference import SITES
from .moments import transform


def validate_calibration(a, meta):
    require(all(np.isfinite(v).all() for v in a.values()), "nonfinite calibration")
    require(
        np.array_equal(a["index"], [x["index"] for x in meta])
        and np.array_equal(a["A/bank"][:, 0], a["I/bank"][:, 0]),
        "calibration order or parity",
    )
    width = max(len(x["long"]) for x in meta)
    for c in ("A", "I"):
        require(
            a[c + "/bank"].shape[:2] == (len(meta), 16) and a[c + "/write_s"][0] > 0,
            "calibration bank",
        )
        for j, x in enumerate(meta):
            require(
                np.array_equal(a[c + "/positions"][j], np.arange(width)), "calibration positions"
            )
            if c == "A":
                require(
                    np.array_equal(a["A/slots"][j], x["slots16"])
                    and np.array_equal(
                        a["A/ids"][j], list(x["short"]) + [0] * (width - len(x["short"]))
                    ),
                    "calibration contextual input",
                )
            else:
                for k, seq in enumerate(x["independent"]):
                    require(
                        tuple(seq) == extract(x, k, x["stem_lengths"][k])
                        and a["I/slots"][j, k] == len(seq) - 2
                        and np.array_equal(a["I/ids"][j, k], list(seq) + [0] * (width - len(seq))),
                        "calibration isolated input",
                    )


def validate(a, meta, stats):
    validate_original(a, meta)
    n = len(meta)
    selected = a["selected"]
    keys = decode(a["keys"])
    for cell in ("M", "S"):
        require(
            np.array_equal(bits(transform(a["I/bank"], stats, cell)), a[cell + "/bank"])
            and a[cell + "/transform_s"].shape == (1,)
            and a[cell + "/transform_s"][0] > 0,
            "corrected bank drift",
        )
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
