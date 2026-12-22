"""Locked cell order, input checks and registration for the direct-value panel."""

import numpy as np

from ..addressing.inputs import development, indices
from ..addressing.polarity import ARMS
from ..bench import Renderer, require
from ..direct_fit.runner import LM, RANKS
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..s1_data import BATCH, SEEDS, counts, make_case, sample

DIRECT = "2cd14df13dbb5af3b12e60e427f5e5ff34455c3841d0078490065959e1612dbd"
SAMPLE = "fbd0fe5639d0b3f70b9245885671c54ca529872d934ecf2d9a7a41d79ff1b8fc"
TINY = (0, 59, 102, 118)
LONG = (59, 118, 177, 220, 236)
GRID = (
    ("M", "linear"),
    ("L", "linear"),
    ("N", "linear"),
    ("H", "linear"),
    ("M", "random"),
    ("M", "double"),
    ("M", "factor"),
    ("M", "silu"),
    ("L", "factor"),
    ("L", "silu"),
    ("H", "factor"),
    ("H", "silu"),
)


def admit(root, common, screen):
    r, p = receipt(root, DIRECT)
    require(
        p["common"] == common
        and p["source"] == sources("direct_fit")
        and p["lm_sha256"] == r["lm_sha256"] == LM
        and p["ranks_sha256"] == r["ranks_sha256"] == RANKS
        and r["decision"] == "stop_for_review"
        and r["updates"] == 354
        and r["dev_passes"] == 40
        and len(r["files"]) == 10
        and r["questions"] == 4096
        and r["changed"] == 4088
        and all(r[k] for k in ("diagnostic_only", "indexed_replay", "stable_reproduced", "frozen"))
        and all(
            r["arms"][a]["steps"] == 118
            and r["arms"][a]["zero_verified"]
            and r["arms"][a]["calibration"] == screen["arms"][a]["calibration"]
            for a in ARMS
        ),
        "direct-fit receipt drift",
    )
    return r


def check_sample(cases):
    require(
        len(cases) == BATCH
        and [c.index for c in cases] == list(range(BATCH))
        and counts(cases)["sha256"] == SAMPLE,
        "overfit sample drift",
    )
    require(
        len({s for c in cases for s in c.row.suffixes}) == 128
        and len({y for c in cases for y in c.row.targets}) == 113,
        "overfit cue or label drift",
    )
    for i, c in enumerate(cases):
        for y, z, q in zip(c.row.targets, c.targets("wrong"), c.history.queries, strict=True):
            require(y != z and y != cases[i ^ 1].history.labels[q], "overfit control collision")


def datasets(tok, manifest, old):
    dev, _ = development(tok, manifest)
    for k, v in indices(dev).items():
        require(np.array_equal(v, old[k]), "development indices changed")
    renderer = Renderer(tok)
    (period,) = renderer.encode(".")
    sets = {"dev": dev}
    for split, n in (("train", 1888), ("calibration", 64)):
        cases = []
        for i in range(n):
            history = sample(split, i)
            cases.append(make_case(i, history, renderer.render(history), period))
        require(counts(cases) == manifest["data"][split], "history drift")
        sets[split] = cases
    check_sample(sets["train"][:BATCH])
    require(
        manifest["seeds"] == SEEDS and manifest["batch"] == 16 and manifest["updates"] == 118,
        "plan drift",
    )
    return sets


def specification():
    return {
        "tiny": [f"{s}-{k}" for s, k in GRID],
        "tiny_steps": list(TINY),
        "tiny_sha256": SAMPLE,
        "tiny_arm": "GADD",
        "tiny_passes": 85,
        "long": list(ARMS),
        "long_steps": list(LONG),
        "dev_passes": 28,
        "updates": 2124,
        "sites": {"M": 14, "L": 26, "N": 28, "H": "after_final_norm"},
        "seeds": {"train": 61, "W": 71, "A": 72, "bootstrap": 65},
        "draws": 10000,
        "diagnostic_only": True,
        "scale": "matched to original direct calibration per head",
        "hidden": 32,
        "min_hits": 122,
        "max_donor": 6,
        "min_switches": 122,
    }
