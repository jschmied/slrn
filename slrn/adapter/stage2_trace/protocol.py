"""Admit the frozen screen and reconstruct only the original development rows."""

from random import Random

import numpy as np

from ..addressing.inputs import SCREEN
from ..bench import Renderer, _draw, require
from ..h2_ridge.protocol import SITE
from ..interference.inputs import SELECTION, sources
from ..lm_read.inputs import receipt
from ..s1_data import counts, make_case
from ..stable_address.inputs import prepare
from ..stage2.inputs import DATA
from ..stage2.metrics import ARMS
from ..stage2.runner import PARENT

RUN = "2f4cdebe831da0fb575ca8bce1e4c9f85d578e140816cdcc3bccfbe4a744968f"
LIMIT = 600
SPACE = 220
SIZES = {"recoverable": 1018, "shared_miss": 793, "all_correct": 57, "mixed": 180}


def groups(old):
    correct = {a: old[a + "/64/top"] == old["gold"] for a in ARMS}
    fresh_miss = ~(correct["A"] | correct["B"] | correct["C"])
    resolved = fresh_miss & correct["KV"]
    shared = fresh_miss & ~correct["KV"]
    hits = np.logical_and.reduce(list(correct.values()))
    return {
        "recoverable": resolved,
        "shared_miss": shared,
        "all_correct": hits,
        "mixed": ~(fresh_miss | hits),
    }


def admit_run(root):
    r, p = receipt(root, RUN)
    require(
        p["source"] == sources("stage2")
        and p["data_sha256"] == DATA
        and p["parent"] == PARENT
        and p["screen"] == SCREEN
        and p["selection"] == SELECTION
        and p["site"] == SITE
        and r["decision"] == "diagnose_write_carry_readout"
        and r["frozen"]
        and r["slot_hits"] == r["questions"] == 2048
        and r["kv_bytes"] == 8192,
        "stage 2 drift",
    )
    with np.load(root / "scores.npz", allow_pickle=False) as archive:
        old = dict(archive)
    require({k: int(m.sum()) for k, m in groups(old).items()} == SIZES, "outcome strata drift")
    return r, p, old


def development(tok, prior, old):
    renderer = Renderer(tok)
    require(
        renderer.encode(" ") == (SPACE,)
        and SPACE not in renderer.values
        and np.array_equal(old["values"], renderer.values),
        "vocabulary drift",
    )
    (period,) = renderer.encode(".")
    cases = []
    for i in range(256):
        h = _draw(16, i, "dev", Random(f"slrn-s2/85/dev/{i}"))
        cases.append(make_case(i, h, renderer.render(h), period))
    Random(86).shuffle(cases)
    writers, meta = prepare(tok, cases)
    require(
        dict(counts(cases), writer=meta) == prior["data"]["dev"]
        and np.array_equal(old["index"], [c.index for c in cases])
        and np.array_equal(old["target"], [c.history.queries for c in cases])
        and np.array_equal(old["gold"], old["values"][[c.row.targets for c in cases]]),
        "dev history drift",
    )
    return cases, writers
