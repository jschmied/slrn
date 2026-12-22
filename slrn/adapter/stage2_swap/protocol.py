"""Inputs and fixed factorial design for the development-only intervention."""

from itertools import product

import numpy as np

from ..bench import require
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..stage2.metrics import ARMS
from ..stage2_trace.protocol import RUN, SIZES, admit_run

TRACE = "3deb2930feaba784396b6b370953260fd146a117987463ed4134fca9dd3dcc2f"
DIRECTIONS = ("KV", "A", "B")
STRENGTHS = ("KV", "A")
LOCATIONS = ("H", "L")
CELLS = tuple(product(DIRECTIONS, STRENGTHS, LOCATIONS))
SIDES = ("original", "shuffled")
PROBES = ("top", "ce", "gold", "space", "rival", "rival_id", "vs_rival", "vs_space")


def admit_pair(screen, trace):
    native, prior, old = admit_run(screen)
    r, p = receipt(trace, TRACE)
    require(
        p["stage2_sha256"] == RUN
        and p["source"] == sources("stage2_trace")
        and p["dev"] == prior["data"]["dev"]
        and p["strata"] == SIZES
        and all(p[k] == prior[k] for k in ("device", "cuda", "libraries", "model"))
        and p["scales"] == {a: native["arms"][a]["scale"] for a in ARMS}
        and r["decision"] == "stop_for_review"
        and r["replayed"]
        and r["frozen"]
        and r["updates"] == 0
        and r["batches"] == 16
        and r["questions"] == 2048,
        "trace provenance drift",
    )
    with np.load(trace / "trace.npz", allow_pickle=False) as archive:
        for k in ("index", "target", "values", "gold"):
            require(np.array_equal(archive[k], old[k]), "trace input drift")
        require(np.array_equal(archive["slot"], old["selected"]), "trace slot drift")
        for a in ARMS:
            for field in PROBES:
                old[f"{a}/trace/{field}"] = archive[f"stored/{a}/output/{field}"]
    return native, prior, old
