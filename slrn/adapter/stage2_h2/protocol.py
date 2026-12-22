"""Only the four predeclared H2 fits can use the original screen inputs."""

import numpy as np
from safetensors.torch import load_file

from ..bench import require
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..stage2.metrics import CONTROLS
from ..stage2_swap.protocol import TRACE, admit_pair
from ..stage2_trace.protocol import RUN

SWAP = "e1cb4903173d8b3a9e155004f4d5c2a9f3f06b1c746d2ea945ec3bce99278097"
FITS = ("NC", "FC", "NL", "FL")
CHECKS = (64, 256)
SIDES = ("original", "edited", *CONTROLS)
DRAWS = 10000


def admit_inputs(screen, trace, swap):
    native, prior, old = admit_pair(screen, trace)
    result, p = receipt(swap, SWAP)
    require(
        p["stage2_sha256"] == RUN
        and p["trace_sha256"] == TRACE
        and p["source"] == sources("stage2_swap")
        and p["dev"] == prior["data"]["dev"]
        and all(p[k] == prior[k] for k in ("device", "cuda", "libraries", "model"))
        and result["frozen"]
        and result["replayed"]
        and result["updates"] == 0
        and result["decision"] == "stop_for_review"
        and result["questions"] == 2048,
        "swap provenance drift",
    )
    with np.load(swap / "swap.npz", allow_pickle=False) as archive:
        for k in ("gold", "index", "values", "target"):
            require(np.array_equal(archive[k], old[k]), "swap history drift")
    old["A_weight"] = load_file(screen / "A.safetensors", device="cpu")["weight"]
    old["A_losses"] = native["arms"]["A"]["train_ce"]
    return native, prior, old
