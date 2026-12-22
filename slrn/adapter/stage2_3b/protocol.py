"""Bind the 3B baseline to the final frozen 1.5B miss."""

import json

from ..bench import require
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..stage2_completion import protocol as prior
from ..stage2_fresh.inputs import digest

BASE = "0207e26dd5ec6a0b0778d890b8ea198598219172"
PLAN = "825beb0e4df0b66d6868e2195e58526c4ec5e3281a7274095845ecc8dfc93cad"
COMPLETION = "e6f95f98024fad13c72493a2e49d916067f148b123d4dc94d5027437df0b3cba"
DATA = "3b9457acced1779cb00f66026373be7ac5c24b3d90405930113a320bce2cd939"


def admit_completion(args):
    root = args.completion_run
    r, p = receipt(root, COMPLETION)
    parents = prior.admit_conditional(args)
    pilot, _, _, _, state = parents
    batches = {f"screen-{i}.npz" for i in range(8)}
    selection = json.loads((root / "selection.json").read_text())
    require(
        r["decision"] == "stop_for_review"
        and r["interpretation"] == "screen_miss"
        and r["frozen"]
        and r["end_explicit_1_5b_on_miss"]
        and not r["passed"]
        and not r["screen"]["passed"]
        and r["updates"] == r["teacher_calls"] == 0
        and r["validation"] is None
        and r["state_sha256"] == p["expected_state_sha256"] == state
        and set(r["files"]) == batches | {"manifest.json", "selection.json", "preflight.json"}
        and {f.name for f in root.glob("*.npz")} == batches
        and not any(root.glob("validation*"))
        and selection
        == {
            "files": {k: r["files"][k] for k in batches},
            "screen": r["screen"],
            "manifest_sha256": r["files"]["manifest.json"],
            "plan_sha256": r["plan_sha256"],
        }
        and p["conditional_sha256"] == prior.CONDITIONAL
        and p["source"] == sources("stage2_completion")
        and p["protocol_sha256"] == prior.PLAN
        and p["data_sha256"] == prior.DATA
        and digest(p["model"]) == p["model_sha256"]
        and all(p[k] == pilot[k] for k in ("model", "libraries", "device", "cuda")),
        "completion receipt drift",
    )
    return p, parents[1], parents[2], parents[3]
