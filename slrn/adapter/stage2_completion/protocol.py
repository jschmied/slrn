"""Only admit the completed #84 conditional screen miss."""

import json

from ..bench import require
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..stage2_conditional import protocol as prior
from ..stage2_fresh.inputs import digest

BASE = "9de197122ecaedd15f8e570270fbeb7456fd0ed6"
PLAN = "7f8c54cff36b3507f968ef28a1b05d9e2e0b4ea3ada10b880bc99dc457587ab0"
CONDITIONAL = "dd92a605505d217ac3972bfc222f40b716723e942bb6bab2f74f9e807efa0508"
DATA = "b5b8f5ad7dc3e046b36ecc77c92dece9a5e919acbce7b00a599446e86f6d5959"


def admit_conditional(args):
    root = args.conditional_run
    r, p = receipt(root, CONDITIONAL)
    parents = prior.admit_format(args)
    pilot, _, _, _, state = parents
    batches = {f"screen-{i}.npz" for i in range(8)}
    selection = json.loads((root / "selection.json").read_text())
    require(
        r["decision"] == "stop_for_review"
        and r["interpretation"] == "screen_miss"
        and r["frozen"]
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
        and p["format_sha256"] == prior.FORMAT
        and p["source"] == sources("stage2_conditional")
        and p["protocol_sha256"] == prior.PLAN
        and p["data_sha256"] == prior.DATA
        and digest(p["model"]) == p["model_sha256"]
        and all(p[k] == pilot[k] for k in ("model", "libraries", "device", "cuda")),
        "conditional receipt drift",
    )
    return parents
