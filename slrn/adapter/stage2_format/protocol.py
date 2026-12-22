"""Only admit the completed explicit-reference miss at #82."""

from ..bench import require
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..stage2_composition.protocol import DATA as PILOT_DATA
from ..stage2_composition.protocol import PLAN as PILOT_PLAN
from ..stage2_composition.protocol import REPLICATION, parents
from ..stage2_fresh.inputs import digest

BASE = "761f0d4689a5c65e815e72b0ab9768dceba947ee"
PLAN = "bd9882b17b862338c7069d5b2c28444b3383d8edce60ee05ff0663b1e918367f"
COMP = "9884d26805488e37ec8bcf4735c141ee7f6c604bb3f9b02aecffb5b3ede1f3e7"
DATA = "136ecb9e81a808198a98c6f9d14dc9403c99b059463e86958b1a249feb27ddde"


def admit_pilot(args):
    r, p = receipt(args.composition, COMP)
    repl, fresh, inter = parents(args)
    expected = {f"ref-{j}.npz" for j in range(8)}
    require(
        r["decision"] == "stop_for_review"
        and r["interpretation"] == "reference_miss"
        and r["references"]["misses"] == ["explicit"]
        and not r["comparison_scored"]
        and r["frozen"]
        and r["updates"] == r["teacher_calls"] == 0
        and set(r["files"]) == expected | {"preflight.json", "manifest.json", "references.json"}
        and {f.name for f in args.composition.glob("*.npz")} == expected
        and not any(args.composition.glob("comparison*"))
        and p["source"] == sources("stage2_composition")
        and p["data_sha256"] == PILOT_DATA
        and p["protocol_sha256"] == PILOT_PLAN
        and p["replication_sha256"] == REPLICATION
        and digest(p["model"]) == p["model_sha256"]
        and all(
            p[k] == repl[k]
            for k in ("model", "libraries", "device", "cuda", "common_sha256", "probes_sha256")
        ),
        "composition receipt drift",
    )
    return p, fresh, inter, repl["data"]
