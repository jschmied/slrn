"""Match the complete frozen single-fact run before creating a new draw."""

import json
from pathlib import Path

from ..bench import require
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_composition.protocol import REPLICATION, parents
from ..stage2_fresh.inputs import digest
from ..stage2_single_fact import runner as sf
from .inputs import UNION

BASE = "0babeba6e8d7fb3872589f438d60247352e2e946"
PLAN = "135f600751e6c5ce374da104ea1418fac2c4b610bdf0545657c98dd059bb65c2"
DATA = "c9e47dd2eaf611c04a1155f31ddb2dcf76f4ebabda2f9e3448f1cf94f07ed26c"
SINGLE = "18a73331522835b53536293735e98dcd05aa0c9fac7acfe0b31a719b3f091068"


def admit_single(args):
    r, p = receipt(args.single_fact, SINGLE)
    root = Path(__file__).resolve().parents[1]
    require(
        r["plan_sha256"] == "9c28a51b8bfe425e154d115d8ec00477bb0faf55e020d26b40b4bc38fdf50b39"
        and r["frozen"]
        and r["parity"]
        and r["bypass"]
        and r["decision"] == "stop_for_review"
        and r["total_s"] <= 600
        and r["updates"] == r["teacher_calls"] == 0
        and len(r["files"]) == 102
        and len(r["budgets"]) == 16
        and all(b["admitted"] for b in r["budgets"])
        and p["protocol_sha256"]
        == sf.PLAN
        == sha(root.parents[1] / "docs/adapter-stage2-single-fact.md")
        and p["replication_sha256"] == REPLICATION
        and all(sha(root / k) == v for k, v in p["source"].items()),
        "single-fact receipt drift",
    )
    m = json.loads((args.single_fact / "manifest.json").read_text())
    require(
        digest(m) == p["data_sha256"] == sf.DATA and m["union"] == UNION and m["distinct"] == 13040,
        "single-fact manifest drift",
    )
    plan, fresh, inter = parents(args)
    require(
        all(
            p[k] == plan[k]
            for k in (
                "model",
                "libraries",
                "device",
                "cuda",
                "ratio",
                "scale",
                "model_sha256",
                "calibration_sha256",
                "common_sha256",
                "probes_sha256",
            )
        )
        and p["readers"] == {k: plan["readers"][k] for k in ("L", "KV")},
        "reader lineage",
    )
    return plan, fresh, inter
