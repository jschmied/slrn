"""Verify the frozen branch through the two compass panels."""

import json

from ..bench import require
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_compass import protocol as co
from ..stage2_fresh.inputs import digest
from ..stage2_replication.protocol import PINS
from ..stage2_task_search.protocol import ROOT

BASE = "b44c1425b09d1d83f19636987f7798f67a949f8c"
PLAN = "6a4df5c1e2ccf2070c332652abf7a4b55b9d2cc2b165e5e7fcd966e775520bcb"
COMPASS = "a7b518e1c095938316a63777a459a0c145f423de3118617f59d7028e36f9930e"
DATA = "95c2e1a268262ebd54754e62d7fbba27954f8ab02e8c7db8b296359d3e582b35"


def admit_parents(args):
    require(
        sha(ROOT.parents[1] / "docs/adapter-stage2-writer-position.md") == PLAN,
        "registration drift",
    )
    r, p = receipt(args.compass, COMPASS)
    ts, fresh, inter, repl, search = co.admit(args)
    compass = json.loads((args.compass / "manifest.json").read_text())
    require(
        r["decision"] == "stop_for_review"
        and r["interpretation"] == "diagnostic_only"
        and r["teacher_calls"] == r["updates"] == 0
        and r["frozen"]
        and r["total_s"] <= 600
        and len(r["files"]) == 33
        and len(r["results"]) == 2
        and p["protocol_sha256"] == co.PLAN
        and p["task_search_sha256"] == co.SEARCH
        and digest(compass) == p["data_sha256"] == co.DATA
        and all(sha(ROOT / k) == h for k, h in p["source"].items())
        and all(p[k] == ts[k] for k in ("models", "expected_states", "libraries", "device", "cuda"))
        and all(r["states"][k]["state_sha256"] == v for k, v in ts["expected_states"].items()),
        "compass lineage drift",
    )
    for j, row in enumerate(r["results"]):
        seal = json.loads((args.compass / f"selection-{j}.json").read_text())
        require(
            seal["result"] == row
            and row["panel"] == j
            and len(seal["budgets"]) == 12
            and all(b["admitted"] for b in seal["budgets"]),
            "compass seal drift",
        )
    for reader, path in (
        ("L", args.intermediate / "L.safetensors"),
        ("H", args.h2 / "FC256.safetensors"),
        ("KV", args.site_scale / "COMMON-H2.safetensors"),
    ):
        require(sha(path) == PINS[reader], "reader drift")
    plan = json.loads((args.replication / "plan.json").read_text())
    return plan, fresh, inter, repl, search, compass
