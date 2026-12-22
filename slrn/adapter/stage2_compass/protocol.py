"""Check #89, including the frozen ancestry of both text snapshots."""

import json

from ..bench import require
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_task_search import protocol as ts

BASE = "8e815fc18b79333e4cca559292de82763780e229"
PLAN = "70c02f3a0b449405a92b312f309a210dbec933b18b7afe4a1b2110873009d89c"
SEARCH = "0790781a3a2b2a13ce75bd82a62305e20a424c6cb689e8f97500daf6be1e5c12"
DATA = "70a95397cbdc714119da1d0e01cb19dff191d027b5bd8feaba709064754b6252"


def admit(args):
    require(
        sha(ts.ROOT.parents[1] / "docs/adapter-stage2-compass.md") == PLAN, "registration drift"
    )
    d = args.task_search
    r, p = receipt(d, SEARCH)
    prev, fresh, inter, repl = ts.admit(args)
    old = json.loads((d / "manifest.json").read_text())
    require(
        r["decision"] == "stop_for_review"
        and r["interpretation"] == "no_pass"
        and r["nominated"] is None
        and r["skipped"] == []
        and len(r["results"]) == 4
        and r["teacher_calls"] == r["updates"] == 0
        and r["frozen"]
        and r["total_s"] <= 600
        and r["plan_sha256"] == "27f874650a6a8fe9e8d68c5d3522ab5f1a4f857873bb43e619589f4980b49b5d"
        and len(r["files"]) == 59
        and p["protocol_sha256"] == ts.PLAN
        and p["pilot_sha256"] == ts.PILOT
        and p["value_position_sha256"] == ts.VP
        and p["data_sha256"] == digest(old) == ts.DATA
        and all(sha(ts.ROOT / k) == h for k, h in p["source"].items())
        and all(p[k] == prev[k] for k in ("libraries", "device", "cuda"))
        and p["expected_states"] == ts.STATES
        and all(r["states"][k]["state_sha256"] == v for k, v in ts.STATES.items()),
        "ts1 receipt drift",
    )
    for j, row in enumerate(r["results"]):
        seal = json.loads((d / f"selection-{j}.json").read_text())
        require(
            seal["result"] == row
            and row["panel"] == j
            and not row["passed"]
            and len(seal["budgets"]) == 12
            and all(b["admitted"] for b in seal["budgets"]),
            "ts1 seal drift",
        )
    return p, fresh, inter, repl, old
