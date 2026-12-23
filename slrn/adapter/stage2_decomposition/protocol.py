"""Admit the completed composition screen and both frozen text lineages."""

import json

from ..bench import require
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_forced_choice import experiment as fc
from ..stage2_forced_choice import metrics
from ..stage2_forced_choice import protocol as parent
from ..stage2_fresh.inputs import digest
from ..stage2_task_search.protocol import ROOT, STATES

BASE = "3a59464fbd2a51a0b62e263d31f74d3d221d1318"
PLAN = "924e1d1fdb3d45d8193a9d9743bd88ce97796f72c40b985340789279e8305315"
COMBINED = "fce162f4e4374f82fbedb8538dae20f535b5b7c9fcd1ab35ce280c3a418b63cc"
DATA = "cb765871fed5afed4b2e0d3d61fe1606f22e55a318d4a76ebce990958871e153"


def admit(args):
    require(
        sha(ROOT.parents[1] / "docs/adapter-stage2-decomposition.md") == PLAN, "registration drift"
    )
    d = args.forced_choice
    r, p = receipt(d, COMBINED)
    text, *prior = parent.admit(args)
    m = json.loads((d / "manifest.json").read_text())
    require(
        r["decision"] == "stop_for_review"
        and r["interpretation"] == "forced_choice_only"
        and r["frozen"]
        and r["teacher_calls"] == r["updates"] == 0
        and r["total_s"] <= 600
        and len(r["files"]) == 199
        and p["base"] == parent.BASE
        and p["protocol_sha256"] == parent.PLAN
        and p["data_sha256"] == digest(m) == parent.DATA
        and p["writer_moments_sha256"] == parent.MOMENTS
        and all(sha(ROOT / k) == v for k, v in p["source"].items())
        and all(p[k] == text[k] for k in ("libraries", "models", "device", "cuda"))
        and p["expected_states"] == STATES,
        "combined parent drift",
    )
    for i, size in enumerate(("1.5", "3")):
        s = json.loads((d / f"selection-{i}.json").read_text())
        replay = json.loads((d / f"preflight-{i}.json").read_text())
        initial = json.loads((d / f"initial-{size}.json").read_text())
        require(
            initial["state_sha256"] == r["states"][size]["state_sha256"] == STATES[size]
            and s["model"] == m["models"][i] == size
            and replay["original"] == replay["repeat"] == s["logits_sha256"][0]
            and len(s["eval_s"]) == len(s["budgets"]) == len(s["logits_sha256"]) == 96
            and all(b["admitted"] for b in s["budgets"])
            and all(sha(d / k) == v for k, v in s["files"].items())
            and metrics.recount(m, fc.collect(d, i)) == s["result"] == r["results"][i],
            "combined seal drift",
        )
    require(metrics.paired(r["results"]) == r["paired"], "combined resampling drift")
    return text, *prior, m
