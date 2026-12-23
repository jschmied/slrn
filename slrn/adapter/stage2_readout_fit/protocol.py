"""Recheck the earlier frozen receipts without running either text task."""

import json

from ..bench import require
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_decomposition import protocol as dc
from ..stage2_forced_choice.protocol import MOMENTS
from ..stage2_fresh.inputs import digest
from ..stage2_task_search.protocol import ROOT

BASE = "ccbc2ad8953ab62d38e6e58e2c6d40f78522c7c6"
PLAN = "413a12fdb701acd3fb9b2e9556acb7f6380be0d7148f8a08717253d197745d66"
DECOMPOSITION = "97ff252e87b6da2d48fb5e78fd68a8790605ee956c538fa8118ca7d64db8731d"
DATA = "fd1441a2485747b2fa27e0f3219f91d91ae600916f7b44f56f0f7b6d1e2b6a25"
STATE = "25598202e02109ff4c45c0a6edeb58902a4396e172d6a6d327c49671eb7c67b8"


def admit_parents(args):
    d = args.decomposition
    r, p = receipt(d, DECOMPOSITION)
    prev, *prior = dc.admit(args)
    m = json.loads((d / "manifest.json").read_text())
    old, wm = receipt(args.writer_moments, MOMENTS)
    require(
        old["state_sha256"] == STATE
        and r["decision"] == "stop_for_review"
        and r["frozen"]
        and r["teacher_calls"] == r["updates"] == 0
        and r["total_s"] <= 600
        and len(r["files"]) == 103
        and p["base"] == dc.BASE
        and p["protocol_sha256"] == dc.PLAN
        and p["data_sha256"] == digest(m) == dc.DATA
        and p["forced_choice_sha256"] == dc.COMBINED
        and all(sha(ROOT / k) == v for k, v in p["source"].items())
        and all(
            p[k] == prev[k] for k in ("libraries", "models", "device", "cuda", "expected_states")
        ),
        "parent drift",
    )
    return wm, *prior, m
