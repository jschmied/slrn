"""Admit the sealed frozen writer study and both text model lineages."""

import json

from ..bench import require
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_task_search.protocol import ROOT, STATES
from ..stage2_writer_moments import protocol as wm
from ..stage2_writer_moments.experiment import verify_seal
from ..stage2_writer_position.protocol import COMPASS

BASE = "52fd36eff9445b999872652166ce49aa01d78971"
PLAN = "aad8561073cc1809c0fd2b515c35066cfd180d01abff729e831af2874e4cc901"
MOMENTS = "3aec2e3956d478c2325864a4b0d15dd32a2cd7313f8336a079f63879326a8124"
DATA = "b0df83b510bae34f249f94df1bcf6728ea777b9c620af9a2e6bf1d72a47fd0e2"


def admit(args):
    require(
        sha(ROOT.parents[1] / "docs/adapter-stage2-forced-choice.md") == PLAN, "registration drift"
    )
    d = args.writer_moments
    r, p = receipt(d, MOMENTS)
    prev, *inputs = wm.admit_parents(args)
    _, text = receipt(args.compass, COMPASS)
    manifest = json.loads((d / "manifest.json").read_text())
    require(
        r["decision"] == "stop_for_review"
        and r["frozen"]
        and r["parity"]
        and r["bypass"]
        and r["updates"] == r["teacher_calls"] == 0
        and r["total_s"] <= 600
        and r["predictions"] == 30720
        and len(r["files"]) == 27
        and len(r["budgets"]) == 16
        and all(b["admitted"] for b in r["budgets"])
        and r["moment_seal_sha256"] == sha(d / "calibration.json")
        and p["protocol_sha256"] == wm.PLAN
        and p["independent_writer_sha256"] == wm.INDEPENDENT
        and p["data_sha256"] == wm.DATA == digest(manifest)
        and all(sha(ROOT / k) == v for k, v in p["source"].items())
        and all(p[k] == prev[k] == text[k] for k in ("libraries", "device", "cuda"))
        and text["expected_states"] == STATES,
        "moment lineage drift",
    )
    verify_seal(d, manifest)
    return text, *inputs, manifest
