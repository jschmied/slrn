"""Require the complete independent-writer diagnostic and all upstream receipts."""

import json

import numpy as np

from ..bench import require
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_independent_writer import protocol as iw
from ..stage2_independent_writer.experiment import collect
from ..stage2_replication.protocol import PINS
from ..stage2_task_search.protocol import ROOT
from ..stage2_writer_position.experiment import budget
from ..stage2_writer_position.inference import digest_arrays

BASE = "9439df5782bd1a6a3b52365e72da19847aa66811"
PLAN = "e1d085b7c1c03efcd9d6ed362abdce0f2b8f6ee411e85b9184f5046afb864f2e"
INDEPENDENT = "8a0cedd2c37bd178eeabaf773e2919fe7fde6689ea42912cf125bc7be11d2a1b"
DATA = "2e1d901bc4df45cdfa93544a8fcfa8e7e65852b7b3ca938c0419e0483ac68576"


def admit_parents(args):
    require(
        sha(ROOT.parents[1] / "docs/adapter-stage2-writer-moments.md") == PLAN,
        "registration drift",
    )
    d = args.independent_writer
    r, p = receipt(d, INDEPENDENT)
    prior = iw.admit_parents(args)
    m = json.loads((d / "manifest.json").read_text())
    require(
        r["decision"] == "stop_for_review"
        and r["parity"]
        and r["bypass"]
        and r["updates"] == r["teacher_calls"] == 0
        and r["frozen"]
        and r["total_s"] <= 600
        and len(r["files"]) == 21
        and r["predictions"] == 18432
        and r["address"]["hits"] == 2048
        and len(r["budgets"]) == len(r["eval_s"]) == 16
        and p["protocol_sha256"] == iw.PLAN
        and p["writer_position_sha256"] == iw.WRITER
        and digest(m) == p["data_sha256"] == iw.DATA
        and p["readers"] == {k: PINS[k] for k in ("L", "H", "KV")}
        and all(
            p[k] == prior[0][k]
            for k in ("libraries", "device", "cuda", "model", "common_sha256", "probes_sha256")
        )
        and all(sha(ROOT / k) == v for k, v in p["source"].items()),
        "independent writer lineage drift",
    )
    for i, row in enumerate(r["budgets"]):
        expected = budget(r["eval_s"][: i + 1], row["remaining_s"])
        require(
            row["admitted"] and all(row[k] == v for k, v in expected.items()), "writer budget drift"
        )
    a = collect(d, m)
    checks = json.loads((d / "controls.json").read_text())["checks"]
    require(
        np.array_equal(a["selected"], a["target"])
        and checks["L"] == checks["H"] == checks["KV"]
        and all(checks[c] == digest_arrays(a[c + "/bank"][:16]).tobytes().hex() for c in "ADI"),
        "writer control drift",
    )
    return (*prior, m)
