"""Require the complete contextual-writer diagnostic and all upstream receipts."""

import json

import numpy as np

from ..bench import require
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_replication.protocol import PINS
from ..stage2_task_search.protocol import ROOT
from ..stage2_writer_position import protocol as wp
from ..stage2_writer_position.experiment import budget, collect
from ..stage2_writer_position.inference import digest_arrays

BASE = "cc9e46b16cc2ddcfb18f2da0e612d2a38d47e980"
PLAN = "341aa63766fa2d54c7ccde2668f6d31c095127b2f1b530413059a21eb2db9a67"
WRITER = "5c523607ce2619bc44213145bf00068929f5f03e73d61a0ea2016a05fa822ef4"
DATA = "08186e086c35a247f92d514b543f3723b1e860ae92837376a0fc4d8a1de24ce6"


def admit_parents(args):
    require(
        sha(ROOT.parents[1] / "docs/adapter-stage2-independent-writer.md") == PLAN,
        "registration drift",
    )
    d = args.writer_position
    r, p = receipt(d, WRITER)
    prior = wp.admit_parents(args)
    m = json.loads((d / "manifest.json").read_text())
    require(
        r["decision"] == "stop_for_review"
        and r["parity"]
        and r["bypass"]
        and r["updates"] == r["teacher_calls"] == 0
        and r["frozen"]
        and r["total_s"] <= 600
        and len(r["files"]) == 21
        and r["predictions"] == 24576
        and r["address"]["hits"] == 2048
        and len(r["budgets"]) == len(r["eval_s"]) == 16
        and p["protocol_sha256"] == wp.PLAN
        and p["compass_sha256"] == wp.COMPASS
        and digest(m) == p["data_sha256"] == wp.DATA
        and p["readers"] == {k: PINS[k] for k in ("L", "H", "KV")}
        and all(
            p[k] == prior[0][k]
            for k in ("libraries", "device", "cuda", "model", "common_sha256", "probes_sha256")
        )
        and all(sha(ROOT / k) == v for k, v in p["source"].items()),
        "writer-position lineage drift",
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
        and all(checks[c] == digest_arrays(a[c + "/bank"][:16]).tobytes().hex() for c in "AD"),
        "writer control drift",
    )
    return (*prior, m)
