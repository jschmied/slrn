"""One fixed intervention and one fixed penalty. No fit or model choice."""

from ..bench import require
from ..h2_assignment.protocol import MAX_BYTES, PINS, RIDGE
from ..h2_assignment.protocol import specification as previous
from ..interference.inputs import sources
from ..lm_read.inputs import receipt

ASSIGNMENT = "89c86cf22b480ea5389c20557fa204703530dc93351a6c8f0a397679aaff4d1c"
LOW = 1 / 64
PATHS = ("DR", "RR", "DRM")
CELLS = (*PATHS, *("L" + k for k in PATHS))
CONDITIONS = ("original", "shuffle", "wrong", "edited", "row")


def admit_assignment(root, common, ridge):
    r, p = receipt(root, ASSIGNMENT)
    writers = {k: common["data"]["writers"][k] for k in ("calibration", "dev")}
    require(
        p["common"] == common
        and p["source"] == sources("h2_assignment")
        and all(p[k] == v for k, v in previous(ridge, writers).items())
        and all(r[k] == p[k] == v for k, v in (PINS | {"ridge_sha256": RIDGE}).items())
        and r["decision"] == "stop_for_review"
        and all(r[k] for k in ("diagnostic_only", "baseline_verified", "frozen"))
        and r["total_s"] <= p["timeout_s"] == 900
        and len(r["files"]) == 19
        and r["artifact_bytes"] < MAX_BYTES
        and r["updates"] == r["train_passes"] == 0
        and r["dev_passes"] == 100
        and sum(map(len, r["replay_sha256"].values())) == 392,
        "assignment receipt drift",
    )
    return r


def specification(ridge, writers):
    p = previous(ridge, writers)
    for k in ("rebound", "joint", "matched_controls"):
        del p[k]
    return p | {
        "assignment_sha256": ASSIGNMENT,
        "assignment_revision": "1cb94465df78332dc35f95dc405922da20dbed1b",
        "cells": list(CELLS),
        "conditions": list(CONDITIONS),
        "row": "replace only edited U[e] in original bank",
        "lower_ridge": LOW,
        "lower_precision": "FP64 dual solve, FP32 state and read",
        "lower_matched": "original calibration DD scaled norm",
        "baseline_passes": 70,
        "dev_passes": 133,
    }
