"""One fixed follow-up to the frozen H2 interference run."""

from ..bench import require
from ..h2_assignment.protocol import MAX_BYTES, PINS, RIDGE
from ..h2_interference.protocol import ASSIGNMENT, LOW, PATHS
from ..h2_interference.protocol import specification as previous
from ..interference.inputs import sources
from ..lm_read.inputs import receipt

INTERFERENCE = "7344b5ec5fbfbcbd1ac61ebaf17baca2ceb3dd469b326433a7bed599c9bf8ebb"
FINE = 1 / 256
OLD = tuple("L" + c for c in PATHS)
NEW = tuple("T" + c for c in PATHS)


def admit_interference(root, common, ridge):
    r, p = receipt(root, INTERFERENCE)
    writers = {k: common["data"]["writers"][k] for k in ("calibration", "dev")}
    pins = PINS | {"ridge_sha256": RIDGE, "assignment_sha256": ASSIGNMENT}
    require(
        p["common"] == common
        and p["source"] == sources("h2_interference")
        and all(p[k] == v for k, v in previous(ridge, writers).items())
        and all(r[k] == p[k] == v for k, v in pins.items())
        and r["decision"] == "stop_for_review"
        and all(r[k] for k in ("diagnostic_only", "baseline_verified", "frozen"))
        and r["total_s"] <= p["timeout_s"] == 900
        and len(r["files"]) == 22
        and r["artifact_bytes"] < MAX_BYTES
        and r["updates"] == r["train_passes"] == 0
        and r["dev_passes"] == 133
        and sum(map(len, r["replay_sha256"].values())) == 516,
        "interference receipt drift",
    )
    return r


def specification(ridge, writers):
    return previous(ridge, writers) | {
        "interference_sha256": INTERFERENCE,
        "interference_revision": "03bdb969b98fc721fbf005104cf2b1359af75aa1",
        "cells": [*OLD, *NEW],
        "comparison": {"L": LOW, "T": FINE},
        "sensitivity": "original read, stored state spectral norm and relative gain",
        "common_hits": "originally correct under both penalties within path",
        "baseline_passes": 133,
        "dev_passes": 187,
    }
