"""Pin all prior outputs. Materialize only calibration and dev."""

import numpy as np

from ..addressing.inputs import development, indices
from ..addressing.polarity import ARMS
from ..bench import Renderer, require
from ..direct_panel.protocol import DIRECT, LM, RANKS
from ..h2_ridge.protocol import MAX_BYTES, SITE, check_workload
from ..h2_ridge.protocol import specification as previous
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..s1_data import counts, make_case, sample
from ..site_scale.protocol import PANEL
from ..stable_address.inputs import prepare

RIDGE = "ac74220cfc4ca4466ba831915dfe0f066e7a2b2dfd2f61e52fa80f14d5531597"
CELLS = ("DD", "DR", "RD", "RR", "DRM")
CONTROLS = ("shuffle", "wrong", "edited")
TOL = 1e-5
PINS = {
    "site_sha256": SITE,
    "panel_sha256": PANEL,
    "direct_sha256": DIRECT,
    "lm_sha256": LM,
    "ranks_sha256": RANKS,
}


def admit_ridge(root, common, site):
    r, p = receipt(root, RIDGE)
    writers = {k: common["data"]["writers"][k] for k in ("calibration", "train", "dev")}
    check_workload(r)
    require(
        p["common"] == common
        and p["source"] == sources("h2_ridge")
        and all(p[k] == v for k, v in previous(site, writers).items())
        and all(r[k] == p[k] == v for k, v in PINS.items())
        and r["decision"] == "stop_for_review"
        and all(
            r[k]
            for k in ("diagnostic_only", "baseline_verified", "substitution_verified", "frozen")
        )
        and r["total_s"] <= p["timeout_s"] == 900
        and len(r["files"]) == 24
        and r["artifact_bytes"] < MAX_BYTES
        and all(
            r["fits"][a]["scale"] == r["checks"][a]["scale"] == site["fits"][a + "-H2"]["scale"]
            and r["checks"][a]["direct_weight_sha256"] == site["files"][a + "-H2.safetensors"]
            and r["fits"][a]["steps"] == 236
            for a in ARMS
        ),
        "ridge receipt drift",
    )
    return r


def inputs(tok, common, old):
    data = common["data"]
    manifest = data["manifest"]
    dev, _ = development(tok, manifest)
    for k, v in indices(dev).items():
        require(np.array_equal(v, old[k]), "dev manifest drift")
    renderer = Renderer(tok)
    (period,) = renderer.encode(".")
    cal = []
    for i in range(64):
        h = sample("calibration", i)
        cal.append(make_case(i, h, renderer.render(h), period))
    require(counts(cal) == manifest["data"]["calibration"], "calibration drift")
    sets = {"calibration": cal, "dev": dev}
    writers, meta = {}, {}
    for k, cases in sets.items():
        writers[k], meta[k] = prepare(tok, cases)
        require(meta[k] == data["writers"][k], "writer plan drift")
    return sets, writers, meta


def specification(ridge, writers):
    return {
        **PINS,
        "ridge_sha256": RIDGE,
        "ridge_revision": "195eaed6fa66a404627adb200e98b31b5d3a3d29",
        "heads": list(ARMS),
        "cells": list(CELLS),
        "writers": writers,
        "scales": {a: ridge["checks"][a]["scale"] for a in ARMS},
        "matched_scales": {a: ridge["checks"][a]["norm_check"]["scale"] for a in ARMS},
        "site": "after_final_norm",
        "ridge": 1 / 16,
        "relative_tolerance": TOL,
        "rebound": "C, U[permutation], target z",
        "joint": "C[permutation], U[permutation], target y",
        "matched_controls": list(CONTROLS),
        "updates": 0,
        "train_passes": 0,
        "dev_passes": 100,
        "baseline_passes": 61,
        "max_bytes": MAX_BYTES,
        "diagnostic_only": True,
        "draws": 10000,
        "bootstrap_seed": 65,
    }
