"""Fixed registration and pinned projection, case and writer receipts."""

from ..addressing.polarity import ARMS
from ..bench import require
from ..direct_panel.protocol import DIRECT, LM, RANKS, datasets
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..site_scale.protocol import PANEL
from ..site_scale.protocol import specification as site_spec
from ..stable_address.inputs import prepare

SITE = "3cb10750adae430163cee81a1165c417f8fb644ab2135bf7cda1c9b17893d84c"
CELLS = ("DD", "DR", "RD", "RR")
STEPS = (118, 220, 236)
CONTROLS = ("shuffle", "wrong", "edited")
CONTRASTS = {
    "DR-DD": (-1, 1, 0, 0),
    "RR-DR": (0, -1, 0, 1),
    "RD-DD": (-1, 0, 1, 0),
    "interaction": (1, -1, -1, 1),
    "RR-DD": (-1, 0, 0, 1),
}
MAX_BYTES = 600 * 1024**2


def admit_site(root, common):
    r, p = receipt(root, SITE)
    require(
        p["common"] == common
        and p["source"] == sources("site_scale")
        and all(p[k] == v for k, v in site_spec().items())
        and all(
            p[k] == r[k] == v
            for k, v in (
                ("panel_sha256", PANEL),
                ("direct_sha256", DIRECT),
                ("lm_sha256", LM),
                ("ranks_sha256", RANKS),
            )
        )
        and r["decision"] == "stop_for_review"
        and all(r[k] for k in ("diagnostic_only", "baseline_verified", "frozen"))
        and r["total_s"] <= p["timeout_s"] == 1500
        and len(r["files"]) == 40
        and r["updates"] == 2124
        and r["dev_passes"] == 67
        and r["train_passes"] == 12
        and r["questions"] == 4096
        and r["changed"] == 4088
        and r["train_questions"] == 15104
        and all(
            r["fits"][a + "-H2"]["site"] == "H"
            and r["fits"][a + "-H2"]["steps"] == 236
            and r["fits"][a + "-H2"]["scale"] == 2 * r["fits"][a + "-H1"]["scale"]
            for a in ARMS
        ),
        "site-scale receipt drift",
    )
    return r


def inputs(tok, common, old):
    data = common["data"]
    sets = datasets(tok, data["manifest"], old)
    writers, meta = {}, {}
    for split in ("calibration", "train", "dev"):
        writers[split], meta[split] = prepare(tok, sets[split])
        require(meta[split] == data["writers"][split], "writer plan drift")
    return sets, writers, meta


def specification(site, writers):
    return {
        "site_sha256": SITE,
        "site_revision": "dd9891cbf8e10bf37005bdbcd302f236b23016be",
        "heads": list(ARMS),
        "cells": list(CELLS),
        "steps": list(STEPS),
        "controls": list(CONTROLS),
        "contrasts": {k: list(v) for k, v in CONTRASTS.items()},
        "scales": {a: site["fits"][a + "-H2"]["scale"] for a in ARMS},
        "writers": writers,
        "site": "after_final_norm",
        "ridge": 1 / 16,
        "sensitivity": "DR original only, DD norm matched on calibration",
        "train_seed": 61,
        "bootstrap_seed": 65,
        "draws": 10000,
        "updates": 708,
        "dev_passes": 64,
        "train_passes": 12,
        "max_bytes": MAX_BYTES,
        "diagnostic_only": True,
    }


def check_workload(result):
    require(
        result["updates"] == 708
        and len(result["fits"]) == 3
        and result["train_passes"] == 12
        and result["dev_passes"] == 64
        and result["questions"] == 4096
        and result["changed"] == 4088
        and result["calibration_questions"] == 512
        and result["train_questions"] == 15104,
        "unexpected panel workload",
    )
