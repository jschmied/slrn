"""Fixed design and parent receipt. The original panel remains byte-pinned."""

from ..addressing.polarity import ARMS
from ..bench import require
from ..direct_panel.protocol import DIRECT, LM, RANKS
from ..direct_panel.protocol import specification as parent_spec
from ..interference.inputs import sources
from ..lm_read.inputs import receipt

PANEL = "c37e6e4f0d6b286a0ad74c549a88e827ab14d091235b0def298c956c7e1811c7"
CELLS = ("M1", "M2", "H1", "H2")
STEPS = (118, 220, 236)
CONTROLS = ("shuffle", "wrong", "edited")
# Coefficients in CELLS order. Apply these to rows before resampling.
CONTRASTS = {
    "M2-M1": (-1, 1, 0, 0),
    "H1-M1": (-1, 0, 1, 0),
    "H2-H1": (0, 0, -1, 1),
    "H2-M2": (0, -1, 0, 1),
    "interaction": (1, -1, -1, 1),
}
MAX_BYTES = 600 * 1024**2


def specification():
    return {
        "panel_sha256": PANEL,
        "panel_revision": "c130b0b5e34e651b12d07023c2ced8411aef08a5",
        "heads": list(ARMS),
        "cells": list(CELLS),
        "steps": list(STEPS),
        "controls": list(CONTROLS),
        "contrasts": {k: list(v) for k, v in CONTRASTS.items()},
        "sites": {"M": 14, "H": "after_final_norm"},
        "scale": "per-head original direct ratio times 1 or 2",
        "train_seed": 61,
        "bootstrap_seed": 65,
        "draws": 10000,
        "updates": 2124,
        "dev_passes": 67,
        "train_passes": 12,
        "max_bytes": MAX_BYTES,
        "diagnostic_only": True,
    }


def admit_panel(root, common, direct):
    r, p = receipt(root, PANEL)
    require(
        p["common"] == common
        and p["source"] == sources("direct_panel")
        and all(p[k] == v for k, v in parent_spec().items())
        and all(
            p[k] == r[k] == v
            for k, v in (("direct_sha256", DIRECT), ("lm_sha256", LM), ("ranks_sha256", RANKS))
        )
        and r["decision"] == "stop_for_review"
        and all(r[k] for k in ("diagnostic_only", "baseline_verified", "frozen"))
        and r["total_s"] <= p["timeout_s"] == 1500
        and len(r["files"]) == 47
        and r["updates"] == 2124
        and r["dev_passes"] == 28
        and r["tiny_passes"] == 85
        and r["questions"] == 4096
        and r["changed"] == 4088
        and r["train_questions"] == 15104
        and all(
            r["fits"][a]["scale"] == direct["arms"][a]["calibration"]["scale"]
            and r["fits"][a]["steps"] == STEPS[-1]
            and r["fits"][a]["site"] == "M"
            and r["fits"][a]["kind"] == "linear"
            for a in ARMS
        ),
        "direct-panel receipt drift",
    )
    return r
