"""Pin the pre-registration and re-admit the earlier evidence chain."""

import json

from ..bench import require
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_readout_fit import protocol as rf

ROOT = rf.ROOT
BASE = "5db98b189cb3fc91f2f994e2431a72953d8bac2f"
PLAN = "76a1a5695985c41b5d287eae2f3ad21592ab06f05cdf74f106ea3666807919a0"
PARENT = "3dc3a9758957e09af91db4af52bd49d6d5d0cce2c5e24247664d68b41a1fbf54"
DATA = "5ba1ed987fbcfcaab15a9edc84c35e18bf233516e9ef722d3ff9b15a6fb848eb"


def admit_parents(args):
    d = args.readout_fit
    r, p = receipt(d, PARENT)
    wm, *prior = rf.admit_parents(args)
    m = json.loads((d / "manifest.json").read_text())
    require(
        p["base"] == rf.BASE
        and p["protocol_sha256"] == rf.PLAN
        and p["data_sha256"] == rf.digest(m) == rf.DATA
        and p["decomposition_sha256"] == rf.DECOMPOSITION
        and all(sha(ROOT / k) == v for k, v in p["source"].items())
        and all(
            wm[k] == p[k]
            for k in (
                "model",
                "model_sha256",
                "libraries",
                "device",
                "cuda",
                "readers",
                "probes_sha256",
                "common_sha256",
                "ratio",
                "scale",
            )
        )
        and r["decision"] == "stop_for_review"
        and len(r["files"]) == 52
        and r["total_s"] <= 600
        and r["frozen_backbone_and_references"]
        and r["parity"]
        and r["bypass"]
        and r["state_sha256"] == rf.STATE
        and r["updates"] == 384
        and r["teacher_calls"] == 0
        and all(
            r[k]["hits"] == r[k]["total"] == 2048 and r[k]["ties"] == 0
            for k in ("address", "train_address")
        ),
        "readout parent drift",
    )
    for stage in ("train", "fit"):
        s = json.loads((d / (stage + "-seal.json")).read_text())
        require(
            all(r["files"][k] == v for k, v in s["files"].items())
            and s["budgets"] == r["budgets"][stage],
            "parent seal drift",
        )
        if stage == "fit":
            require(s["weights"] == r["weights"] and s["fits"] == r["fits"], "parent fit drift")
    return p, *prior, m
