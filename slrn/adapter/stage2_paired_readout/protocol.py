"""Re-admit the sealed primary result and the frozen model chain."""

import json

from ..bench import require
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_joint_readout import protocol as jr
from ..stage2_joint_readout.seals import recover
from ..stage2_readout_fit.protocol import STATE

ROOT = jr.ROOT
BASE = "ded578fc42a0c8768da9a45c99d0691a4c82a488"
PLAN = "7749c6866b4faa266ceb5a48c3ec449249728eeb6a3f1b51450d68c4c29dd9c8"
PARENT = "b4373f97e8f91055bd12cbc6e46f314e851a669a3407fd9779ff9b898565a579"
SEAL = "486532961db2b4092c5d280ccb0e32c18e9d4c3cbe1fcc8c446ac5e53682b982"
PRIMARY = "5a74c691fbb608f73fb736e1aa21a3a20890f9dd92539f9a766562b9c3235823"
DATA = "71c457986c91cec5cb356a29ca06a6393a4cc7dff89d8b7047f6b90449768b5a"


def admit_parents(args):
    d = args.joint_readout
    r, p = receipt(d, PARENT)
    rf, *prior = jr.admit_parents(args)
    m = json.loads((d / "manifest.json").read_text())
    seal = json.loads((d / "L-seal.json").read_text())
    pin, l = recover(d, seal["deadline"])
    require(
        pin == SEAL == r["L_seal_sha256"]
        and r["L_report_sha256"] == PRIMARY == sha(d / "L-report.json")
        and len(r["files"]) == 112
        and r["coverage"] == "complete"
        and r["decision"] == "stop_for_review"
        and r["worker_rc"] == 0
        and r["total_s"] <= 600
        and r["teacher_calls"] == 0
        and l["state_sha256"] == STATE
        and l["updates"] == 192
        and l["retention"] == r["retention"]
        and p["base"] == jr.BASE
        and p["protocol_sha256"] == jr.PLAN
        and p["readout_fit_sha256"] == jr.PARENT
        and p["data_sha256"] == jr.DATA == digest(m)
        and all(sha(ROOT / k) == v for k, v in p["source"].items())
        and all(
            p[k] == rf[k]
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
        and all(
            l[k]["hits"] == l[k]["total"] == n and l[k]["ties"] == 0
            for k, n in (("train_address", 2048), ("address", 4096))
        )
        and all(x["admitted"] for x in l["budgets"])
        and sum(l["times"]["fit"]) <= 45,
        "joint receipt drift",
    )
    for stage in ("train", "fit"):
        s = json.loads((d / (stage + "-seal.json")).read_text())
        require(all(l["files"][k] == v for k, v in s["files"].items()), "parent evidence drift")
        if stage == "fit":
            require(s["weights"] == l["weights"] and s["fits"] == l["fits"], "parent fit drift")
        else:
            require(s["address"] == l["train_address"], "parent lookup drift")
    return p, *prior, m
