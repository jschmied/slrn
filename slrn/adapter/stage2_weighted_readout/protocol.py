"""Re-admit the sealed primary result and the frozen model chain."""

import json

from ..bench import require
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_joint_readout.seals import recover
from ..stage2_paired_readout import protocol as pr
from ..stage2_readout_fit.protocol import STATE

ROOT = pr.ROOT
BASE = "dc36a1eb4b12e5a1a7a247068da4a6fad7466a29"
PLAN = "e3d0354cb6435d21194b5052f2b27c8996cfd310194d9f4f2a72a05c3020cf80"
PARENT = "26cd0309488485b76ce8672dad1761aae29e421de811031c6f16d4737b4d04cc"
SEAL = "8ef988ba5bbf604d08d0bfcdb9c88fffa711ef4a527c0fa643732e7dcbe10ba8"
PRIMARY = "f3c470a6fd70906e22e1b0f73ab0bf3f28f083131ad4df277a93971cf87c15ce"
RUN_PLAN = "93b2ed2d5e93c127a71fe482277fd01aefc42f754d0344f3a129e3b25c816a40"
DATA = "23503326739c6dc0303214978aed18624e2963f2eccd33a498df492224a41a2a"


def admit_parents(args):
    d = args.paired_readout
    r, p = receipt(d, PARENT)
    joint, *prior = pr.admit_parents(args)
    m = json.loads((d / "manifest.json").read_text())
    seal = json.loads((d / "L-seal.json").read_text())
    pin, l = recover(d, seal["deadline"])
    require(
        pin == SEAL == r["L_seal_sha256"]
        and r["L_report_sha256"] == PRIMARY == sha(d / "L-report.json")
        and len(r["files"]) == 65
        and sha(d / "plan.json") == r["plan_sha256"] == RUN_PLAN
        and r["decision"] == "stop_for_review"
        and r["worker_rc"] == 0
        and r["total_s"] <= 600
        and r["teacher_calls"] == 0
        and l["state_sha256"] == STATE
        and l["updates"] == r["updates"] == 256
        and l["labels"] == r["labels"] == 40960
        and l["predictions"] == r["predictions"] == 32768
        and l["retention"] == r["retention"]
        and p["base"] == pr.BASE
        and p["protocol_sha256"] == pr.PLAN
        and p["joint_readout_sha256"] == pr.PARENT
        and p["data_sha256"] == pr.DATA == digest(m)
        and all(sha(ROOT / k) == v for k, v in p["source"].items())
        and all(
            p[k] == joint[k]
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
        and len(l["budgets"]) == 53
        and max(l["times"]["fit"]) <= 15
        and sum(l["times"]["fit"]) <= 60,
        "paired receipt drift",
    )
    for stage in ("train", "fit"):
        s = json.loads((d / (stage + "-seal.json")).read_text())
        require(all(l["files"][k] == v for k, v in s["files"].items()), "parent evidence drift")
        if stage == "fit":
            require(s["weights"] == l["weights"] and s["fits"] == l["fits"], "parent fit drift")
        else:
            require(s["address"] == l["train_address"], "parent lookup drift")
    return p, *prior, m
