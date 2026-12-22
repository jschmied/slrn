"""Pin every input through the frozen replication receipt."""

from ..bench import require
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..stage0 import PINS as MODELS
from ..stage2_fresh.inputs import digest
from ..stage2_replication.protocol import MANIFEST, PINS, references

BASE = "d2622da28533f58d79c1bfd2df00830c831702b2"
PLAN = "0cd6b1466df8ff5290a8b51697aed0a97198e2bf35ec2f75559b3348b7ac8e62"
REPLICATION = "3f3de352caa632fb2a722803cb3963223b97d54a172ad82ac3f52f65bebb6aa4"
DATA = "9ec10dfaab37288139bc49af2925e60ab180eade9dd44f6ffcec7ea5bb6df59e"


def parents(args):
    r, p = receipt(args.replication, REPLICATION)
    inter, fresh, _, _ = references(args)
    require(
        r["plan_sha256"] == "c2c1ddcf7edd58b9b0bac711fbe16d80425f8937e1ba35eeb5938da5646cfbec"
        and r["frozen"]
        and r["reference_ok"]
        and r["qualified"]["L"]
        and r["updates"] == r["teacher_calls"] == 0
        and r["decision"] == "stop_for_review"
        and p["source"] == sources("stage2_replication")
        and p["readers"] == PINS
        and digest(p["data"]) == MANIFEST
        and p["model"] == MODELS["1.5"]
        and all(
            p[k] == inter[k]
            for k in (
                "model",
                "libraries",
                "device",
                "cuda",
                "ratio",
                "calibration_sha256",
                "common_sha256",
                "probes_sha256",
            )
        ),
        "replication drift",
    )
    return p, fresh, inter["data"]
