"""Pinned protocol constants, arm families and source admission for Step 2."""

from ..bench import require
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_fresh.protocol import RATIO
from ..stage2_task_search.protocol import ROOT
from ..stage2_trace.protocol import LIMIT

BASE = "fc14a405c433e480c2bd033264e6daf7e7fdf030"
REGISTRATION = "3954c11586d780c21da9cc670a3c472b635a2f38"
PLAN = "b184170d1af9df410f22f5adf7268af1c39143e2453989792773388f93108cb6"
VALUES = "b99f7ccef88dda49b3da980ba9483c8ef02ac717e7883a69e53e1a3c8af548b7"
STEP1_DATA = "7d0d0eea99e94d2dff780c2d227a9f622cb170e11ed5b2a3d33a4b807fbd0fc3"
N_TRAIN_WORDS_SHA = "8dbe442d2dc290efbd05114b4a4bbd0298dfd8d77fdfb93d4d7a6b25761a4b9b"

PRIMARY_DEPTH = 10
SECONDARY_DEPTH = 14
DEPTHS = (PRIMARY_DEPTH, SECONDARY_DEPTH)
SLOT = 44
SHORT_SLOT = 8
SHORT_LEN = 9
PREFIX_LEN = 46

N_TRAIN = 256
TRAIN_NUMBERS = (200, 201, 202, 203)
SPLIT_SEED = 190
FIT_SEED = 191
BOOTSTRAP_SEED = 192

STEPS = 256
BATCH = 64
RES_RANK = 64
KV_RANK = 10
FIT_CAP_S = 90.0

PRIMARY_ARMS = ("RES-DIRECT", "RES-RECON", "KV-DIRECT-ROPE", "KV-RECON")
WRONG_ARMS = tuple("WRONG-" + a for a in PRIMARY_ARMS)
DEPTH10_REF_ARMS = ("ORACLE-U", "KV-ORACLE-U", "RES-DIRECT-44", "CE-BASELINE")
DEPTH10_ARMS = (*DEPTH10_REF_ARMS, *PRIMARY_ARMS)
DEPTH14_ARMS = (
    "ORACLE-U-14",
    "KV-ORACLE-U-14",
    "RES-DIRECT-14",
    "RES-DIRECT-44-14",
    "RES-RECON-14",
    "KV-DIRECT-ROPE-14",
    "KV-RECON-14",
)
ALL_ARMS = ("T", "N", *DEPTH10_ARMS, *WRONG_ARMS, *DEPTH14_ARMS)

__all__ = [
    "ALL_ARMS",
    "BASE",
    "BATCH",
    "BOOTSTRAP_SEED",
    "DEPTH10_ARMS",
    "DEPTH10_REF_ARMS",
    "DEPTH14_ARMS",
    "DEPTHS",
    "FIT_CAP_S",
    "FIT_SEED",
    "KV_RANK",
    "LIMIT",
    "N_TRAIN",
    "N_TRAIN_WORDS_SHA",
    "PLAN",
    "PREFIX_LEN",
    "PRIMARY_ARMS",
    "PRIMARY_DEPTH",
    "RATIO",
    "REGISTRATION",
    "RES_RANK",
    "ROOT",
    "SECONDARY_DEPTH",
    "SHORT_LEN",
    "SHORT_SLOT",
    "SLOT",
    "SPLIT_SEED",
    "STEP1_DATA",
    "STEPS",
    "TRAIN_NUMBERS",
    "VALUES",
    "WRONG_ARMS",
    "admit",
    "sources",
]


def sources():
    paths = [*ROOT.rglob("*.py"), ROOT / "models.json", ROOT / "values.txt"]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def admit(pin):
    source = sources()
    require(
        sha(ROOT.parents[1] / "docs/adapter-stage2-native-recon.md") == PLAN
        and source["values.txt"] == VALUES
        and digest(source) == pin,
        "registration or source drift",
    )
    return source
