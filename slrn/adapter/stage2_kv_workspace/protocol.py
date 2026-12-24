"""Pinned protocol constants, 15 reciprocal decoy clusters, and source admission for Step 4b."""

from ..bench import require
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_task_search.protocol import ROOT
from ..stage2_trace.protocol import LIMIT

BASE = "905dbbcc0eb80841d1c790280bfbf31fb16eb5dd"
REGISTRATION = "08d0abf546ca46a7f68afadb67c1fd0d5f525020"
PLAN = "3f7baa3afd8a66b1205aaae4899b3fe905d5058729b5e346eab3d6add051b00f"
VALUES = "b99f7ccef88dda49b3da980ba9483c8ef02ac717e7883a69e53e1a3c8af548b7"
STEP1_DATA = "7d0d0eea99e94d2dff780c2d227a9f622cb170e11ed5b2a3d33a4b807fbd0fc3"
STEP2_REPORT_SHA = "031fad9b95ae658100a5f5e05c8fc9a3b3bc64bb04339890c0800f72d6c36d6c"
STEP2_RES_RECON_SHA = "42a8b17e9ee18b33aae40854d42bf98e9290354796fc7154965c4d81fc66a60b"
BOOTSTRAP_DRAWS_SHA = "68ff72c5f6f474c2ea78535de9f323e78e1ca576da60b7aa31c54211e0e339ff"

IN_DEPTH = 10
SHORT_SLOT = 8
SHORT_LEN = 9

N_BANKS = 30
N_CLUSTERS = 15
N_H1 = 120
N_H2_ROWS = 960
N_QUARTETS = 240

BANK_SEED = 240
BOOTSTRAP_SEED = 252
EVAL_BANK_OFFSET = 700
DECOY_NUMBER = 799

LETTERS = ("A", "B", "C", "D")
CATEGORIES = ("animal", "food", "occupation", "vehicle")
PRIMARY_ARMS = ("KV-ANSWER-1B", "KV-DECOY-MULTI")
BATCH_SIZE = 64
TAIL = 0.05 / 2

__all__ = [
    "BANK_SEED",
    "BASE",
    "BATCH_SIZE",
    "BOOTSTRAP_DRAWS_SHA",
    "BOOTSTRAP_SEED",
    "CATEGORIES",
    "DECOY_NUMBER",
    "EVAL_BANK_OFFSET",
    "IN_DEPTH",
    "LETTERS",
    "LIMIT",
    "N_BANKS",
    "N_CLUSTERS",
    "N_H1",
    "N_H2_ROWS",
    "N_QUARTETS",
    "PLAN",
    "PRIMARY_ARMS",
    "REGISTRATION",
    "ROOT",
    "SHORT_LEN",
    "SHORT_SLOT",
    "STEP1_DATA",
    "STEP2_REPORT_SHA",
    "STEP2_RES_RECON_SHA",
    "TAIL",
    "VALUES",
    "admit",
    "sources",
]


def sources():
    paths = [*ROOT.rglob("*.py"), ROOT / "models.json", ROOT / "values.txt"]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def admit(pin):
    source = sources()
    require(
        sha(ROOT.parents[1] / "docs/adapter-stage2-kv-workspace.md") == PLAN
        and source["values.txt"] == VALUES
        and digest(source) == pin,
        "registration or source drift",
    )
    return source
