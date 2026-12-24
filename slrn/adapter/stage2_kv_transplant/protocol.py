"""Pinned protocol constants, offsets, arm names, and source admission for Step 4c."""

from ..bench import require
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_task_search.protocol import ROOT
from ..stage2_trace.protocol import LIMIT

BASE = "905dbbcc0eb80841d1c790280bfbf31fb16eb5dd"
REGISTRATION = "4e824d59dc72fa83023c1b346d73ee6c2e6f31dd"
PLAN = "e9640110e634f976beb2f3dfc877d49457f489f5e230484e987d39db054ea145"
VALUES = "b99f7ccef88dda49b3da980ba9483c8ef02ac717e7883a69e53e1a3c8af548b7"
STEP1_DATA = "7d0d0eea99e94d2dff780c2d227a9f622cb170e11ed5b2a3d33a4b807fbd0fc3"
STEP2_REPORT_SHA = "031fad9b95ae658100a5f5e05c8fc9a3b3bc64bb04339890c0800f72d6c36d6c"
STEP2_RES_RECON_SHA = "42a8b17e9ee18b33aae40854d42bf98e9290354796fc7154965c4d81fc66a60b"
BOOTSTRAP_DRAWS_SHA = "32376e0f643b091b3523440d5192055155eb1d6d75b9b821268c238fbf018fef"

IN_DEPTH = 10
H1_WIDTH = 66
H1_COLON_POS = 65
H1_MHAT_POS = 66
H1_SLOTS = (36, 41, 46, 51)

H2_SLOT = 44
H2_LEN = 67
H2_PREFIX_LEN = 45
H2_SUFFIX_LEN = 22
SHORT_SLOT = 8
SHORT_LEN = 9

OFFSET_NATIVE = 0
OFFSET_LATENT = 21
OFFSET_TEXT = 22

N_BANKS = 30
N_H1 = 120
N_H2_ROWS = 960
N_QUARTETS = 240

BANK_SEED = 240
BOOTSTRAP_SEED = 242
EVAL_BANK_OFFSET = 700

LETTERS = ("A", "B", "C", "D")
CATEGORIES = ("animal", "food", "occupation", "vehicle")
BATCH_SIZE = 64
TAIL = 0.05 / 2

ALL_ARMS = (
    "KV-SELF-NATIVE",
    "KV-SELF-OFFSET-21",
    "KV-SELF-OFFSET-22",
    "KV-TRANSPLANT-LATENT",
    "KV-TRANSPLANT-TEXT-COLON",
    "KV-TRANSPLANT-TEXT",
    "KV-NULL-LATENT",
    "KV-NULL-TEXT-COLON",
    "KV-NULL-TEXT",
    "WRONG-Q-LATENT",
    "WRONG-Q-TEXT-COLON",
    "WRONG-Q-TEXT",
    "PERM-H1-LATENT",
    "PERM-H1-TEXT-COLON",
    "PERM-H1-TEXT",
)

__all__ = [
    "ALL_ARMS",
    "BANK_SEED",
    "BASE",
    "BATCH_SIZE",
    "BOOTSTRAP_DRAWS_SHA",
    "BOOTSTRAP_SEED",
    "CATEGORIES",
    "EVAL_BANK_OFFSET",
    "H1_COLON_POS",
    "H1_MHAT_POS",
    "H1_SLOTS",
    "H1_WIDTH",
    "H2_LEN",
    "H2_PREFIX_LEN",
    "H2_SLOT",
    "H2_SUFFIX_LEN",
    "IN_DEPTH",
    "LETTERS",
    "LIMIT",
    "N_BANKS",
    "N_H1",
    "N_H2_ROWS",
    "N_QUARTETS",
    "OFFSET_LATENT",
    "OFFSET_NATIVE",
    "OFFSET_TEXT",
    "PLAN",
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
        sha(ROOT.parents[1] / "docs/adapter-stage2-kv-transplant.md") == PLAN
        and source["values.txt"] == VALUES
        and digest(source) == pin,
        "registration or source drift",
    )
    return source
