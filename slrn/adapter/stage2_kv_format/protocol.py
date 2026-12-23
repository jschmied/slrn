"""Pinned constants, 15 reciprocal clusters, and source admission for Step 4b-F."""

from ..bench import require
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_task_search.protocol import ROOT
from ..stage2_trace.protocol import LIMIT

BASE = "905dbbcc0eb80841d1c790280bfbf31fb16eb5dd"
REGISTRATION = "a466b2e99c38a0c04db059e5026338277d8a0ab8"
PLAN = "de3b0d9fcf7673bb01aba7133244bdb4fc499b802d53747fb1c842d85f9033de"
VALUES = "b99f7ccef88dda49b3da980ba9483c8ef02ac717e7883a69e53e1a3c8af548b7"
STEP1_DATA = "7d0d0eea99e94d2dff780c2d227a9f622cb170e11ed5b2a3d33a4b807fbd0fc3"
BOOTSTRAP_DRAWS_SHA = "68ff72c5f6f474c2ea78535de9f323e78e1ca576da60b7aa31c54211e0e339ff"

N_BANKS = 30
N_CLUSTERS = 15
N_H1 = 120
N_COPY_ROWS = 120
N_CAT_ROWS = 480
N_QUARTETS = 240

BANK_SEED = 240
BOOTSTRAP_SEED = 252
EVAL_BANK_OFFSET = 700

LETTERS = ("A", "B", "C", "D")
CATEGORIES = ("animal", "food", "occupation", "vehicle")
BATCH_SIZE = 64
TAIL = 0.05 / 2

__all__ = [
    "BANK_SEED",
    "BASE",
    "BATCH_SIZE",
    "BOOTSTRAP_DRAWS_SHA",
    "BOOTSTRAP_SEED",
    "CATEGORIES",
    "EVAL_BANK_OFFSET",
    "LETTERS",
    "LIMIT",
    "N_BANKS",
    "N_CAT_ROWS",
    "N_CLUSTERS",
    "N_COPY_ROWS",
    "N_H1",
    "N_QUARTETS",
    "PLAN",
    "REGISTRATION",
    "ROOT",
    "STEP1_DATA",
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
        sha(ROOT.parents[1] / "docs/adapter-stage2-kv-format.md") == PLAN
        and source["values.txt"] == VALUES
        and digest(source) == pin,
        "registration or source drift",
    )
    return source
