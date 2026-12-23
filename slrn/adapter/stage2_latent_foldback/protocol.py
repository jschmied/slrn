"""Pinned protocol constants, arm families, and source admission for Step 4a."""

from ..bench import require
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_task_search.protocol import ROOT
from ..stage2_trace.protocol import LIMIT

BASE = "ae6f5ec01b12bf90b8d5dfc4ed3b91910b8e5e4d"
REGISTRATION = "6b2a255ad975de8d8d7d310fd2c07dc209232f4a"
PLAN = "dc1d2c181d72bc9a7da683d8a13d0ff90c6949d10e1f3fd6767297df39771f64"
VALUES = "b99f7ccef88dda49b3da980ba9483c8ef02ac717e7883a69e53e1a3c8af548b7"
STEP1_DATA = "7d0d0eea99e94d2dff780c2d227a9f622cb170e11ed5b2a3d33a4b807fbd0fc3"
N_TRAIN_WORDS_SHA = "8dbe442d2dc290efbd05114b4a4bbd0298dfd8d77fdfb93d4d7a6b25761a4b9b"
STEP2_REPORT_SHA = "031fad9b95ae658100a5f5e05c8fc9a3b3bc64bb04339890c0800f72d6c36d6c"
STEP2_RES_RECON_SHA = "42a8b17e9ee18b33aae40854d42bf98e9290354796fc7154965c4d81fc66a60b"

IN_DEPTH = 10
PRIMARY_TAP = 28
DESC_TAPS = (18, 22, 26)
ALL_TAPS = (*DESC_TAPS, PRIMARY_TAP)

H2_SLOT = 44
H2_LEN = 67
PREFIX_LEN = 46
SHORT_SLOT = 8
SHORT_LEN = 9

N_BANKS = 30
N_H1 = 120
N_H2_ROWS = 960
N_QUARTETS = 240
N_TRAIN = 256
N_FOLDS = 4
FOLD_SIZE = 64
N_TRAIN_EXAMPLES = 1024

BANK_SEED = 240
TRAIN_FOLD_SEED = 241
BOOTSTRAP_SEED = 242

EVAL_BANK_OFFSET = 700
TRAIN_BANK_NUMBERS = (760, 761, 762, 763)
TRAIN_H2_NUMBERS = (200, 201, 202, 203)

LAMBDA_GRID = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
OVERFIT_GAP = 0.15
OVERFIT_FLOOR = 0.50

LETTERS = ("A", "B", "C", "D")
CATEGORIES = ("animal", "food", "occupation", "vehicle")
PRIMARY_ARMS = ("FOLD-DIRECT-28", "FOLD-RIDGE-28")
BATCH_SIZE = 64
TAIL = 0.05 / 2

__all__ = [
    "ALL_TAPS",
    "BANK_SEED",
    "BASE",
    "BATCH_SIZE",
    "BOOTSTRAP_SEED",
    "CATEGORIES",
    "DESC_TAPS",
    "EVAL_BANK_OFFSET",
    "FOLD_SIZE",
    "H2_LEN",
    "H2_SLOT",
    "IN_DEPTH",
    "LAMBDA_GRID",
    "LETTERS",
    "LIMIT",
    "N_BANKS",
    "N_FOLDS",
    "N_H1",
    "N_H2_ROWS",
    "N_QUARTETS",
    "N_TRAIN",
    "N_TRAIN_EXAMPLES",
    "N_TRAIN_WORDS_SHA",
    "OVERFIT_FLOOR",
    "OVERFIT_GAP",
    "PLAN",
    "PREFIX_LEN",
    "PRIMARY_ARMS",
    "PRIMARY_TAP",
    "REGISTRATION",
    "ROOT",
    "SHORT_LEN",
    "SHORT_SLOT",
    "STEP1_DATA",
    "STEP2_REPORT_SHA",
    "STEP2_RES_RECON_SHA",
    "TAIL",
    "TRAIN_BANK_NUMBERS",
    "TRAIN_FOLD_SEED",
    "TRAIN_H2_NUMBERS",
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
        sha(ROOT.parents[1] / "docs/adapter-stage2-latent-foldback.md") == PLAN
        and source["values.txt"] == VALUES
        and digest(source) == pin,
        "registration or source drift",
    )
    return source
