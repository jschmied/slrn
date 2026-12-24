"""Pinned constants, injector-unseen word split hashes, hyperparameters, and admission for Exit 2."""

from ..bench import require
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_task_search.protocol import ROOT

BASE = "905dbbcc0eb80841d1c790280bfbf31fb16eb5dd"
REGISTRATION = "393107d6af6ac9207a875ba53b9b8128fd3032e8"
PLAN = "84036f22e2a42b14929e9289ad22aa6ce024d5c895fff154d460c837ca79d1a7"
VALUES = "b99f7ccef88dda49b3da980ba9483c8ef02ac717e7883a69e53e1a3c8af548b7"
STEP1_DATA = "7d0d0eea99e94d2dff780c2d227a9f622cb170e11ed5b2a3d33a4b807fbd0fc3"
STEP2_REPORT_SHA = "031fad9b95ae658100a5f5e05c8fc9a3b3bc64bb04339890c0800f72d6c36d6c"
STEP2_RES_RECON_SHA = "42a8b17e9ee18b33aae40854d42bf98e9290354796fc7154965c4d81fc66a60b"
BOOTSTRAP_DRAWS_SHA = "32376e0f643b091b3523440d5192055155eb1d6d75b9b821268c238fbf018fef"

TRAIN_WORDS_SHA = "a7473ae9cb73865b523769eea572089a458e1e13fead8ab1bf63eb9e2e06b48b"
VAL_WORDS_SHA = "d9293a5d2e816439f735a9e160b2c6b195cbda8fcb9d2090b646d2f6ea1621a8"

IN_DEPTH = 10
OUT_TAP = 28
H1_WIDTH = 66
H1_SLOTS = (36, 41, 46, 51)
H2_SLOT = 44
H2_LEN = 67
SHORT_SLOT = 8
SHORT_LEN = 9

N_BANKS = 30
N_H1 = 120
N_H2_ROWS = 960
N_QUARTETS = 240

N_TRAIN_WORDS = 320
N_TRAIN_BANKS = 80
N_TRAIN_ARRANGEMENTS = 8
N_TRAIN_CONTEXTS = 2560
N_VAL_WORDS = 80
N_VAL_BANKS = 20
N_VAL_ARRANGEMENTS = 2
N_VAL_CONTEXTS = 160

SPLIT_SEED = 260
TRAIN_ARR_SEED_BASE = 2600
VAL_ARR_SEED_BASE = 2700
TRAIN_OPT_SEED = 261
BANK_SEED = 240
BOOTSTRAP_SEED = 242

EVAL_BANK_OFFSET = 700
TRAIN_H1_OFFSET = 760
TRAIN_H2_OFFSET = 200
VAL_H1_OFFSET = 840
VAL_H2_OFFSET = 280

PLACEHOLDER_OPTIONS = ("alpha", "beta", "gamma", "delta")
LETTERS = ("A", "B", "C", "D")
CATEGORIES = ("animal", "food", "occupation", "vehicle")

BRIDGE_RANK = 64
BRIDGE_PARAMS_1536 = 201280
LAMBDA_MSE = 1.0
LAMBDA_CE = 0.25
LR = 1e-3
WEIGHT_DECAY = 1e-2
BETAS = (0.9, 0.999)
GRAD_CLIP = 1.0
WARMUP_FRAC = 0.05
EPOCHS = 30
BATCH_SIZE = 64
LIMIT = 1800
TAIL = 0.05 / 2

EVAL_ARMS = (
    "GOLD-H2",
    "TEXT-CHAIN",
    "N",
    "ORACLE-U",
    "TRAINED-FOLD-28",
    "NULL-H1",
    "WRONG-Q",
    "PERM-H1",
)

__all__ = [
    "BANK_SEED",
    "BASE",
    "BATCH_SIZE",
    "BETAS",
    "BOOTSTRAP_DRAWS_SHA",
    "BOOTSTRAP_SEED",
    "BRIDGE_PARAMS_1536",
    "BRIDGE_RANK",
    "CATEGORIES",
    "EPOCHS",
    "EVAL_ARMS",
    "EVAL_BANK_OFFSET",
    "GRAD_CLIP",
    "H1_SLOTS",
    "H1_WIDTH",
    "H2_LEN",
    "H2_SLOT",
    "IN_DEPTH",
    "LAMBDA_CE",
    "LAMBDA_MSE",
    "LETTERS",
    "LIMIT",
    "LR",
    "N_BANKS",
    "N_H1",
    "N_H2_ROWS",
    "N_QUARTETS",
    "N_TRAIN_ARRANGEMENTS",
    "N_TRAIN_BANKS",
    "N_TRAIN_CONTEXTS",
    "N_TRAIN_WORDS",
    "N_VAL_ARRANGEMENTS",
    "N_VAL_BANKS",
    "N_VAL_CONTEXTS",
    "N_VAL_WORDS",
    "OUT_TAP",
    "PLACEHOLDER_OPTIONS",
    "PLAN",
    "REGISTRATION",
    "ROOT",
    "SHORT_LEN",
    "SHORT_SLOT",
    "SPLIT_SEED",
    "STEP1_DATA",
    "STEP2_REPORT_SHA",
    "STEP2_RES_RECON_SHA",
    "TAIL",
    "TRAIN_ARR_SEED_BASE",
    "TRAIN_H1_OFFSET",
    "TRAIN_H2_OFFSET",
    "TRAIN_OPT_SEED",
    "TRAIN_WORDS_SHA",
    "VAL_ARR_SEED_BASE",
    "VAL_H1_OFFSET",
    "VAL_H2_OFFSET",
    "VAL_WORDS_SHA",
    "VALUES",
    "WARMUP_FRAC",
    "WEIGHT_DECAY",
    "admit",
    "sources",
]


def sources():
    paths = [*ROOT.rglob("*.py"), ROOT / "models.json", ROOT / "values.txt"]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def admit(pin):
    source = sources()
    require(
        sha(ROOT.parents[1] / "docs/adapter-stage2-trained-foldback.md") == PLAN
        and source["values.txt"] == VALUES
        and digest(source) == pin,
        "registration or source drift",
    )
    return source
