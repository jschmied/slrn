"""Pinned constants, verified Qwen2.5 tokenizer pins, hyperparameters, and admission for Exit 2b."""

from ..bench import require
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_task_search.protocol import ROOT

BASE = "659c36d071a9e4726f2d6872e65f7077ca049dbd"
REGISTRATION = "69330e4e561c4cceea5a4502999d81da86d2ac42"
PLAN = "b1843d91c78b8e16a1b9c9c32eca9e56c461154180cac82cb374726fadd08d74"
VALUES = "b99f7ccef88dda49b3da980ba9483c8ef02ac717e7883a69e53e1a3c8af548b7"
STEP1_DATA = "7d0d0eea99e94d2dff780c2d227a9f622cb170e11ed5b2a3d33a4b807fbd0fc3"
STEP2_REPORT_SHA = "031fad9b95ae658100a5f5e05c8fc9a3b3bc64bb04339890c0800f72d6c36d6c"
STEP2_RES_RECON_SHA = "42a8b17e9ee18b33aae40854d42bf98e9290354796fc7154965c4d81fc66a60b"
DIAG_REPORT_SHA = "df724793bf9fdfaa74250635fec488596cb843fe256fc4bb421afee4f401d41b"
BOOTSTRAP_DRAWS_SHA = "32376e0f643b091b3523440d5192055155eb1d6d75b9b821268c238fbf018fef"

VAL_WORDS_SHA = "d9293a5d2e816439f735a9e160b2c6b195cbda8fcb9d2090b646d2f6ea1621a8"
TRAIN_4000_BEFORE_IRREGULARS_SHA = (
    "f1e0eda7a7d9f78e20f31e1408919b2cd8b58b5e86c5dd8257ef1a5a20fd9b0d"
)
TRAIN_4000_SHA = "a70b4c8bcdf37953e897fece6ca2b0023b78f2ccead01b8bd53a00c8bc42fa60"

EXPECTED_ELIGIBLE = 23073
EXPECTED_TRAIN_SEM_KEYS = 7936
EXPECTED_VAL_SEM_KEYS = 160
EXPECTED_P0_TRAIN_RECEIVERS = 80
EXPECTED_P0_VAL_RECEIVERS = 20
EXPECTED_P1_TRAIN_RECEIVERS = 480
EXPECTED_P1_VAL_RECEIVERS = 40

IN_DEPTH = 10
TAP_EARLY = 26
TAP_LATE = 28
OUT_TAPS = (TAP_EARLY, TAP_LATE)
H1_WIDTH = 66
H1_SLOTS = (36, 41, 46, 51)
H2_SLOT = 44
H2_LEN = 67
SEM_LEN = 70
TARGET_PREFIX_LEN = 46
SHORT_SLOT = 8
SHORT_LEN = 9

N_BANKS = 30
N_H1 = 120
N_H2_ROWS = 960
N_QUARTETS = 240

N_ELIGIBLE_CUTOFF = 8000
N_TRAIN_WORDS = 4000
N_TRAIN_BANKS = 1000
N_TRAIN_ARRANGEMENTS = 2
N_TRAIN_CONTEXTS = 8000
N_VAL_WORDS = 80
N_VAL_BANKS = 20
N_VAL_ARRANGEMENTS = 2
N_VAL_CONTEXTS = 160

WORD_SPLIT_SEED = 280
TRAIN_ARR_SEED_BASE = 2800
VAL_ARR_SEED_BASE = 2700
TRAIN_OPT_SEED = 281
EPOCH_SHUF_SEED_BASE = 2810
BANK_SEED = 240
BOOTSTRAP_SEED = 242

EVAL_BANK_OFFSET = 700
TRAIN_H1_OFFSET = 760
TRAIN_H2_OFFSET = 200
TRAIN_NUM_CYCLE = 80
VAL_H1_OFFSET = 840
VAL_H2_OFFSET = 280

PLACEHOLDER_OPTIONS = ("alpha", "beta", "gamma", "delta")
P1_QUARTETS = (
    ("shape", "tool", "music", "metal"),
    ("drink", "cloth", "weather", "planet"),
    ("liquid", "weapon", "flower", "fabric"),
)
P1_DISTRACTORS = tuple(w for q in P1_QUARTETS for w in q)
P1_THRESHOLD_PP = 5.0

LETTERS = ("A", "B", "C", "D")
CATEGORIES = ("animal", "food", "occupation", "vehicle")
PROMPT_KEYWORDS = (
    "unknown",
    "alpha",
    "beta",
    "gamma",
    "delta",
    "record",
    "slot",
    "word",
    "categories",
    "task",
    "copy",
    "category",
    "answer",
    "question",
    "kind",
    "thing",
    "general",
    "lowercase",
    "noun",
    "hypernym",
)
IRREGULAR_INFLECTIONS = {
    "goose": ("geese",),
    "wolf": ("wolves",),
    "bus": ("busses",),
    "taxi": ("taxies",),
    "man": ("men",),
    "foot": ("feet",),
    "life": ("lives",),
    "bad": ("worse", "worst"),
    "ring": ("rang", "rung"),
    "wind": ("wound",),
}
SEM_USER_SUFFIX = (
    "\nQuestion: What kind of thing is this word? Reply with one general lowercase noun."
)

BRIDGE_RANK = 256
BRIDGE_DROPOUT = 0.15
BRIDGE_PARAMS_1536 = 5906176
RIDGE_LAMBDAS = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
LAMBDA_MSE = 1.0
LAMBDA_CE = 0.25
LAMBDA_SEM = 0.25
DISTILL_TEMP = 2.0
LR = 3e-4
WEIGHT_DECAY = 5e-2
BETAS = (0.9, 0.999)
GRAD_CLIP = 1.0
WARMUP_FRAC = 0.05
EPOCHS = 12
BATCH_SIZE = 64
LIMIT = 3600
TAIL = 0.05 / 2

EVAL_ARMS = (
    "GOLD-H2",
    "TEXT-CHAIN",
    "N",
    "ORACLE-U",
    "TRAINED-FOLD-26-28",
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
    "BRIDGE_DROPOUT",
    "BRIDGE_PARAMS_1536",
    "BRIDGE_RANK",
    "CATEGORIES",
    "DIAG_REPORT_SHA",
    "DISTILL_TEMP",
    "EPOCHS",
    "EPOCH_SHUF_SEED_BASE",
    "EVAL_ARMS",
    "EVAL_BANK_OFFSET",
    "EXPECTED_ELIGIBLE",
    "EXPECTED_P0_TRAIN_RECEIVERS",
    "EXPECTED_P0_VAL_RECEIVERS",
    "EXPECTED_P1_TRAIN_RECEIVERS",
    "EXPECTED_P1_VAL_RECEIVERS",
    "EXPECTED_TRAIN_SEM_KEYS",
    "EXPECTED_VAL_SEM_KEYS",
    "GRAD_CLIP",
    "H1_SLOTS",
    "H1_WIDTH",
    "H2_LEN",
    "H2_SLOT",
    "IN_DEPTH",
    "IRREGULAR_INFLECTIONS",
    "LAMBDA_CE",
    "LAMBDA_MSE",
    "LAMBDA_SEM",
    "LETTERS",
    "LIMIT",
    "LR",
    "N_BANKS",
    "N_ELIGIBLE_CUTOFF",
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
    "OUT_TAPS",
    "P1_DISTRACTORS",
    "P1_QUARTETS",
    "P1_THRESHOLD_PP",
    "PLACEHOLDER_OPTIONS",
    "PLAN",
    "PROMPT_KEYWORDS",
    "REGISTRATION",
    "RIDGE_LAMBDAS",
    "ROOT",
    "SEM_LEN",
    "SEM_USER_SUFFIX",
    "SHORT_LEN",
    "SHORT_SLOT",
    "STEP1_DATA",
    "STEP2_REPORT_SHA",
    "STEP2_RES_RECON_SHA",
    "TAIL",
    "TAP_EARLY",
    "TAP_LATE",
    "TARGET_PREFIX_LEN",
    "TRAIN_4000_BEFORE_IRREGULARS_SHA",
    "TRAIN_4000_SHA",
    "TRAIN_ARR_SEED_BASE",
    "TRAIN_H1_OFFSET",
    "TRAIN_H2_OFFSET",
    "TRAIN_NUM_CYCLE",
    "TRAIN_OPT_SEED",
    "VAL_ARR_SEED_BASE",
    "VAL_H1_OFFSET",
    "VAL_H2_OFFSET",
    "VAL_WORDS_SHA",
    "VALUES",
    "WARMUP_FRAC",
    "WEIGHT_DECAY",
    "WORD_SPLIT_SEED",
    "admit",
    "sources",
]


def sources():
    paths = [*ROOT.rglob("*.py"), ROOT / "models.json", ROOT / "values.txt"]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def admit(pin):
    source = sources()
    require(
        sha(ROOT.parents[1] / "docs/adapter-stage2-trained-foldback-v2.md") == PLAN
        and source["values.txt"] == VALUES
        and digest(source) == pin,
        "registration or source drift",
    )
    return source
