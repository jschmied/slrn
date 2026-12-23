"""Pinned constants, evaluation pools, arm families and source admission for Step 3c."""

from ..bench import require
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_semantic_slot.inputs import POOLS as STEP1_POOLS
from ..stage2_task_search.protocol import ROOT
from ..stage2_trace.protocol import LIMIT

BASE = "da6a1acd2fa734bfe5aba5b7d3eb337bb0163d04"
REGISTRATION = "8f05c6574d67250caa39cbcffdae37cecfcccf58"
PLAN = "63649a4ac930e1af81d07550d1e76c0514d35b86c69b9090a66cea30d981568f"
VALUES = "b99f7ccef88dda49b3da980ba9483c8ef02ac717e7883a69e53e1a3c8af548b7"
STEP2_REPORT_SHA = "031fad9b95ae658100a5f5e05c8fc9a3b3bc64bb04339890c0800f72d6c36d6c"
STEP2_RES_RECON_SHA = "42a8b17e9ee18b33aae40854d42bf98e9290354796fc7154965c4d81fc66a60b"

DEPTH = 10
SHORT_SLOT = 8
SHORT_LEN = 9
SCHEDULE_SEED = 233
BOOTSTRAP_SEED = 233
BATCH_SIZE = 64

LETTERS = ("A", "B", "C", "D", "E", "F", "G", "H")
PRIMARY_CATEGORIES = ("animal", "food", "occupation", "vehicle")
PRIMARY_POOLS = {c: tuple(STEP1_POOLS[c]) for c in PRIMARY_CATEGORIES}
NEW_CATEGORIES = ("body", "place", "person", "time")
NEW_POOLS = {
    "body": ("arm", "bone", "brain", "finger", "foot", "hand", "head", "heart"),
    "place": ("bank", "barn", "beach", "church", "hospital", "hotel", "island", "office"),
    "person": ("baby", "child", "daughter", "father", "girl", "man", "sister", "woman"),
    "time": ("afternoon", "day", "minute", "morning", "night", "season", "summer", "year"),
}
CODEX_B_PROTOTYPES = frozenset(
    """bear mouse rat duck leopard camel squirrel crow
    broccoli tomato cucumber lettuce yogurt chocolate bacon pudding
    programmer designer policeman translator reporter dancer barber poet
    carriage tank shuttle cruiser spaceship sled skateboard drone
    red blue green yellow""".split()
)

PRIMARY_ARMS = ("RES-DIRECT", "RES-RECON-FROZEN")
WRONG_ARMS = ("WRONG-RES-DIRECT", "WRONG-RES-RECON-FROZEN")
PATCH_ARMS = ("ORACLE-U", *PRIMARY_ARMS, *WRONG_ARMS)
ALL_ARMS = ("T", "N", *PATCH_ARMS)

CLUSTER_COUNTS = {"k4": 72, "k4_sem": 48, "k2": 24, "k8": 24, "new4": 32}
NUMBER_OFFSETS = {"k4": 500, "k2": 572, "k8": 596, "new4": 620}

__all__ = [
    "ALL_ARMS",
    "BASE",
    "BATCH_SIZE",
    "BOOTSTRAP_SEED",
    "CLUSTER_COUNTS",
    "CODEX_B_PROTOTYPES",
    "DEPTH",
    "LETTERS",
    "LIMIT",
    "NEW_CATEGORIES",
    "NEW_POOLS",
    "NUMBER_OFFSETS",
    "PATCH_ARMS",
    "PLAN",
    "PRIMARY_ARMS",
    "PRIMARY_CATEGORIES",
    "PRIMARY_POOLS",
    "REGISTRATION",
    "ROOT",
    "SCHEDULE_SEED",
    "SHORT_LEN",
    "SHORT_SLOT",
    "STEP2_REPORT_SHA",
    "STEP2_RES_RECON_SHA",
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
        sha(ROOT.parents[1] / "docs/adapter-stage2-multi-slot-v3.md") == PLAN
        and source["values.txt"] == VALUES
        and digest(source) == pin,
        "registration or source drift",
    )
    return source
