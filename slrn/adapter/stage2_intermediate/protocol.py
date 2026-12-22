"""Admit verified #79 artifacts and the matched FC training receipt."""

import json
import math
import shutil

from ..bench import require
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_fresh.protocol import CAL, H2, RATIO, SCALE, WEIGHTS
from ..stage2_h2.bridge import rate

FRESH = "fa9f585a8bbe50f18407c56135107f47b866678ed3f38cd1cc60033ffe987dc9"
MANIFEST = "384026d8dc9b48b3c58814d30ee5cf195d2a4b7d4056a31a5312ab8ed11c53eb"
PLAN = "3d3fef31ecf7e3a0b0726dec63bb3549ba8ebd7407343e73e83d7d9f2eaa975f"


def references(args):
    r, p = receipt(args.fresh, FRESH)
    require(
        r["frozen"]
        and r["passed"]
        and r["bypass"]
        and r["updates"] == 0
        and p["parents"]["h2"] == H2
        and p["source"] == sources("stage2_fresh")
        and p["readers"] == WEIGHTS
        and p["calibration_sha256"] == CAL
        and p["ratio"] == RATIO
        and p["scale"] == SCALE
        and digest(p["data"]) == p["data_sha256"],
        "confirmation drift",
    )
    root = args.h2
    require(
        not (root / "interrupted.json").exists() and sha(root / "report.json") == H2,
        "wrong H2 receipt",
    )
    fit = json.loads((root / "report.json").read_text())
    require(
        sha(root / "plan.json") == fit["plan_sha256"]
        and fit["primary"] == 256
        and sha(root / "calibration.json") == CAL
        and sha(root / "FC256.safetensors") == WEIGHTS["FC256"]
        and sha(args.site_scale / "COMMON-H2.safetensors") == WEIGHTS["KV"],
        "reference weights drift",
    )
    fp = json.loads((root / "plan.json").read_text())
    require(
        fp["source"] == sources("stage2_h2")
        and fp["fit_seed"] == 61
        and all(fp[k] == p[k] for k in ("model", "libraries", "device", "cuda")),
        "H2 plan drift",
    )
    path = root / "FC.jsonl"
    require(sha(path) == fit["files"]["FC.jsonl"], "FC training log drift")
    rows = list(map(json.loads, path.read_text().splitlines()))
    require(
        len(rows) == 256
        and all(
            v["step"] == i + 1
            and math.isclose(v["lr"], rate("C", i))
            and math.isfinite(v["gradient"])
            and v["gradient"] > 0
            for i, v in enumerate(rows)
        ),
        "unmatched reference steps",
    )
    shutil.copyfile(path, args.out / "H.jsonl")
    require(sha(args.out / "H.jsonl") == fit["files"]["FC.jsonl"], "copy drift")
    return p, fp["data"]["train"]
