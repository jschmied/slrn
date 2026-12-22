"""Only admit the completed intermediate screen and four frozen readers."""

import json

from ..bench import require
from ..interference.inputs import sources
from ..lm_read.inputs import receipt
from ..stage0 import sha
from ..stage2_fresh.inputs import digest
from ..stage2_fresh.protocol import CAL, H2, RATIO, SCALE, WEIGHTS
from ..stage2_intermediate.metrics import FITS
from ..stage2_intermediate.protocol import FRESH
from ..stage2_intermediate.protocol import MANIFEST as INTER_DATA
from ..stage2_intermediate.protocol import PLAN as INTER_PLAN

INTER = "2adedfe90b0ba52321f45fe84e09c50eb8f8ba4ce1731312fb1fa6c5affdd01b"
PLAN = "e3e3fb53e2d5d7b290467ef0b308f51c2dafaca9e2256eaae68231470b1eee9f"
MANIFEST = "c8d80cb290d3c2fb10d2d817579c08283c9e76465b99ea2e2cc14a6eeeef82c9"
PINS = {
    "L": "322651bc62346038b761fcd9a53d1143a2f2062ccfe080f853d842cd23ebc27b",
    "L-D": "e1ecaf1534183836ef2a1a46e3fdfbc57cb29cb30c4384550bc35f77c2a78dc3",
    "H": WEIGHTS["FC256"],
    "KV": WEIGHTS["KV"],
}


def references(args):
    r, p = receipt(args.intermediate, INTER)
    prev, f = receipt(args.fresh, FRESH)
    require(
        p["source"] == sources("stage2_intermediate")
        and p["protocol_sha256"] == INTER_PLAN
        and digest(p["data"]) == p["data_sha256"] == INTER_DATA
        and p["parents"] == {"fresh": FRESH, "h2": H2}
        and r["frozen"]
        and r["bypass"]
        and r["reference_ok"]
        and r["updates"] == 512
        and all(
            r["qualified"][k]
            and r["fits"][k]["steps"] == 256
            and r["files"][k + ".safetensors"] == PINS[k]
            for k in FITS
        ),
        "intermediate receipt drift",
    )
    require(
        prev["passed"]
        and prev["frozen"]
        and f["source"] == sources("stage2_fresh")
        and digest(f["data"]) == f["data_sha256"]
        and f["readers"] == WEIGHTS
        and all(
            p[k] == f[k]
            for k in ("model", "libraries", "device", "cuda", "model_sha256", "ratio", "scale")
        )
        and p["ratio"] == RATIO
        and p["scale"] == SCALE
        and p["calibration_sha256"] == CAL,
        "reference plan drift",
    )
    root = args.h2
    require(
        not (root / "interrupted.json").exists() and sha(root / "report.json") == H2,
        "H2 receipt drift",
    )
    fit = json.loads((root / "report.json").read_text())
    require(
        sha(root / "plan.json") == fit["plan_sha256"]
        and sha(root / "calibration.json") == CAL
        and sha(root / "FC256.safetensors") == p["references"]["H"] == PINS["H"]
        and sha(args.site_scale / "COMMON-H2.safetensors") == p["references"]["KV"] == PINS["KV"],
        "reference weight drift",
    )
    return p, f["data"], r["review_flags"], r["teacher_s"]
