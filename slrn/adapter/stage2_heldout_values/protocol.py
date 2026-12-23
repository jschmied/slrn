"""Minimal parent admission and pinned digests for Stage 2 V1."""

import json
from pathlib import Path

from ..addressing.inputs import SCREEN, screen_receipt
from ..bench import require
from ..interference.inputs import SELECTION, admit as admit_selection
from ..stage0 import sha
from ..stage2_fresh.protocol import RATIO

ROOT = Path(__file__).resolve().parents[1]
BASE = "61e1b20f0d1f0ebd78990a42d3b16b14ac0faa88"
PLAN = "61b92314aea433b176d09054cbb935f2e045dc6bac9d09a117ae3657445494c1"
WEIGHTED_READOUT = "84305eccd5d6d5498c891246df255120aeafa45d668a1d55293f35edbdccb5e3"
PRIOR_LEDGER = "16086febfe9c0fd4df42baba149ea7a9a25d73874240376361d9115d37c7471b"
SPLIT_SHA = "f7b2312d0de7314e48ee690b03665ea3b4dd892032e6504796ef71a3e90f4bc4"
UNION_SHA = "87ed6fc752413de8122a5e40ec0eac9a28a68d2380d2e8333adc694a1f0c211e"
LIMIT = 600
ARMS = ("COMMON-OPEN", "COMMON-CLOSED", "STOCK-OPEN", "STOCK-CLOSED")

__all__ = [
    "ARMS",
    "BASE",
    "LIMIT",
    "PLAN",
    "PRIOR_LEDGER",
    "RATIO",
    "ROOT",
    "SCREEN",
    "SELECTION",
    "SPLIT_SHA",
    "UNION_SHA",
    "WEIGHTED_READOUT",
    "admit_parents",
]


def admit_weighted_readout(root):
    require(not (root / "interrupted.json").exists(), "interrupted weighted-readout")
    report_path = root / "report.json"
    require(sha(report_path) == WEIGHTED_READOUT, "wrong weighted-readout digest")
    r = json.loads(report_path.read_text())
    require(
        r["decision"] == "stop_for_review"
        and r["worker_rc"] == 0
        and sha(root / "plan.json") == r["plan_sha256"]
        and sha(root / "completed.json") == r["completed_sha256"]
        and sha(root / "manifest.json") == r["files"]["manifest.json"],
        "incomplete weighted-readout receipt",
    )
    plan = json.loads((root / "plan.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    require(
        manifest["distinct"] == 19792 and manifest["union"] == PRIOR_LEDGER,
        "weighted-readout ledger drift",
    )
    return plan, manifest


def admit_parents(args):
    wr_plan, wr_manifest = admit_weighted_readout(args.weighted_readout)
    screen = screen_receipt(args.screen)
    sel_files = admit_selection(args.selection, screen)
    require(
        wr_plan["common_sha256"] == screen["arms"]["COMMON"]["weights_sha256"]
        and wr_plan["probes_sha256"] == sel_files["probes.safetensors"]
        and wr_plan["libraries"] == screen["metadata"]["libraries"]
        and wr_plan["device"] == screen["device"]
        and wr_plan["cuda"] == screen["cuda"],
        "cross-parent receipt drift",
    )
    return wr_plan, wr_manifest, screen, sel_files
