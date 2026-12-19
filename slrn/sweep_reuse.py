"""Receipt and analysis contract for the matched follow-up to the first sweep."""

import hashlib
import json
from pathlib import Path

from . import cg_k_run as guard
from .sweep_config import fingerprint, load

SCREEN = "bfee011ffc10daf1e23b7d344ea24d0a5f88689d7d6548a0fc7fc0b44280253b"
COMMIT = "17c73417bcfa5a99057d2aecc4f782ba263dd047"
ORIGINAL = "ddf138682514efc86f145ea89cbdca4c8ead2790a797517e9cdd23bfa8fcb668"
REPLICATION = "2f207904cb75301646ce107c58b3b9e67df5570a811ce6a8763c16c490422c6f"
REUSE = ("Delta-b10-seed23", "Delta-b10-seed24", "Delta-b10-long")
PROBE = "d875f7b4e133756905960f1841e80f8b77513baee86e04e2aa4736cb0b446234"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# The 977 snapshot of a long fit already compares with the original b10.
# Keep the within-trajectory contrast and add a duration-matched reference.
EXTRA = {"Delta-b10-long_vs_M0-long": ("Delta-b10-long", "M0-long")}
PRIMARY = {
    f"Delta-b10-seed{s}_vs_M0-seed{s}": (f"Delta-b10-seed{s}", f"M0-seed{s}") for s in (23, 24)
}
PAIRS = {
    **PRIMARY,
    "Delta-b10_vs_M0": ("Delta-b10", "M0"),
    "Delta-b10-32x16_vs_M0-32x16": ("Delta-b10-32x16", "M0-32x16"),
    **EXTRA,
    "Delta-b10-long_vs_Delta-b10-long-0977": ("Delta-b10-long", "Delta-b10-long-0977"),
    "Delta-b10-long-0977_vs_Delta-b10": ("Delta-b10-long-0977", "Delta-b10"),
    "M0-16x32_vs_M0-32x16": ("M0-16x32", "M0-32x16"),
}


def original():
    specs = load(CONFIGS / "sweep.json")
    if fingerprint(specs) != ORIGINAL:
        raise ValueError("changed original sweep")
    return specs


def plan():
    return {
        "source_sha256": SCREEN,
        "source_config_sha256": ORIGINAL,
        "reused_pilots": dict.fromkeys(REUSE, "Delta-b10"),
        "primary_pairs": list(PRIMARY),
        "other_pairs": [k for k in PAIRS if k not in PRIMARY],
        "cell": ["A1", "far", 32],
        "endpoints": ["accuracy", "first_half_accuracy", "joint_switch"],
        "resampling_unit": "paired_history",
        "bootstrap_seed": 3628,
        "replicates": 10000,
    }


def read(root, cpu, sha, asp):
    """Authenticate all three reports, inventories and bindings without loading old models."""
    from . import sweep_run as job

    specs = original()

    def verify(folder, report, attempt):
        if (
            (folder / "report.json").is_symlink()
            or report["commit"] != COMMIT
            or report["archive"] != asp["screen"]["archive"]
        ):
            raise ValueError("wrong prior sweep source")
        job.validate(folder, report, attempt, cpu=cpu, sha=sha, specs=specs)

    records = guard._prior(root, "done", SCREEN, (*job.STAGES, "done"), verify)
    old = asp["screen"]["screen"]["models"]
    models = records["screen"]["screen"]["models"]
    if any(models[name] != summary for name, summary in old.items()):
        raise ValueError("prior sweep disagrees with aspect scores")
    return records


def probe_source(root):
    # Fit admission needs only the tiny pinned preflight, not every prior tensor again.
    path = root / "preflight/report.json"
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError("linked prior sweep probe")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROBE:
        raise ValueError("prior sweep probe mismatch")
    return json.loads(raw)["probe"]["arms"]


def pilots(old):
    # Calibration uses seed 11, neither the training initialization nor the duration.
    record = old["Delta-b10"]["calibration"]
    return {name: dict(record, arm=name) for name in REUSE}


def verify_probe(probe, old):
    """A paired seed is a common backbone. The b10 pilot must carry over exactly."""
    arms = probe["arms"]
    for s, reference in (
        ("Delta-b10-seed23", old["M0-seed23"]),
        ("Delta-b10-seed24", arms["M0-seed24"]),
    ):
        if arms[s]["backbone_sha256"] != reference["backbone_sha256"]:
            raise ValueError("unmatched replication backbone")
    for name in REUSE:
        if arms[name]["calibration"] != dict(old["Delta-b10"]["calibration"], arm=name):
            raise ValueError("changed b10 pilot calibration")
    if arms["Delta-b10-long"]["initial_state_sha256"] != old["Delta-b10"]["initial_state_sha256"]:
        raise ValueError("changed b10 initial weights")
