"""Pin the previous panel before reproducing it from frozen inputs."""

import json

import numpy as np

from ..bench import require
from ..interference.inputs import SELECTION, sources
from ..stage0 import sha

PRIOR = "7b7588943c1d927acc572d4a5923198f50f383bd0306081f7e12e6a1a154407a"


def admit_prior(root, selection_files):
    path = root / "report.json"
    require(not (root / "interrupted.json").exists(), "interrupted interference panel")
    require(sha(path) == PRIOR, "wrong interference digest")
    r = json.loads(path.read_text())
    for name, digest in {
        **r["files"],
        "completed.json": r["completed_sha256"],
        "plan.json": r["plan_sha256"],
    }.items():
        require(sha(root / name) == digest, f"interference artifact mismatch {name}")
    plan = json.loads((root / "plan.json").read_text())
    require(
        plan["source"] == sources("addressing", "selection", "interference")
        and plan["selection_files"] == selection_files
        and plan["selection_sha256"] == r["selection_sha256"] == SELECTION
        and r["anchor_reproduced"]
        and r["frozen"]
        and r["clean"]
        and r["interpretation"] == "neither",
        "interference source or selection drift",
    )
    with np.load(root / "scores.npz", allow_pickle=False) as archive:
        return dict(archive), r["files"]
