"""Admit only the frozen, completed selection run on the registered screen."""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from ..addressing.inputs import SCREEN
from ..addressing.polarity import ARMS
from ..bench import require
from ..s1_data import CAP
from ..stage0 import sha
from ..stage1 import EXTENDED_SHA, MANIFEST_SHA, check_manifest

SELECTION = "6268ade4f7a96add2775978005ac2f521605e05576ec8cbd6be2f11d0b46e902"


def sources(*packages):
    root = Path(__file__).parents[1]
    return {
        str(p.relative_to(root)): sha(p)
        for name in packages
        for p in sorted((root / name).glob("*.py"))
    }


def admit(root, screen):
    path = root / "report.json"
    require(not (root / "interrupted.json").exists(), "interrupted selection")
    require(sha(path) == SELECTION, "wrong selection digest")
    r = json.loads(path.read_text())
    for f, digest in {
        **r["files"],
        "completed.json": r["completed_sha256"],
        "plan.json": r["plan_sha256"],
    }.items():
        require(sha(root / f) == digest, f"selection artifact mismatch {f}")
    plan = json.loads((root / "plan.json").read_text())
    check_manifest(plan["manifest"], CAP)
    m = screen["metadata"]
    require(
        plan["source"] == sources("selection", "addressing")
        and plan["screen_sha256"] == r["screen_sha256"] == SCREEN
        and plan["train_manifest_sha256"] == MANIFEST_SHA
        and plan["screen_manifest_sha256"] == EXTENDED_SHA
        and plan["baseline"] == m["source"]
        and plan["libraries"] == m["libraries"]
        and plan["heads"] == {a: screen["arms"][a]["weights_sha256"] for a in ARMS}
        and plan["device"] == screen["device"]
        and plan["cuda"] == screen["cuda"]
        and r["interpretation"] == "interference"
        and r["updates"] == 472
        and r["controls_checked"]
        and r["label_invariant"]
        and r["frozen"],
        "selection source or screen mismatch",
    )
    return r["files"]


def load(root, device):
    tensors = load_file(root / "probes.safetensors", device="cpu")
    require(
        len(tensors) == 51 and all(torch.isfinite(t).all() for t in tensors.values()),
        "invalid selection probes",
    )
    probes = {}
    for key, t in tensors.items():
        fields = key.split(".")
        parent = probes
        for field in fields[:-1]:
            parent = parent.setdefault(field, {})
        parent[fields[-1]] = t.to(device)
    with np.load(root / "scores.npz", allow_pickle=False) as archive:
        previous = dict(archive)
    return probes, previous
