"""Frozen 3B conditional lookup. A sealed pass is required before validation."""

import json
import time

import numpy as np
import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..s1_data import batches
from ..stage0 import save, sha
from ..stage2_completion.metrics import summarize
from ..stage2_composition.experiment import budget, collect, fingerprint
from ..stage2_conditional.experiment import evaluate
from ..stage2_conditional.metrics import candidates
from ..stage2_intermediate.experiment import store
from .inputs import START
from .metrics import recount


@torch.no_grad()
def run(model, manifest, out, log, deadline):
    width = manifest["width"]
    initial = fingerprint(model, {}, {})
    save(out / "initial.json", {"state_sha256": initial[1]})

    def preflight():
        first = evaluate(model, manifest["preflight"], width)
        second = evaluate(model, manifest["preflight"], width)
        require(
            all(np.isfinite(v).all() and np.array_equal(v, second[k]) for k, v in first.items()),
            "preflight repeat drift",
        )

    _, seconds = log.measure("preflight", preflight)
    cost = budget(seconds, deadline - time.monotonic())
    save(out / "preflight.json", {**cost, "peak": peaks(model.device), "width": width})
    require(cost["admitted"], "preflight cost exceeds remaining time")

    files = {
        k + ".json": sha(out / (k + ".json")) for k in ("manifest", "plan", "initial", "preflight")
    }

    def phase(name):
        for j, group in enumerate(batches(manifest[name])):
            row, _ = log.measure(name, evaluate, model, group, width, batch=j)
            key = f"{name}-{j}.npz"
            store(out, key, row)
            files[key] = sha(out / key)

    def verify_files():
        require(
            {f.name for f in out.glob("*.npz")} == {k for k in files if k.endswith(".npz")}
            and all(sha(out / k) == v for k, v in files.items()),
            "artifacts changed",
        )

    phase("screen")
    verify_files()
    first = summarize(collect(out, "screen"), START, candidates(manifest["screen"]))
    selection = {
        "screen": first,
        "files": {k: v for k, v in files.items() if k.endswith(".npz")},
        "manifest_sha256": files["manifest.json"],
        "plan_sha256": files["plan.json"],
    }
    path = out / "selection.json"
    save(path, selection)
    files[path.name] = sha(path)
    require(json.loads(path.read_text()) == selection, "selection round trip")
    log.event("selection", "sealed", passed=first["passed"], sha256=files[path.name])
    verify_files()
    if first["passed"]:
        phase("validation")
    verify_files()
    second = collect(out, "validation") if first["passed"] else None
    result = recount(collect(out, "screen"), second, manifest)
    require(
        initial == fingerprint(model, {}, {}) and first == result["screen"], "weight or score drift"
    )
    return {
        **result,
        "updates": 0,
        "teacher_calls": 0,
        "frozen": True,
        "state_sha256": initial[1],
        "peak": peaks(model.device),
        "plan_sha256": files.pop("plan.json"),
        "files": files,
    }
