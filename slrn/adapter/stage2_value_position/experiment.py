"""One retained pass and an independent reload before the decision."""

import json
import time

import numpy as np
import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..s1_data import BATCH, batches
from ..stage0 import save, sha
from ..stage2_composition.experiment import fingerprint
from ..stage2_intermediate.experiment import store
from .audit import address, validate
from .inference import CELLS, controls, evaluate
from .inputs import COUNT, LOADS
from .metrics import recount


def budget(seconds, remaining):
    left = COUNT // BATCH - len(seconds)
    per = max(seconds[0], sum(seconds) / len(seconds))
    projection = 1.25 * (left * per + 35)
    return {
        "batches_left": left,
        "batch_s": per,
        "observed_s": seconds[-1],
        "with_margin_s": projection,
        "remaining_s": remaining,
        "admitted": projection <= remaining,
    }


def collect(out, manifest):
    parts = []
    require(len(manifest["pairs"]) == COUNT, "manifest count")
    for j, meta in enumerate(batches(manifest["pairs"])):
        with np.load(out / f"cross-{j}.npz", allow_pickle=False) as archive:
            part = dict(archive)
        validate(part, meta)
        parts.append(part)
    require(all(p.keys() == parts[0].keys() for p in parts), "missing field")
    # Padded token widths may differ across batches. They were checked above.
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if not k.endswith("/ids")}


@torch.no_grad()
def run(model, head, probes, readers, panels, manifest, out, log, deadline):
    require(len(panels) == len(manifest["pairs"]) == COUNT, "panel count")
    modules = {"head": head, **readers}
    initial = fingerprint(model, modules, probes)
    save(out / "initial.json", {"state_sha256": initial[1]})
    values = torch.tensor(manifest["values"], device=model.device)
    files = {f: sha(out / f) for f in ("manifest.json", "plan.json", "initial.json")}
    seconds, budgets = [], []

    def batch(j, group):
        row = evaluate(model, head, probes, readers, group, values)
        for n in LOADS:
            row.update(address(row, n))
        name = f"cross-{j}.npz"
        stored = store(out, name, row)
        files[name] = sha(out / name)
        validate(stored, manifest["pairs"][j * BATCH : (j + 1) * BATCH])
        return stored

    for j, group in enumerate(batches(panels)):
        row, elapsed = log.measure("evaluate", batch, j, group, batch=j)
        seconds.append(elapsed)
        if j == 0:
            checks, cost = log.measure(
                "controls", controls, model, head, probes, readers, group, row
            )
            save(out / "controls.json", {"seconds": cost, "checks": checks})
            files["controls.json"] = sha(out / "controls.json")
        state = budget(seconds, deadline - time.monotonic())
        state.update(peak=peaks(model.device))
        if j == 0:
            save(out / "preflight.json", state)
            files["preflight.json"] = sha(out / "preflight.json")
        log.event("budget", "check", batch=j, **state)
        budgets.append(state)
        require(state["admitted"], "matched pass exceeds remaining time")
    require(initial == fingerprint(model, modules, probes), "frozen state drift")
    require(
        {x.name for x in out.glob("*.npz")} == {k for k in files if k.endswith(".npz")}
        and all(sha(out / k) == pin for k, pin in files.items()),
        "archive drift",
    )
    data, _ = log.measure("reload", collect, out, json.loads((out / "manifest.json").read_text()))
    result, _ = log.measure("recount", recount, data)
    return dict(
        result,
        decision="stop_for_review",
        files=files,
        state_sha256=initial[1],
        budgets=budgets,
        eval_s=seconds,
        peak=peaks(model.device),
        questions_per_cell=COUNT * 8,
        predictions=COUNT * 8 * len(CELLS) * len(readers),
        frozen=True,
        parity=True,
        bypass=True,
        updates=0,
        teacher_calls=0,
    )
