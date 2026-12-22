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
from ..stage2_independent_writer.inference import controls
from ..stage2_intermediate.experiment import store
from ..stage2_writer_position.experiment import budget
from .audit import validate, validate_calibration
from .inference import CELLS, calibration_batch, evaluate
from .inputs import CAL_COUNT, COUNT
from .metrics import recount
from .moments import statistics


def load_stats(out, manifest):
    panel = manifest["calibration"]
    require(len(panel) == CAL_COUNT, "calibration count")
    rows = []
    for j, meta in enumerate(batches(panel)):
        with np.load(out / f"cal-{j}.npz", allow_pickle=False) as archive:
            part = dict(archive)
        validate_calibration(part, meta)
        rows.append(part)
    return statistics(*(np.concatenate([x[c + "/bank"] for x in rows]) for c in ("A", "I")))


def verify_seal(out, manifest):
    seal = json.loads((out / "calibration.json").read_text())
    require(
        set(seal["files"])
        == {"manifest.json", "plan.json", "moments.npz"}
        | {f"cal-{i}.npz" for i in range(CAL_COUNT // BATCH)}
        and all(sha(out / k) == v for k, v in seal["files"].items()),
        "calibration seal drift",
    )
    stats = load_stats(out, manifest)
    with np.load(out / "moments.npz", allow_pickle=False) as saved:
        require(
            set(saved.files) == set(stats)
            and all(np.array_equal(saved[k], v) for k, v in stats.items()),
            "moment drift",
        )
    return stats


def calibrate(model, head, mean, manifest, out, files, log, deadline):
    costs = []
    for j, meta in enumerate(batches(manifest["calibration"])):
        row, elapsed = log.measure("calibrate", calibration_batch, model, head, mean, meta, batch=j)
        name = f"cal-{j}.npz"
        validate_calibration(store(out, name, row), meta)
        files[name] = sha(out / name)
        remaining = deadline - time.monotonic()
        reserve = 20 * ((CAL_COUNT + COUNT) // BATCH - j - 1) + 75
        cost = {
            "batch": j,
            "elapsed_s": elapsed,
            "remaining_s": remaining,
            "reserve_s": reserve,
            "write_s": {k: float(row[k + "/write_s"][0]) for k in "AI"},
            "peak": peaks(model.device),
        }
        log.event("calibration_budget", "check", **cost)
        costs.append(cost)
        require(remaining >= reserve, "insufficient post-calibration budget")
    store(out, "moments.npz", load_stats(out, manifest))
    files["moments.npz"] = sha(out / "moments.npz")
    save(
        out / "calibration.json",
        {
            "files": {k: v for k, v in files.items() if k != "initial.json"},
            "costs": costs,
            "rows": 16 * CAL_COUNT,
        },
    )
    files["calibration.json"] = sha(out / "calibration.json")
    stats = verify_seal(out, manifest)
    log.event("calibration", "sealed", sha256=files["calibration.json"])
    return stats


def collect(out, manifest):
    stats = verify_seal(out, manifest)
    parts = []
    require(len(manifest["items"]) == COUNT, "manifest count")
    for j, meta in enumerate(batches(manifest["items"])):
        with np.load(out / f"writer-{j}.npz", allow_pickle=False) as archive:
            part = dict(archive)
        validate(part, meta, stats)
        parts.append(part)
    require(all(p.keys() == parts[0].keys() for p in parts), "missing field")
    # Padded token widths may differ across batches. They were checked above.
    return {
        k: np.concatenate([p[k] for p in parts])
        for k in parts[0]
        if not k.endswith(("/ids", "/positions"))
    }


@torch.no_grad()
def run(model, head, probes, readers, panels, manifest, out, log, deadline):
    require(len(panels) == len(manifest["items"]) == COUNT, "panel count")
    modules = {"head": head, **readers}
    initial = fingerprint(model, modules, probes)
    save(out / "initial.json", {"state_sha256": initial[1]})
    values = torch.tensor(manifest["values"], device=model.device)
    files = {f: sha(out / f) for f in ("manifest.json", "plan.json", "initial.json")}
    stats = calibrate(model, head, probes["COMMON"]["v_mean"], manifest, out, files, log, deadline)
    seconds, budgets = [], []

    def batch(j, group):
        meta = manifest["items"][j * BATCH : (j + 1) * BATCH]
        row = evaluate(model, head, probes, readers, group, values, meta, stats)
        name = f"writer-{j}.npz"
        stored = store(out, name, row)
        files[name] = sha(out / name)
        validate(stored, meta, stats)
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
        writer_s={k: data[k + "/write_s"].tolist() for k in "ADI"},
        transform_s={k: data[k + "/transform_s"].tolist() for k in "MS"},
        moment_seal_sha256=files["calibration.json"],
        overlap=manifest["overlap"],
        peak=peaks(model.device),
        questions_per_cell=COUNT * 8,
        predictions=COUNT * 8 * len(CELLS) * len(readers),
        frozen=True,
        parity=True,
        bypass=True,
        updates=0,
        teacher_calls=0,
    )
