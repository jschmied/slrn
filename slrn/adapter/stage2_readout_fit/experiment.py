"""Train seal, six independent warm starts and one locked dev pass."""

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
from ..stage2_writer_position.experiment import budget
from .audit import means, validate, verify_cache
from .fit import CAP, FITS, STEPS, optimize, weight_pin
from .inference import CELLS, SITES, cache, controls, evaluate
from .inputs import COUNT, split_audit
from .metrics import address, recount
from .protocol import STATE


def collect(out, manifest, split, stats=None, pins=None):
    rows = []
    for j, meta in enumerate(batches(manifest[split])):
        with np.load(out / f"{split}-{j}.npz", allow_pickle=False) as archive:
            part = dict(archive)
        validate(part, meta, stats, pins)
        rows.append(part)
    require(
        len(rows) == COUNT // BATCH and all(r.keys() == rows[0].keys() for r in rows), "batch drift"
    )
    return {
        k: np.concatenate([r[k] for r in rows])
        for k in rows[0]
        if not k.endswith(("/ids", "/positions"))
    }


def reserve(stage, seconds, remaining):
    n = len(seconds)
    if stage == "train":
        need = (COUNT // BATCH - n) * max(seconds[0], sum(seconds) / n) + 90 + 224 + 60
    elif stage == "fit":
        need = CAP * (len(FITS) - n) + 284
    else:
        return budget(seconds, remaining)
    return {"remaining_s": remaining, "reserve_s": need, "admitted": remaining >= need}


def verify_files(out, files):
    require(all(sha(out / k) == pin for k, pin in files.items()), "archive drift")


def seal(out, files, log, name, **fields):
    verify_files(out, files)
    key = name + ".json"
    record = {"files": dict(files), **fields}
    save(out / key, record)
    require(json.loads((out / key).read_text()) == record, "seal drift")
    files[key] = sha(out / key)
    log.event(name, "sealed", sha256=files[key])


def run(model, head, probes, readers, panels, manifest, out, log, deadline):
    require(
        all(len(panels[k]) == len(manifest[k]) == COUNT for k in ("train", "dev"))
        and split_audit(manifest["train"], manifest["dev"]) == manifest["split_audit"],
        "panel drift",
    )
    modules = {"head": head, **readers}
    initial = fingerprint(model, modules, probes)
    require(initial[1] == STATE, "initial frozen state drift")
    save(out / "initial.json", {"state_sha256": initial[1]})
    files = {f: sha(out / f) for f in ("manifest.json", "plan.json", "initial.json")}
    values = torch.tensor(manifest["values"], device=model.device)
    projections = {f"{k}/F": v for k, v in readers.items()}
    times = {s: [] for s in ("train", "fit", "dev")}
    budgets = {s: [] for s in times}
    train = []
    stats = None
    pins = None

    def check(stage, seconds):
        times[stage].append(seconds)
        state = reserve(stage, times[stage], deadline - time.monotonic())
        state.update(peak=peaks(model.device))
        budgets[stage].append(state)
        log.event(stage + "_budget", "check", completed=len(times[stage]), **state)
        require(state["admitted"], "projected work exceeds remaining time")

    def process(split, j, group):
        meta = manifest[split][j * BATCH : (j + 1) * BATCH]
        b, row = cache(model, head, probes, group, values, meta, stats)
        if split == "train":
            train.append(b)
        else:
            evaluate(model, b, projections, values, row)
        key = f"{split}-{j}.npz"
        stored = store(out, key, row)
        files[key] = sha(out / key)
        validate(stored, meta, stats, pins)
        verify_cache(b, stored)
        return b, stored

    def panel(split):
        for j, group in enumerate(batches(panels[split])):
            (b, row), elapsed = log.measure(split, process, split, j, group, batch=j)
            if j == 0:
                checks, cost = log.measure(
                    split + "_controls", controls, model, head, probes, b, row, projections
                )
                key = split + "-controls.json"
                save(out / key, {"seconds": cost, "checks": checks})
                files[key] = sha(out / key)
            check(split, elapsed)

    panel("train")
    training = collect(out, manifest, "train")
    train_address = address(training)
    stats = store(out, "means.npz", means(training))
    files["means.npz"] = sha(out / "means.npz")
    seal(
        out,
        files,
        log,
        "train-seal",
        rows=COUNT * 16,
        address=train_address,
        budgets=budgets["train"],
    )
    del training
    fits = {}
    admission = reserve("fit", [], deadline - time.monotonic())
    log.event("fit_budget", "preflight", **admission)
    require(admission["admitted"], "insufficient fit budget")
    for arm, source in FITS:
        name = f"{arm}-{source}"
        (bridge, record), elapsed = log.measure(
            "optimize", optimize, model, readers[arm], arm, source, train, out, deadline, fit=name
        )
        require(
            record["labels"] == 8192
            and record["params"] == readers[arm].weight.numel()
            and record["steps"] == STEPS,
            "fit budget drift",
        )
        projections[f"{arm}/{source}"] = bridge
        fits[name] = {**record, "phase_s": elapsed}
        for suffix in (".safetensors", ".jsonl"):
            files[name + suffix] = sha(out / (name + suffix))
        check("fit", record["seconds"])
    require(
        sum(times["fit"]) <= 90 and len({b.weight.data_ptr() for b in projections.values()}) == 9,
        "fit isolation",
    )
    for j, b in enumerate(train):
        with np.load(out / f"train-{j}.npz", allow_pickle=False) as row:
            verify_cache(b, row)
    train.clear()
    require(fingerprint(model, modules, probes) == initial, "training changed frozen state")
    pins = {k: weight_pin(v) for k, v in projections.items()}
    require(
        all(
            pins[f"{a}/{s}"] == fits[f"{a}-{s}"]["final"]
            and pins[f"{a}/F"] == fits[f"{a}-{s}"]["initial"]
            for a, s in FITS
        ),
        "projection drift",
    )
    seal(out, files, log, "fit-seal", fits=fits, weights=pins, budgets=budgets["fit"])
    panel("dev")
    require(
        fingerprint(model, modules, probes) == initial
        and all(weight_pin(b) == pins[k] for k, b in projections.items()),
        "evaluation changed weights",
    )
    verify_files(out, files)
    saved = json.loads((out / "manifest.json").read_text())
    rebuilt = means(collect(out, saved, "train"))
    require(all(np.array_equal(stats[k], rebuilt[k]) for k in "AI"), "mean drift")
    dev, _ = log.measure("reload", collect, out, saved, "dev", rebuilt, pins)
    result, _ = log.measure(
        "recount", recount, dev, train_address["hits"] == train_address["total"]
    )
    return {
        **result,
        "decision": "stop_for_review",
        "files": files,
        "state_sha256": initial[1],
        "times": times,
        "fit_admission": admission,
        "budgets": budgets,
        "fits": fits,
        "weights": pins,
        "train_address": train_address,
        "split_audit": manifest["split_audit"],
        "peak": peaks(model.device),
        "questions_per_cell": COUNT * 8,
        "predictions": COUNT * 8 * len(CELLS) * len(SITES),
        "frozen_backbone_and_references": True,
        "parity": True,
        "bypass": True,
        "updates": STEPS * len(FITS),
        "teacher_calls": 0,
        "prior_updates": {"L": 256, "H": 256, "KV": 236},
    }
