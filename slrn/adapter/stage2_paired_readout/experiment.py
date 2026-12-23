"""Four independent L starts, one locked development pass and a sealed decision."""

import time

import numpy as np
import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..s1_data import batches
from ..stage0 import save, sha
from ..stage2_composition.experiment import fingerprint
from ..stage2_intermediate.experiment import store
from ..stage2_joint_readout.experiment import check_cache, load, pins
from ..stage2_joint_readout.seals import seal_primary, verify
from ..stage2_readout_fit.audit import validate, verify_cache
from ..stage2_readout_fit.experiment import seal
from ..stage2_readout_fit.fit import weight_pin
from ..stage2_readout_fit.inference import cache, controls
from ..stage2_readout_fit.metrics import address
from ..stage2_readout_fit.protocol import STATE
from ..stage2_single_fact.inference import fence
from . import budget
from .audit import check_scores, verify_steps
from .fit import optimize
from .inference import evaluate
from .inputs import COUNTS, assignment, split_audit
from .metrics import recount


def collect(out, manifest, stage, pins=None):
    split = "train" if stage == "train" else "dev"
    require(len(manifest[split]) == COUNTS[split], "panel size")
    rows = []
    for j, meta in enumerate(batches(manifest[split])):
        row = load(out, f"{split}-{j}.npz")
        if stage == "train":
            validate(row, meta)
        else:
            check_scores(row, meta, pins)
        rows.append(row)
    require(all(row.keys() == rows[0].keys() for row in rows), "batch drift")
    return {
        k: np.concatenate([r[k] for r in rows])
        for k in rows[0]
        if not k.endswith(("/ids", "/positions"))
    }


def run(model, head, probes, readers, panels, manifest, out, log, deadline, staging):
    require(
        all(len(panels[k]) == len(manifest[k]) == n for k, n in COUNTS.items())
        and split_audit(manifest["train"], manifest["dev"]) == manifest["split_audit"],
        "panel drift",
    )
    masks = assignment(manifest["train"])
    require(np.array_equal(masks, manifest["assignment"]), "mask drift")
    gpu_masks = torch.as_tensor(masks, device=model.device)
    modules = {"head": head, **readers}
    initial = fingerprint(model, modules, probes)
    require(initial[1] == STATE, "initial frozen state drift")
    save(out / "initial.json", {"state_sha256": STATE, "staging": staging})
    files = {k: sha(out / k) for k in ("manifest.json", "plan.json", "initial.json")}
    values = torch.tensor(manifest["values"], device=model.device)
    train = []

    times = {k: [] for k in ("train", "fit", "dev", "reader")}
    checks = []

    def primary(phase):
        state = budget.primary(phase, times[phase], deadline - time.monotonic())
        checks.append(state)
        log.event(
            "L_budget", "check", **{("stage" if k == "phase" else k): v for k, v in state.items()}
        )
        require(state["admitted"], "L budget")

    def control(name, b, row, bridges):
        receipt, seconds = log.measure(
            name + "_controls", controls, model, head, probes, b, row, bridges
        )
        filename = name + "-controls.json"
        save(out / filename, {"checks": receipt, "seconds": seconds})
        files[filename] = sha(out / filename)

    def capture(split, j, group, bridges):
        meta = manifest[split][j * 16 : j * 16 + 16]
        b, row = cache(model, head, probes, group, values, meta)
        if split == "train":
            train.append(b)
        else:
            fence(model.device)
            start = time.monotonic()
            evaluate(model, b, bridges, values, row)
            fence(model.device)
            times["reader"].append(time.monotonic() - start)
        name = f"{split}-{j}.npz"
        saved = store(out, name, row)
        files[name] = sha(out / name)
        verify_cache(b, saved)
        if split == "train":
            validate(saved, meta)
        else:
            check_scores(saved, meta, pins(bridges))
        if j == 0:
            control(split, b, saved, bridges)

    for j, group in enumerate(batches(panels["train"])):
        _, seconds = log.measure(
            "train", capture, "train", j, group, {"L/F": readers["L"]}, batch=j
        )
        times["train"].append(seconds)
        primary("train")
    training = collect(out, manifest, "train")
    train_address = address(training)
    seal(out, files, log, "train-seal", address=train_address, budgets=checks)

    verify(out, files)
    check_cache(out, train)
    main = {}
    records = {}
    primary("fit")
    for source in "AIJP":
        name = "L-" + source
        (bridge, record), elapsed = log.measure(
            "optimize",
            optimize,
            model,
            readers["L"],
            source,
            train,
            gpu_masks,
            out,
            deadline,
            fit=name,
        )
        require(
            record["labels"] == (16384 if source == "P" else 8192)
            and record["steps"] == 64
            and record["params"] == readers["L"].weight.numel()
            and record["initial"] == weight_pin(readers["L"])
            and record["final"] == weight_pin(bridge),
            "fit drift",
        )
        records[name] = {**record, "phase_s": elapsed}
        main["L/" + source] = bridge
        times["fit"].append(record["seconds"])
        for ext in (".jsonl", ".safetensors"):
            files[name + ext] = sha(out / (name + ext))
        verify_steps(out, name, training, masks)
        primary("fit")
    check_cache(out, train)
    require(
        fingerprint(model, modules, probes) == initial
        and len({b.weight.data_ptr() for b in [readers["L"], *main.values()]}) == 5
        and sum(times["fit"]) <= 60
        and sum(v["labels"] for v in records.values()) == 40960,
        "fit isolation",
    )
    weights = pins(main)
    seal(out, files, log, "fit-seal", fits=records, weights=weights)
    train.clear()
    for j, group in enumerate(batches(panels["dev"])):
        _, seconds = log.measure("dev", capture, "dev", j, group, main, batch=j)
        times["dev"].append(seconds)
        primary("dev")
    require(fingerprint(model, modules, probes) == initial and pins(main) == weights, "L drift")
    dev = collect(out, manifest, "dev", weights)
    result, _ = log.measure("L_recount", recount, dev, train_address["hits"] == 2048)
    result.update(
        files=dict(files),
        weights=weights,
        fits=records,
        state_sha256=STATE,
        split_audit=manifest["split_audit"],
        times={k: times[k] for k in ("train", "fit", "reader", "dev")},
        budgets=checks,
        train_address=train_address,
        address=address(dev),
        updates=256,
        labels=40960,
        teacher_calls=0,
        peak=peaks(model.device),
        prior_updates={"L": 256},
        decision="stop_for_review",
    )
    return seal_primary(out, result, log, deadline)
