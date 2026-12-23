"""Fit L, freeze its decision, then consider a descriptive H/KV block."""

import time

import numpy as np
import torch

from ..bench import require
from ..direct_panel.experiment import peaks
from ..s1_data import batches
from ..stage0 import save, sha
from ..stage2_composition.experiment import fingerprint
from ..stage2_intermediate.experiment import store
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
from .seals import seal_primary, verify

PRIMARY = ("L",)
EXTRA = ("H", "KV")


def load(out, name):
    with np.load(out / name, allow_pickle=False) as archive:
        return dict(archive)


def collect(out, manifest, stage, pins=None):
    split = "train" if stage == "train" else "dev"
    require(len(manifest[split]) == COUNTS[split], "panel size")
    rows = []
    for j, meta in enumerate(batches(manifest[split])):
        row = load(out, f"{split}-{j}.npz")
        if stage == "train":
            validate(row, meta)
        else:
            if stage == "extra":
                add = load(out, f"extra-{j}.npz")
                require(row.keys().isdisjoint(add), "overwritten primary field")
                row.update(add)
            check_scores(row, meta, pins, PRIMARY if stage == "dev" else EXTRA)
        rows.append(row)
    require(all(row.keys() == rows[0].keys() for row in rows), "batch drift")
    return {
        k: np.concatenate([r[k] for r in rows])
        for k in rows[0]
        if not k.endswith(("/ids", "/positions"))
    }


def check_cache(out, training):
    for i, b in enumerate(training):
        verify_cache(b, load(out, f"train-{i}.npz"))


def pins(readers):
    return {k: weight_pin(v) for k, v in readers.items()}


class CoverageDropped(Exception):
    """Remaining time fell below the preregistered reserve."""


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
    retained = []
    times = {k: [] for k in ("train", "fit", "dev", "reader", "extra_fit", "extra")}
    checks = []
    optional = []

    def primary(phase):
        state = budget.primary(phase, times[phase], deadline - time.monotonic())
        checks.append(state)
        log.event(
            "L_budget", "check", **{("stage" if k == "phase" else k): v for k, v in state.items()}
        )
        require(state["admitted"], "L budget")

    def admission():
        state = budget.secondary(
            times["reader"], len(times["extra_fit"]), times["extra"], deadline - time.monotonic()
        )
        log.event("fit_admission" if not optional else "secondary_budget", "check", **state)
        if not optional:
            save(out / "fit-admission.json", state)
            files["fit-admission.json"] = sha(out / "fit-admission.json")
        optional.append(state)
        if not state["admitted"]:
            raise CoverageDropped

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
            evaluate(model, b, bridges, values, row, PRIMARY)
            fence(model.device)
            times["reader"].append(time.monotonic() - start)
        name = f"{split}-{j}.npz"
        saved = store(out, name, row)
        files[name] = sha(out / name)
        verify_cache(b, saved)
        if split == "train":
            validate(saved, meta)
        else:
            check_scores(saved, meta, pins(bridges), PRIMARY)
        if j == 0:
            control(split, b, saved, bridges)
        if split == "dev":
            # Keep only the clean final prefix for the two optional readers.
            b.paths = {"H": b.paths["H"]}
            retained.append(b)

    for j, group in enumerate(batches(panels["train"])):
        _, seconds = log.measure(
            "train", capture, "train", j, group, {"L/F": readers["L"]}, batch=j
        )
        times["train"].append(seconds)
        primary("train")
    training = collect(out, manifest, "train")
    train_address = address(training)
    seal(out, files, log, "train-seal", address=train_address, budgets=checks)

    def fit_stage(arms, phase, check):
        verify(out, files)
        check_cache(out, train)
        fitted = {f"{a}/F": readers[a] for a in arms}
        if phase == "extra_fit":
            control("extra-train", train[0], load(out, "train-0.npz"), fitted)
        records = {}
        check()
        for a in arms:
            for s in "AIJ":
                name = f"{a}-{s}"
                (w, record), elapsed = log.measure(
                    "optimize",
                    optimize,
                    model,
                    readers[a],
                    a,
                    s,
                    train,
                    gpu_masks,
                    out,
                    deadline,
                    fit=name,
                )
                require(
                    record["labels"] == 8192
                    and record["steps"] == 64
                    and record["params"] == readers[a].weight.numel()
                    and record["initial"] == weight_pin(readers[a])
                    and record["final"] == weight_pin(w),
                    "fit receipt drift",
                )
                records[name] = dict(record, phase_s=elapsed)
                fitted[a + "/" + s] = w
                times[phase].append(record["seconds"])
                for ext in (".jsonl", ".safetensors"):
                    files[name + ext] = sha(out / (name + ext))
                verify_steps(out, name, training, masks)
                check()
        check_cache(out, train)
        require(
            fingerprint(model, modules, probes) == initial
            and len({w.weight.data_ptr() for w in fitted.values()}) == len(fitted)
            and sum(times[phase]) <= 45 * len(arms),
            "fit isolation",
        )
        weights = pins(fitted)
        seal(out, files, log, phase + "-seal", fits=records, weights=weights)
        return fitted, records, weights

    main, records, weights = fit_stage(PRIMARY, "fit", lambda: primary("fit"))
    for j, group in enumerate(batches(panels["dev"])):
        _, seconds = log.measure("dev", capture, "dev", j, group, main, batch=j)
        times["dev"].append(seconds)
        primary("dev")
    require(fingerprint(model, modules, probes) == initial and pins(main) == weights, "L drift")
    dev = collect(out, manifest, "dev", weights)
    result, _ = log.measure("L_recount", recount, dev, PRIMARY, train_address["hits"] == 2048)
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
        updates=192,
        teacher_calls=0,
        peak=peaks(model.device),
        prior_updates={"L": 256, "H": 256, "KV": 236},
        decision="stop_for_review",
    )
    l_pin = seal_primary(out, result, log, deadline)
    files = {"L-seal.json": l_pin}

    def score_extra(j, b, bridges, weights):
        row = load(out, f"dev-{j}.npz")
        require(sha(out / f"dev-{j}.npz") == result["files"][f"dev-{j}.npz"], "dev binding")
        verify_cache(b, row)
        if j == 0:
            control("extra-dev", b, row, bridges)
        fields = {"H/clean": row["H/clean"]}
        evaluate(model, b, bridges, values, fields, EXTRA)
        del fields["H/clean"]
        name = f"extra-{j}.npz"
        saved = store(out, name, fields)
        files[name] = sha(out / name)
        check_scores({**row, **saved}, manifest["dev"][16 * j : 16 * j + 16], weights, EXTRA)
        verify_cache(b, row)

    summary = {}
    try:
        admission()
        verify(out, result["files"])
        bridges, records, secondary_pins = fit_stage(EXTRA, "extra_fit", admission)
        admission()
        for j, b in enumerate(retained):
            _, seconds = log.measure("extra", score_extra, j, b, bridges, secondary_pins, batch=j)
            times["extra"].append(seconds)
            admission()
        require(
            fingerprint(model, modules, probes) == initial
            and pins(main) == weights
            and pins(bridges) == secondary_pins,
            "secondary drift",
        )
        extra = collect(out, manifest, "extra", secondary_pins)
        summary, _ = log.measure(
            "secondary_recount", recount, extra, EXTRA, train_address["hits"] == 2048
        )
        summary.update(fits=records, weights=secondary_pins)
        status = "complete"
    except CoverageDropped:
        status = "descriptive_coverage_dropped"
    verify(out, files)
    return {
        "coverage": status,
        "fit_admission": optional[0],
        "budgets": optional,
        "files": files,
        "secondary": summary,
        "times": {k: times[k] for k in ("extra_fit", "extra")},
        "peak": peaks(model.device),
        "L_seal_sha256": l_pin,
    }
