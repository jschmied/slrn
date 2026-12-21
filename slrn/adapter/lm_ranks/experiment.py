"""Reproduce the exact screen before inspecting privileged reads or adjusted scores."""

import json

import numpy as np
import torch

from ..addressing.inputs import indices
from ..addressing.polarity import ARMS
from ..bench import require
from ..lm_read.experiment import frozen, load_projection
from ..lm_read.metrics import FINAL, report
from ..lm_read.model import Bridge, encode, memory, replay
from ..selection.probes import oracle
from ..stage0 import save, sha
from .capture import calibrate, collect, store
from .metrics import summarize


def check_rows(rows, expected):
    require(rows == expected, "indexed LM prediction or loss drift")


def verify_summary(results, previous):
    for arm, spaces in results.items():
        prior = previous["arms"][arm]
        for s in ("restricted", "full"):
            new = spaces[s]
            old = prior[s]
            for k, v in new["conditions"].items():
                ref = prior["privileged"][s] if k == "privileged" else old[k]
                require(
                    v["top1"] == ref["hits"] and abs(v["nll"] - ref["nll"]) < 1.0e-5,
                    "archived rank or loss drift",
                )
            for k, v in (("strict", "strict"), ("collateral", "flips")):
                c = new[k]
                require(round(c["estimate"] * c["denominator"]) == old[v], "edit count drift")
            for k, field in (
                ("wrong_original", "wrong_original"),
                ("shuffle_minus_original", "shuffle"),
            ):
                ref = prior["binding_nll"][s][field]
                require(
                    all(
                        abs(new[k][j] - ref[j]) < 1.0e-5
                        for j in ("estimate", "lower", "upper", "denominator")
                    ),
                    "binding interval drift",
                )


@torch.no_grad()
def generate(model, heads, probes, old, sets, writers, values, out, log, previous, root):
    bridges = {}
    for arm in ARMS:
        b = load_projection(root, arm, Bridge(model))
        b.scale = previous["arms"][arm]["calibration"]["scale"]
        bridges[arm] = b
    modules = {**heads, **{a + "_W": b for a, b in bridges.items()}}
    start = frozen(model, modules, probes)
    address = probes["address"]

    def bank(split):
        return log.measure(
            "cache",
            encode,
            model,
            address,
            sets[split],
            writers[split],
            split == "dev",
            log,
            split=split,
        )[0]

    cal = bank("calibration")
    calibration = {}
    for arm in ARMS:
        reads, _ = memory(cal, heads[arm], probes[arm]["v_mean"])
        pair, _ = log.measure(
            "calibration",
            calibrate,
            model,
            cal.questions,
            bridges[arm],
            reads["original"],
            values,
            arm=arm,
        )
        calibration[arm], calibration[arm + "/offset"] = pair
    calibration = store(out / "calibration.npz", calibration)
    log.event("offsets", "sealed", sha256=sha(out / "calibration.npz"))
    dev = bank("dev")
    cases = sets["dev"]
    data = indices(cases)
    data.update(
        edited=np.array([c.targets("edited") for c in cases]),
        change=np.array([c.row.change for c in cases]),
        values=values.cpu().numpy(),
    )

    def evaluate(dest, key, side, bridge=None, signal=None):
        (rows, captured), _ = log.measure(
            "predict", collect, model, dev, cases, values, side, bridge, signal, condition=key
        )
        dest.update({key + "/" + k: x for k, x in captured.items()})
        return rows

    off = evaluate(data, "off", "off")
    check_rows(off, json.loads((root / "off.json").read_text()))
    replayed = {}
    for arm in ARMS:
        prior = previous["arms"][arm]
        probe = probes[arm]
        reads, errors = memory(dev, heads[arm], probe["v_mean"])
        drift = replay(cases, arm, reads, probe, old)
        rows = {s: evaluate(data, arm + "/" + s, s, bridges[arm], reads[s]) for s in FINAL}
        check_rows(rows, json.loads((root / f"{arm}-final.json").read_text()))
        metrics = report(cases, dict(rows, off=off), values.tolist())
        require(all(prior[k] == v for k, v in metrics.items()), "LM gate drift")
        replayed[arm] = {
            "anchor_drift": drift,
            "errors": errors,
            "gates": {s: metrics[s]["gate"] for s in ("restricted", "full")},
        }
    data = store(out / "model.npz", data)
    save(out / "replay.json", replayed)
    log.event("model", "verified", sha256=sha(out / "model.npz"), replay=sha(out / "replay.json"))
    # Privileged slot access starts only after the actual predictions and gate replay are sealed.
    direct = {}
    slots = torch.as_tensor(data["target"], device=values.device)
    for arm in ARMS:
        signal = oracle(
            heads[arm].value(dev.values["original"].float()) - probes[arm]["v_mean"], slots
        )
        rows = evaluate(direct, arm + "/privileged", "original", bridges[arm], signal)
        check_rows(rows, json.loads((root / f"{arm}-privileged.json").read_text()))
    data.update(store(out / "direct.npz", direct))
    indexed = {"index": data["index"]}
    results, _ = log.measure("summarize", summarize, data, calibration, indexed)
    store(out / "ranks.npz", indexed)
    verify_summary(results, previous)
    require(frozen(model, modules, probes) == start, "parameter drift")
    files = {
        k: sha(out / k)
        for k in ("calibration.npz", "model.npz", "replay.json", "direct.npz", "ranks.npz")
    }
    size = sum((out / k).stat().st_size for k in files)
    return {
        "arms": results,
        "files": files,
        "artifact_bytes": size,
        "decision": "stop_for_review",
        "diagnostic_only": True,
        "updates": 0,
        "questions": int(data["y"].size),
        "changed": int((data["y"] != data["z"]).sum()),
        "calibration_questions": len(sets["calibration"]) * 8,
        "cache_bytes": {"dev": dev.nbytes(), "calibration": cal.nbytes()},
        "frozen": True,
        "indexed_replay": True,
        "gates_reproduced": True,
        "offsets_sealed": True,
    }
